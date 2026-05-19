"""LangChain callback handler for comprehensive causality event capture.

Hooks into LangChain's BaseCallbackHandler to intercept every lifecycle event:
LLM/chat-model calls, tool calls, chains, retrievers, and agent actions.

Design notes
------------
- All sync callbacks use ``_emit_sync`` → ``buffer.put_sync`` so there is
  *no* dependency on a running asyncio event loop.  This is safe whether
  LangChain invokes the callback directly (sync chain) or from a thread-pool
  executor (async chain with a non-async handler).
- Causality is tracked by mapping each LangChain ``run_id`` to the UUID of
  the ReplayOS event it produced.  Child runs resolve their ``parent_run_id``
  through this map to build the ``caused_by`` edge.
- Streaming tokens are accumulated per ``run_id`` in ``_streaming_tokens`` and
  joined in ``on_llm_end``; the LangChain response object is used only as a
  fallback for non-streaming calls.
"""

import json
import logging
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

# Conditional import — SDK must not hard-depend on LangChain at import time
try:
    from langchain_core.callbacks.base import BaseCallbackHandler
    from langchain_core.outputs import LLMResult

    _LC_AVAILABLE = True
except ImportError:
    try:
        from langchain.callbacks.base import BaseCallbackHandler  # type: ignore[no-redef]
        from langchain.schema import LLMResult  # type: ignore[assignment]

        _LC_AVAILABLE = True
    except ImportError:
        BaseCallbackHandler = object  # type: ignore[assignment,misc]
        LLMResult = object  # type: ignore[assignment,misc]
        _LC_AVAILABLE = False

from causality_sdk.core.context import current_context
from causality_sdk.core.tracer import Tracer, get_tracer
from causality_sdk.interceptors.base import BaseInterceptor
from causality_sdk.schemas.events import (
    ActionEvent,
    DocumentMetadata,
    EventType,
    ModelResponseEvent,
    PromptEvent,
    RetrievalEvent,
    ToolCallEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_model_name(serialized: Dict[str, Any]) -> str:
    """Pull model name from a LangChain serialized component dict."""
    kw = serialized.get("kwargs", {})
    name = (
        kw.get("model_name")
        or kw.get("model")
        or serialized.get("name")
        or (serialized.get("id") or ["unknown"])[-1]
    )
    return str(name)


def _messages_to_text(
    messages: List[Any],
) -> tuple[str, Optional[str], List[Dict[str, str]]]:
    """Convert a LangChain message list to (user_message, system_prompt, history)."""
    user_msg = ""
    system_prompt: Optional[str] = None
    history: List[Dict[str, str]] = []

    for msg in messages:
        msg_type = getattr(msg, "type", None) or type(msg).__name__.lower()
        content = getattr(msg, "content", str(msg))
        if "system" in msg_type:
            system_prompt = content
        elif "human" in msg_type or "user" in msg_type:
            user_msg = content
        elif "ai" in msg_type or "assistant" in msg_type:
            history.append({"role": "assistant", "content": content})
        else:
            history.append({"role": msg_type, "content": content})

    return user_msg, system_prompt, history


def _normalise_token_usage(raw: Any) -> Optional[Dict[str, int]]:
    """Return token usage with canonical key names, or None."""
    if not isinstance(raw, dict):
        return None
    return {
        "prompt_tokens": int(raw.get("prompt_tokens", raw.get("input_tokens", 0))),
        "completion_tokens": int(raw.get("completion_tokens", raw.get("output_tokens", 0))),
        "total_tokens": int(raw.get("total_tokens", 0)),
    }


# ---------------------------------------------------------------------------
# Main callback handler
# ---------------------------------------------------------------------------


class CausalityCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """LangChain callback handler that emits ReplayOS causality events.

    Drop-in replacement for any LangChain callback.  Works with sync chains,
    async chains, agents, retrievers, and streaming responses.

    Usage::

        from causality_sdk.interceptors.langchain import CausalityCallbackHandler

        handler = CausalityCallbackHandler()              # uses global tracer
        agent = AgentExecutor(callbacks=[handler])
        # or
        handler = CausalityCallbackHandler(tracer=my_tracer, trace_id="my-id")
    """

    # Tell LangChain we want *all* events
    ignore_llm: bool = False
    ignore_chain: bool = False
    ignore_agent: bool = False
    ignore_retriever: bool = False
    ignore_chat_model: bool = False
    raise_error: bool = False

    def __init__(
        self,
        tracer: Optional[Tracer] = None,
        emit_chain_events: bool = True,
        trace_id: Optional[str] = None,
    ) -> None:
        """
        Args:
            tracer: Tracer to emit events through (global tracer used if None).
            emit_chain_events: Emit chain start/end as action events.
            trace_id: Optional correlation hint stored on the handler for logging.
        """
        if _LC_AVAILABLE and BaseCallbackHandler is not object:
            super().__init__()

        self.tracer = tracer or get_tracer()
        self.emit_chain_events = emit_chain_events
        self._trace_id_hint = trace_id

        # Per-run state keyed by run_id string
        self._llm_calls: Dict[str, dict] = {}
        self._tool_calls: Dict[str, dict] = {}
        self._chain_calls: Dict[str, dict] = {}
        self._retrieval_calls: Dict[str, dict] = {}

        # Streaming: run_id → accumulated token strings
        self._streaming_tokens: Dict[str, List[str]] = defaultdict(list)

        # Causality map: LangChain run_id → ReplayOS event UUID
        self._run_event_ids: Dict[str, UUID] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _emit_sync(
        self,
        payload: Any,
        caused_by: Optional[List[UUID]] = None,
        influenced_by: Optional[List[UUID]] = None,
        run_id: Optional[str] = None,
    ) -> Optional[UUID]:
        """Build an envelope and push it into the ring buffer synchronously.

        Does NOT require a running asyncio event loop — safe to call from
        both sync callbacks and thread-pool-executed callbacks invoked by
        LangChain's async callback manager.
        """
        ctx = current_context()
        if ctx is None:
            logger.debug("No active trace context — skipping event emission")
            return None
        try:
            envelope = self.tracer._make_envelope(payload, caused_by, influenced_by, ctx)
            self.tracer._buffer.put_sync(envelope)
            if run_id is not None:
                self._run_event_ids[run_id] = envelope.event_id
            return envelope.event_id
        except Exception as exc:
            logger.debug("Failed to emit %s: %s", payload.event_type, exc)
            return None

    def _caused_by(self, parent_run_id: Optional[UUID]) -> Optional[List[UUID]]:
        """Resolve a LangChain parent_run_id to a ReplayOS caused_by list."""
        if parent_run_id is None:
            return None
        eid = self._run_event_ids.get(str(parent_run_id))
        return [eid] if eid else None

    # ------------------------------------------------------------------
    # LLM callbacks (non-chat completion models)
    # ------------------------------------------------------------------

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Capture text-completion LLM start (e.g. text-davinci)."""
        rid = str(run_id)
        model_name = _extract_model_name(serialized)
        params = serialized.get("kwargs", {})

        self._llm_calls[rid] = {
            "start_time": time.time(),
            "model_name": model_name,
            "params": params,
        }

        self._emit_sync(
            PromptEvent(
                event_type=EventType.PROMPT,
                user_message=prompts[0] if prompts else "",
                model_name=model_name,
                temperature=params.get("temperature"),
                max_tokens=params.get("max_tokens"),
                parameters={
                    k: v for k, v in params.items() if k not in ("temperature", "max_tokens")
                },
            ),
            caused_by=self._caused_by(parent_run_id),
            run_id=rid,
        )

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Capture LLM completion, reconstructing streaming responses."""
        rid = str(run_id)
        call_info = self._llm_calls.pop(rid, None)
        if call_info is None:
            return

        latency_ms = (time.time() - call_info["start_time"]) * 1000

        # Prefer streamed tokens — they are the source of truth for streaming calls
        streamed = self._streaming_tokens.pop(rid, [])
        response_text = "".join(streamed) if streamed else self._extract_response_text(response)

        caused_by = [self._run_event_ids.pop(rid)] if rid in self._run_event_ids else None

        self._emit_sync(
            ModelResponseEvent(
                event_type=EventType.MODEL_RESPONSE,
                model_name=call_info["model_name"],
                response_text=response_text,
                latency_ms=latency_ms,
                tokens_used=self._extract_token_usage(response),
                finish_reason=self._extract_finish_reason(response),
            ),
            caused_by=caused_by,
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Emit an error-flagged model response event so the trace stays complete."""
        rid = str(run_id)
        call_info = self._llm_calls.pop(rid, None)
        self._streaming_tokens.pop(rid, None)

        if call_info is None:
            return

        latency_ms = (time.time() - call_info["start_time"]) * 1000
        caused_by = [self._run_event_ids.pop(rid)] if rid in self._run_event_ids else None

        self._emit_sync(
            ModelResponseEvent(
                event_type=EventType.MODEL_RESPONSE,
                model_name=call_info["model_name"],
                response_text=f"[ERROR] {type(error).__name__}: {error}",
                latency_ms=latency_ms,
                finish_reason="error",
            ),
            caused_by=caused_by,
        )

    def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Accumulate streaming tokens; joined and emitted in on_llm_end."""
        self._streaming_tokens[str(run_id)].append(token)

    # ------------------------------------------------------------------
    # Chat model callbacks (GPT-4, Claude, Gemini, etc.)
    # ------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Capture chat model start — covers all modern LLM providers."""
        rid = str(run_id)
        model_name = _extract_model_name(serialized)
        params = serialized.get("kwargs", {})

        # messages is List[List[BaseMessage]]; take first batch (typical: single prompt)
        msg_list = messages[0] if messages else []
        user_msg, system_prompt, history = _messages_to_text(msg_list)

        self._llm_calls[rid] = {
            "start_time": time.time(),
            "model_name": model_name,
            "params": params,
        }

        self._emit_sync(
            PromptEvent(
                event_type=EventType.PROMPT,
                user_message=user_msg,
                system_prompt=system_prompt,
                message_history=history or None,
                model_name=model_name,
                temperature=params.get("temperature"),
                max_tokens=(params.get("max_tokens") or params.get("max_output_tokens")),
                parameters={
                    k: v
                    for k, v in params.items()
                    if k not in ("temperature", "max_tokens", "max_output_tokens")
                },
            ),
            caused_by=self._caused_by(parent_run_id),
            run_id=rid,
        )

    # on_llm_end / on_llm_error / on_llm_new_token are shared with text models

    # ------------------------------------------------------------------
    # Tool callbacks
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        self._tool_calls[rid] = {
            "start_time": time.time(),
            "tool_name": serialized.get("name", "unknown_tool"),
            "tool_description": serialized.get("description"),
            "input_args": self._parse_tool_input(input_str),
            "parent_run_id": parent_run_id,
        }

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        call_info = self._tool_calls.pop(rid, None)
        if call_info is None:
            return

        duration_ms = (time.time() - call_info["start_time"]) * 1000
        caused_by = self._caused_by(parent_run_id)

        self._emit_sync(
            ToolCallEvent(
                event_type=EventType.TOOL_CALL,
                tool_name=call_info["tool_name"],
                tool_description=call_info.get("tool_description"),
                input_args=call_info["input_args"],
                output=output,
                duration_ms=duration_ms,
                success=True,
                triggered_by=caused_by[0] if caused_by else None,
            ),
            caused_by=caused_by,
            run_id=rid,
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        call_info = self._tool_calls.pop(rid, None)
        if call_info is None:
            return

        duration_ms = (time.time() - call_info["start_time"]) * 1000
        caused_by = self._caused_by(parent_run_id)

        self._emit_sync(
            ToolCallEvent(
                event_type=EventType.TOOL_CALL,
                tool_name=call_info["tool_name"],
                tool_description=call_info.get("tool_description"),
                input_args=call_info["input_args"],
                output=None,
                duration_ms=duration_ms,
                success=False,
                error=str(error),
                error_type=type(error).__name__,
                triggered_by=caused_by[0] if caused_by else None,
            ),
            caused_by=caused_by,
        )

    # ------------------------------------------------------------------
    # Chain callbacks
    # ------------------------------------------------------------------

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        if not self.emit_chain_events:
            return
        rid = str(run_id)
        self._chain_calls[rid] = {
            "start_time": time.time(),
            "chain_type": (serialized.get("id") or ["unknown"])[-1],
            "parent_run_id": parent_run_id,
        }

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        if not self.emit_chain_events:
            return
        self._chain_calls.pop(str(run_id), None)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._chain_calls.pop(str(run_id), None)

    # ------------------------------------------------------------------
    # Retrieval callbacks
    # ------------------------------------------------------------------

    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        self._retrieval_calls[rid] = {
            "start_time": time.time(),
            "query": query,
            "retriever_type": (serialized.get("id") or ["langchain_retriever"])[-1],
            "parent_run_id": parent_run_id,
        }

    def on_retriever_end(
        self,
        documents: Sequence[Any],  # actually List[Document]
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        call_info = self._retrieval_calls.pop(rid, None)
        if call_info is None:
            return

        duration_ms = (time.time() - call_info["start_time"]) * 1000
        doc_list: List[Dict[str, Any]] = []
        doc_metadata: List[DocumentMetadata] = []
        confidence_scores: List[float] = []

        for doc in documents:
            if hasattr(doc, "page_content"):
                # LangChain Document object
                meta = dict(getattr(doc, "metadata", {}))
                score = meta.pop("score", None) or meta.pop("relevance_score", None)
                source = str(meta.get("source", "unknown"))

                doc_list.append({"content": doc.page_content, "metadata": meta})
                doc_metadata.append(
                    DocumentMetadata(
                        source=source,
                        document_id=meta.get("doc_id") or meta.get("id"),
                        relevance_score=float(score) if score is not None else None,
                        metadata=meta,
                    )
                )
                if score is not None:
                    confidence_scores.append(float(score))
            else:
                doc_list.append({"content": str(doc)})
                doc_metadata.append(DocumentMetadata(source="unknown"))

        self._emit_sync(
            RetrievalEvent(
                event_type=EventType.RETRIEVAL,
                query=call_info["query"],
                retrieval_source=call_info["retriever_type"],
                documents=doc_list,
                document_count=len(doc_list),
                document_metadata=doc_metadata,
                retrieval_duration_ms=duration_ms,
                confidence_scores=confidence_scores or None,
            ),
            caused_by=self._caused_by(parent_run_id),
            run_id=rid,
        )

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._retrieval_calls.pop(str(run_id), None)

    # ------------------------------------------------------------------
    # Agent action / finish callbacks
    # ------------------------------------------------------------------

    def on_agent_action(
        self,
        action: Any,  # AgentAction
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Capture agent's decision to invoke a tool."""
        tool_name = getattr(action, "tool", "unknown")
        tool_input = getattr(action, "tool_input", {})
        log = getattr(action, "log", "")

        self._emit_sync(
            ActionEvent(
                event_type=EventType.ACTION,
                action_type="agent_action",
                target=tool_name,
                parameters={
                    "tool_input": (
                        tool_input if isinstance(tool_input, dict) else {"input": tool_input}
                    ),
                    "reasoning": log,
                },
                duration_ms=0,
                success=True,
                irreversible=False,
            ),
            caused_by=self._caused_by(parent_run_id),
            run_id=str(run_id),
        )

    def on_agent_finish(
        self,
        finish: Any,  # AgentFinish
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        """Capture agent's final answer."""
        return_values = getattr(finish, "return_values", {})
        log = getattr(finish, "log", "")

        self._emit_sync(
            ActionEvent(
                event_type=EventType.ACTION,
                action_type="agent_finish",
                target="final_answer",
                parameters={"return_values": return_values, "log": log},
                duration_ms=0,
                success=True,
            ),
            caused_by=self._caused_by(parent_run_id),
        )

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    def _extract_response_text(self, response: Any) -> str:
        """Pull plain text from an LLMResult (handles both Generation formats)."""
        if hasattr(response, "generations") and response.generations:
            gen = response.generations[0]
            if isinstance(gen, list) and gen:
                g = gen[0]
                # ChatGeneration → .message.content
                if hasattr(g, "message") and hasattr(g.message, "content"):
                    return g.message.content or ""
                if hasattr(g, "text"):
                    return g.text
            if hasattr(gen, "text"):
                return gen.text
        if isinstance(response, str):
            return response
        return str(response)

    def _extract_token_usage(self, response: Any) -> Optional[Dict[str, int]]:
        if not hasattr(response, "llm_output") or not isinstance(response.llm_output, dict):
            return None
        raw = response.llm_output.get("token_usage") or response.llm_output.get("usage")
        return _normalise_token_usage(raw)

    def _extract_finish_reason(self, response: Any) -> Optional[str]:
        if hasattr(response, "generations") and response.generations:
            gen = response.generations[0]
            if isinstance(gen, list) and gen:
                info = getattr(gen[0], "generation_info", {}) or {}
                return info.get("finish_reason")
        return None

    def _parse_tool_input(self, input_str: Any) -> Dict[str, Any]:
        if isinstance(input_str, dict):
            return input_str
        s = str(input_str).strip()
        if s.startswith("{"):
            try:
                return json.loads(s)
            except (json.JSONDecodeError, ValueError):
                pass
        return {"input": input_str}


# ---------------------------------------------------------------------------
# Backward-compat alias & factory
# ---------------------------------------------------------------------------

# Old name kept for backward compatibility
ReplayOSCallbackHandler = CausalityCallbackHandler


def get_langchain_handler(
    tracer: Optional[Tracer] = None,
    emit_chain_events: bool = True,
) -> CausalityCallbackHandler:
    """Create and return a ready-to-use LangChain callback handler."""
    return CausalityCallbackHandler(tracer=tracer, emit_chain_events=emit_chain_events)


# ---------------------------------------------------------------------------
# Interceptor (install / uninstall lifecycle)
# ---------------------------------------------------------------------------


class ReplayOSLangChainInterceptor(BaseInterceptor):
    """Manages the lifecycle of a CausalityCallbackHandler."""

    def __init__(self, tracer: Tracer) -> None:
        super().__init__(tracer)
        self._handler: Optional[CausalityCallbackHandler] = None

    def install(self) -> None:
        self._handler = CausalityCallbackHandler(self.tracer)
        logger.info("LangChain interceptor installed")

    def uninstall(self) -> None:
        self._handler = None
        logger.info("LangChain interceptor uninstalled")

    def get_handler(self) -> CausalityCallbackHandler:
        if self._handler is None:
            self._handler = CausalityCallbackHandler(self.tracer)
        return self._handler
