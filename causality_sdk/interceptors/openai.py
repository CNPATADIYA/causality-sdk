"""OpenAI SDK and OpenAI Agents SDK interceptors.

Two independent interceptors are provided:

ReplayOSOpenAIInterceptor
    Monkey-patches ``openai.resources.chat.completions.Completions.create``
    (sync) and ``openai.resources.chat.completions.AsyncCompletions.create``
    (async) — the actual method names used in openai ≥ 1.0.
    Handles streaming (stream=True) by wrapping the returned iterator/async-
    iterator and joining chunks before emitting the ModelResponseEvent.

ReplayOSAgentsHooks
    Implements OpenAI Agents SDK ``RunHooks`` to capture agent start/end,
    tool start/end, and handoff events.  Register via
    ``Runner.run(..., hooks=ReplayOSAgentsHooks(tracer))``.
"""

import logging
import time
from functools import wraps
from typing import Any, AsyncIterator, Iterator, Optional

from causality_sdk.core.context import current_context
from causality_sdk.core.tracer import Tracer, get_tracer
from causality_sdk.interceptors.base import BaseInterceptor
from causality_sdk.schemas.events import (
    ActionEvent,
    EventType,
    ModelResponseEvent,
    PromptEvent,
    ToolCallEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _emit_sync(tracer: Tracer, payload: Any) -> None:
    """Push event into the ring buffer without requiring a running event loop."""
    ctx = current_context()
    if ctx is None:
        return
    try:
        envelope = tracer._make_envelope(payload, None, None, ctx)
        tracer._buffer.put_sync(envelope)
    except Exception as exc:
        logger.debug("Failed to emit event: %s", exc)


def _normalise_tokens(usage: Any) -> Optional[dict]:
    if usage is None:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "total_tokens": getattr(usage, "total_tokens", 0),
    }


def _messages_to_prompt(messages: list) -> tuple[str, Optional[str]]:
    """Extract user message and system prompt from a ChatCompletion messages list."""
    user_msg = ""
    system_prompt = None
    for m in messages:
        role = m.get("role", "") if isinstance(m, dict) else getattr(m, "role", "")
        content = (m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")) or ""
        if role == "system":
            system_prompt = content
        elif role == "user":
            user_msg = content
    return user_msg, system_prompt


# ---------------------------------------------------------------------------
# Streaming wrappers
# ---------------------------------------------------------------------------


class _SyncStreamWrapper:
    """Wraps a sync Stream[ChatCompletionChunk] to reconstruct the full response."""

    def __init__(self, stream: Iterator, on_done) -> None:
        self._stream = stream
        self._on_done = on_done
        self._chunks: list[str] = []

    def __iter__(self):
        for chunk in self._stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                token = getattr(delta, "content", None) or ""
                if token:
                    self._chunks.append(token)
            yield chunk
        self._on_done("".join(self._chunks), chunk if "chunk" in dir() else None)  # type: ignore[possibly-undefined]

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


class _AsyncStreamWrapper:
    """Wraps an AsyncStream[ChatCompletionChunk] to reconstruct the full response."""

    def __init__(self, stream: AsyncIterator, on_done) -> None:
        self._stream = stream
        self._on_done = on_done
        self._chunks: list[str] = []
        self._last_chunk: Any = None

    def __aiter__(self):
        return self._aiter()

    async def _aiter(self):
        async for chunk in self._stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                token = getattr(delta, "content", None) or ""
                if token:
                    self._chunks.append(token)
            self._last_chunk = chunk
            yield chunk
        await self._on_done("".join(self._chunks), self._last_chunk)

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


# ---------------------------------------------------------------------------
# ChatCompletions interceptor
# ---------------------------------------------------------------------------


class ReplayOSOpenAIInterceptor(BaseInterceptor):
    """Monkey-patches openai ≥ 1.0 ChatCompletions to emit ReplayOS events.

    Captures both the outgoing prompt and the returned response.
    Handles streaming (``stream=True``) transparently.

    Install once at application startup::

        interceptor = ReplayOSOpenAIInterceptor(tracer)
        interceptor.install()
        # ... all openai calls are now traced ...
        interceptor.uninstall()
    """

    def __init__(self, tracer: Optional[Tracer] = None) -> None:
        super().__init__(tracer or get_tracer())
        self._orig_sync_create = None
        self._orig_async_create = None

    def install(self) -> None:
        try:
            from openai.resources.chat.completions import (  # type: ignore[import]
                AsyncCompletions,
                Completions,
            )
        except ImportError:
            logger.warning("openai not installed — skipping interceptor installation")
            return

        self._orig_sync_create = Completions.create
        self._orig_async_create = AsyncCompletions.create

        Completions.create = self._wrap_sync(self._orig_sync_create)
        AsyncCompletions.create = self._wrap_async(self._orig_async_create)

        logger.info("OpenAI interceptor installed (sync + async)")

    def uninstall(self) -> None:
        try:
            from openai.resources.chat.completions import (  # type: ignore[import]
                AsyncCompletions,
                Completions,
            )

            if self._orig_sync_create is not None:
                Completions.create = self._orig_sync_create
            if self._orig_async_create is not None:
                AsyncCompletions.create = self._orig_async_create

            self._orig_sync_create = None
            self._orig_async_create = None
            logger.info("OpenAI interceptor uninstalled")
        except Exception as exc:
            logger.error("Error uninstalling OpenAI interceptor: %s", exc)

    # ------------------------------------------------------------------
    # Sync wrapper
    # ------------------------------------------------------------------

    def _wrap_sync(self, original):
        tracer = self.tracer

        @wraps(original)
        def wrapper(self_inner, *args, **kwargs):
            start = time.time()
            messages = kwargs.get("messages") or (args[0] if args else [])
            model = kwargs.get("model", "unknown")
            user_msg, system_prompt = _messages_to_prompt(messages)

            _emit_sync(
                tracer,
                PromptEvent(
                    event_type=EventType.PROMPT,
                    user_message=user_msg,
                    system_prompt=system_prompt,
                    model_name=model,
                    temperature=kwargs.get("temperature"),
                    max_tokens=kwargs.get("max_tokens"),
                ),
            )

            streaming = kwargs.get("stream", False)

            try:
                response = original(self_inner, *args, **kwargs)
            except Exception as exc:
                latency_ms = (time.time() - start) * 1000
                _emit_sync(
                    tracer,
                    ModelResponseEvent(
                        event_type=EventType.MODEL_RESPONSE,
                        model_name=model,
                        response_text=f"[ERROR] {type(exc).__name__}: {exc}",
                        latency_ms=latency_ms,
                        finish_reason="error",
                    ),
                )
                raise

            if streaming:

                def on_done(text: str, last_chunk: Any) -> None:
                    latency_ms = (time.time() - start) * 1000
                    _emit_sync(
                        tracer,
                        ModelResponseEvent(
                            event_type=EventType.MODEL_RESPONSE,
                            model_name=model,
                            response_text=text,
                            latency_ms=latency_ms,
                            finish_reason="stop",
                        ),
                    )

                return _SyncStreamWrapper(response, on_done)

            # Non-streaming
            latency_ms = (time.time() - start) * 1000
            text = (response.choices[0].message.content if response.choices else "") or ""
            finish_reason = response.choices[0].finish_reason if response.choices else None
            _emit_sync(
                tracer,
                ModelResponseEvent(
                    event_type=EventType.MODEL_RESPONSE,
                    model_name=response.model or model,
                    response_text=text,
                    latency_ms=latency_ms,
                    tokens_used=_normalise_tokens(getattr(response, "usage", None)),
                    finish_reason=finish_reason,
                ),
            )
            return response

        return wrapper

    # ------------------------------------------------------------------
    # Async wrapper
    # ------------------------------------------------------------------

    def _wrap_async(self, original):
        tracer = self.tracer

        @wraps(original)
        async def wrapper(self_inner, *args, **kwargs):
            start = time.time()
            messages = kwargs.get("messages") or (args[0] if args else [])
            model = kwargs.get("model", "unknown")
            user_msg, system_prompt = _messages_to_prompt(messages)

            ctx = current_context()
            if ctx is not None:
                try:
                    await tracer.emit_prompt(
                        user_message=user_msg,
                        system_prompt=system_prompt,
                        model_name=model,
                        temperature=kwargs.get("temperature"),
                        max_tokens=kwargs.get("max_tokens"),
                    )
                except Exception as exc:
                    logger.debug("Failed to emit prompt: %s", exc)

            streaming = kwargs.get("stream", False)

            try:
                response = await original(self_inner, *args, **kwargs)
            except Exception as exc:
                if ctx is not None:
                    latency_ms = (time.time() - start) * 1000
                    try:
                        await tracer.emit_model_response(
                            response_text=f"[ERROR] {type(exc).__name__}: {exc}",
                            model_name=model,
                            latency_ms=latency_ms,
                            finish_reason="error",
                        )
                    except Exception:
                        pass
                raise

            if streaming:

                async def on_done(text: str, last_chunk: Any) -> None:
                    if ctx is None:
                        return
                    latency_ms = (time.time() - start) * 1000
                    try:
                        await tracer.emit_model_response(
                            response_text=text,
                            model_name=model,
                            latency_ms=latency_ms,
                            finish_reason="stop",
                        )
                    except Exception as exc:
                        logger.debug("Failed to emit streaming response: %s", exc)

                return _AsyncStreamWrapper(response, on_done)

            # Non-streaming
            if ctx is not None:
                latency_ms = (time.time() - start) * 1000
                text = (response.choices[0].message.content if response.choices else "") or ""
                finish_reason = response.choices[0].finish_reason if response.choices else None
                try:
                    await tracer.emit_model_response(
                        response_text=text,
                        model_name=response.model or model,
                        latency_ms=latency_ms,
                        tokens_used=_normalise_tokens(getattr(response, "usage", None)),
                        finish_reason=finish_reason,
                    )
                except Exception as exc:
                    logger.debug("Failed to emit model response: %s", exc)

            return response

        return wrapper


# ---------------------------------------------------------------------------
# OpenAI Agents SDK hooks
# ---------------------------------------------------------------------------


class ReplayOSAgentsHooks:
    """RunHooks implementation for the openai-agents SDK.

    Captures agent lifecycle events and emits them as ReplayOS events.

    Usage::

        from agents import Runner
        from causality_sdk.interceptors.openai import ReplayOSAgentsHooks

        hooks = ReplayOSAgentsHooks(tracer)
        result = await Runner.run(my_agent, "input", hooks=hooks)
    """

    def __init__(self, tracer: Optional[Tracer] = None) -> None:
        self.tracer = tracer or get_tracer()
        self._agent_starts: dict[str, float] = {}
        self._tool_starts: dict[str, float] = {}

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        """Capture agent execution start."""
        agent_name = getattr(agent, "name", str(agent))
        self._agent_starts[agent_name] = time.time()

        ctx = current_context()
        if ctx is None:
            return
        try:
            await self.tracer.emit(
                ActionEvent(
                    event_type=EventType.ACTION,
                    action_type="agent_start",
                    target=agent_name,
                    parameters={
                        "instructions": getattr(agent, "instructions", ""),
                        "model": getattr(agent, "model", ""),
                    },
                    duration_ms=0,
                    success=True,
                )
            )
        except Exception as exc:
            logger.debug("on_agent_start emit failed: %s", exc)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        """Capture agent execution end with final output."""
        agent_name = getattr(agent, "name", str(agent))
        start = self._agent_starts.pop(agent_name, time.time())
        duration_ms = (time.time() - start) * 1000

        ctx = current_context()
        if ctx is None:
            return
        try:
            await self.tracer.emit(
                ActionEvent(
                    event_type=EventType.ACTION,
                    action_type="agent_end",
                    target=agent_name,
                    parameters={"output": str(output)[:2000]},
                    duration_ms=duration_ms,
                    success=True,
                )
            )
        except Exception as exc:
            logger.debug("on_agent_end emit failed: %s", exc)

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        """Capture tool invocation start."""
        tool_name = getattr(tool, "name", str(tool))
        key = f"{getattr(agent, 'name', '')}:{tool_name}"
        self._tool_starts[key] = time.time()

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        """Capture tool invocation end with result."""
        tool_name = getattr(tool, "name", str(tool))
        key = f"{getattr(agent, 'name', '')}:{tool_name}"
        start = self._tool_starts.pop(key, time.time())
        duration_ms = (time.time() - start) * 1000

        ctx = current_context()
        if ctx is None:
            return
        try:
            await self.tracer.emit(
                ToolCallEvent(
                    event_type=EventType.TOOL_CALL,
                    tool_name=tool_name,
                    input_args={},  # input captured at start if available
                    output=str(result)[:2000],
                    duration_ms=duration_ms,
                    success=True,
                )
            )
        except Exception as exc:
            logger.debug("on_tool_end emit failed: %s", exc)

    async def on_handoff(self, context: Any, from_agent: Any, to_agent: Any) -> None:
        """Capture agent handoff events."""
        ctx = current_context()
        if ctx is None:
            return
        try:
            await self.tracer.emit(
                ActionEvent(
                    event_type=EventType.ACTION,
                    action_type="agent_handoff",
                    target=getattr(to_agent, "name", str(to_agent)),
                    parameters={
                        "from_agent": getattr(from_agent, "name", str(from_agent)),
                        "to_agent": getattr(to_agent, "name", str(to_agent)),
                    },
                    duration_ms=0,
                    success=True,
                )
            )
        except Exception as exc:
            logger.debug("on_handoff emit failed: %s", exc)
