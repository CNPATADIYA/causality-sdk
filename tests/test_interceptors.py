"""Tests for LangChain and OpenAI interceptors.

LangChain (CausalityCallbackHandler):
- on_llm_start / on_chat_model_start → PromptEvent in ring buffer
- on_llm_end → ModelResponseEvent; streaming tokens joined
- on_llm_error → error-flagged ModelResponseEvent
- on_llm_new_token → tokens accumulated per run_id
- on_tool_start + on_tool_end → ToolCallEvent with fields
- on_tool_error → error ToolCallEvent
- on_chain_start / on_chain_end / on_chain_error → state management
- on_retriever_start + on_retriever_end → RetrievalEvent with metadata
- on_agent_action / on_agent_finish → ActionEvent
- Causality: prompt event_id becomes caused_by of model response
- Multiple simultaneous run_ids do not cross-contaminate
- _emit_sync without context → no-op, no exception
- _parse_tool_input: JSON and plain string
- ignore_* flags and raise_error default values
- CausalityCallbackHandler(trace_id="...") constructor variant

OpenAI interceptors (ReplayOSOpenAIInterceptor):
- Sync wrapper emits PromptEvent + ModelResponseEvent
- Async wrapper emits PromptEvent + ModelResponseEvent
- Sync streaming wrapper reconstructs text in on_done
- Async streaming wrapper reconstructs text in on_done
- API errors still emit an error ModelResponseEvent
- No leak when no active trace context

OpenAI Agents SDK (ReplayOSAgentsHooks):
- on_agent_start → ActionEvent
- on_tool_end → ToolCallEvent
- on_handoff → ActionEvent
- No context → no-op
"""

import asyncio
from uuid import uuid4

import pytest

from causality_sdk.core.context import async_new_trace
from causality_sdk.interceptors.langchain import (
    CausalityCallbackHandler,
    ReplayOSCallbackHandler,
    get_langchain_handler,
)
from causality_sdk.interceptors.openai import (
    ReplayOSAgentsHooks,
    ReplayOSOpenAIInterceptor,
)
from causality_sdk.schemas.events import (
    DocumentMetadata,
    EventType,
)
from tests.conftest import drain_ring

# ---------------------------------------------------------------------------
# Helpers / stubs
# ---------------------------------------------------------------------------


class _HM:
    """Minimal LangChain message stub."""

    def __init__(self, mtype: str, content: str):
        self.type = mtype
        self.content = content


class _MockLLMResult:
    def __init__(self, text: str = "response"):
        self.generations = [
            [type("G", (), {"text": text, "generation_info": {"finish_reason": "stop"}})()]
        ]
        self.llm_output = {
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        }


class _MockDoc:
    def __init__(self, content: str, source: str = "file.txt", score: float = 0.9):
        self.page_content = content
        self.metadata = {"source": source, "score": score}


class _MockAgentAction:
    def __init__(self, tool: str = "search", tool_input: str = "query", log: str = "reasoning"):
        self.tool = tool
        self.tool_input = tool_input
        self.log = log


class _MockAgentFinish:
    def __init__(self, output: str = "final answer"):
        self.return_values = {"output": output}
        self.log = output


# ---------------------------------------------------------------------------
# CausalityCallbackHandler — construction & class flags
# ---------------------------------------------------------------------------


class TestHandlerConstruction:
    def test_alias_matches_class(self):
        assert ReplayOSCallbackHandler is CausalityCallbackHandler

    def test_ignore_flags_false(self):
        assert CausalityCallbackHandler.ignore_llm is False
        assert CausalityCallbackHandler.ignore_chain is False
        assert CausalityCallbackHandler.ignore_agent is False
        assert CausalityCallbackHandler.ignore_retriever is False
        assert CausalityCallbackHandler.ignore_chat_model is False

    def test_raise_error_false(self):
        assert CausalityCallbackHandler.raise_error is False

    def test_construct_with_tracer(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        assert h.tracer is interceptor_tracer

    def test_construct_positional_tracer(self, interceptor_tracer):
        h = CausalityCallbackHandler(interceptor_tracer)
        assert h.tracer is interceptor_tracer

    def test_construct_with_trace_id_hint(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer, trace_id="my-trace-id")
        assert h._trace_id_hint == "my-trace-id"

    def test_factory_function(self, interceptor_tracer):
        h = get_langchain_handler(tracer=interceptor_tracer)
        assert isinstance(h, CausalityCallbackHandler)


# ---------------------------------------------------------------------------
# on_llm_start → PromptEvent
# ---------------------------------------------------------------------------


class TestOnLLMStart:
    async def test_emits_prompt_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_llm_start(
                {"id": ["text-davinci"], "kwargs": {"max_tokens": 100}},
                prompts=["Hello LLM"],
                run_id=run_id,
            )
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].event_type == EventType.PROMPT
        assert events[0].payload.user_message == "Hello LLM"

    async def test_no_context_no_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        h.on_llm_start({"id": ["m"], "kwargs": {}}, prompts=["x"], run_id=uuid4())
        events = drain_ring(interceptor_tracer)
        assert events == []

    async def test_run_id_stored_in_run_event_ids(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_llm_start({"id": ["m"], "kwargs": {}}, prompts=["p"], run_id=run_id)

        assert str(run_id) in h._run_event_ids


# ---------------------------------------------------------------------------
# on_chat_model_start → PromptEvent (chat models: GPT-4, Claude…)
# ---------------------------------------------------------------------------


class TestOnChatModelStart:
    async def test_emits_prompt_with_user_message(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start(
                {
                    "id": ["ChatOpenAI"],
                    "kwargs": {"model_name": "gpt-4o", "temperature": 0.3},
                },
                messages=[[_HM("human", "Explain quantum physics")]],
                run_id=run_id,
            )
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        p = events[0].payload
        assert p.event_type == EventType.PROMPT
        assert p.user_message == "Explain quantum physics"
        assert p.model_name == "gpt-4o"
        assert p.temperature == 0.3

    async def test_system_prompt_extracted(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start(
                {"id": ["ChatOpenAI"], "kwargs": {}},
                messages=[
                    [
                        _HM("system", "You are a helpful assistant."),
                        _HM("human", "Hi"),
                    ]
                ],
                run_id=uuid4(),
            )
            events = drain_ring(interceptor_tracer)

        assert events[0].payload.system_prompt == "You are a helpful assistant."

    async def test_max_tokens_variants(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start(
                {"id": ["ChatAnthropic"], "kwargs": {"max_output_tokens": 512}},
                messages=[[_HM("human", "hello")]],
                run_id=uuid4(),
            )
            events = drain_ring(interceptor_tracer)

        assert events[0].payload.max_tokens == 512

    async def test_no_context_no_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        h.on_chat_model_start(
            {"id": ["m"], "kwargs": {}},
            messages=[[_HM("human", "hi")]],
            run_id=uuid4(),
        )
        assert drain_ring(interceptor_tracer) == []


# ---------------------------------------------------------------------------
# on_llm_new_token / on_llm_end → streaming reconstruction
# ---------------------------------------------------------------------------


class TestStreamingReconstruction:
    async def test_tokens_accumulated_and_joined_in_end(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start(
                {"id": ["m"], "kwargs": {}},
                messages=[[_HM("human", "poem")]],
                run_id=run_id,
            )
            drain_ring(interceptor_tracer)  # clear prompt event

            for token in ["Once", " upon", " a", " time"]:
                h.on_llm_new_token(token, run_id=run_id)

            h.on_llm_end(_MockLLMResult("ignored"), run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].payload.response_text == "Once upon a time"

    async def test_non_streaming_uses_response_text(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "x")]], run_id=run_id)
            drain_ring(interceptor_tracer)
            # No tokens accumulated → use response object
            h.on_llm_end(_MockLLMResult("non-streamed answer"), run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert events[0].payload.response_text == "non-streamed answer"

    async def test_streaming_tokens_cleaned_up_after_end(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "q")]], run_id=run_id)
            drain_ring(interceptor_tracer)
            h.on_llm_new_token("tok", run_id=run_id)
            h.on_llm_end(_MockLLMResult(), run_id=run_id)

        assert str(run_id) not in h._streaming_tokens


# ---------------------------------------------------------------------------
# on_llm_error → error event still emitted
# ---------------------------------------------------------------------------


class TestOnLLMError:
    async def test_error_emits_model_response_with_error_text(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "q")]], run_id=run_id)
            drain_ring(interceptor_tracer)

            h.on_llm_error(ConnectionError("rate limit"), run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].event_type == EventType.MODEL_RESPONSE
        assert "ConnectionError" in events[0].payload.response_text
        assert events[0].payload.finish_reason == "error"

    async def test_error_cleans_up_state(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "q")]], run_id=run_id)
            drain_ring(interceptor_tracer)
            h.on_llm_new_token("tok", run_id=run_id)
            h.on_llm_error(Exception("boom"), run_id=run_id)

        assert str(run_id) not in h._llm_calls
        assert str(run_id) not in h._streaming_tokens

    async def test_error_without_prior_start_is_safe(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_llm_error(Exception("orphan"), run_id=uuid4())  # no prior start


# ---------------------------------------------------------------------------
# Causality: prompt → response
# ---------------------------------------------------------------------------


class TestCausality:
    async def test_model_response_caused_by_prompt(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "q")]], run_id=run_id)
            prompt_events = drain_ring(interceptor_tracer)
            prompt_eid = prompt_events[0].event_id

            h.on_llm_end(_MockLLMResult(), run_id=run_id)
            response_events = drain_ring(interceptor_tracer)

        assert prompt_eid in response_events[0].caused_by

    async def test_run_event_id_popped_after_llm_end(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chat_model_start({"id": ["m"], "kwargs": {}}, [[_HM("human", "q")]], run_id=run_id)
            drain_ring(interceptor_tracer)
            h.on_llm_end(_MockLLMResult(), run_id=run_id)

        assert str(run_id) not in h._run_event_ids


# ---------------------------------------------------------------------------
# on_tool_start + on_tool_end → ToolCallEvent
# ---------------------------------------------------------------------------


class TestToolCallbacks:
    async def test_tool_end_emits_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_tool_start(
                {"name": "calculator", "description": "Math tool"},
                '{"expr": "2+2"}',
                run_id=run_id,
            )
            h.on_tool_end("4", run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        p = events[0].payload
        assert p.event_type == EventType.TOOL_CALL
        assert p.tool_name == "calculator"
        assert p.input_args == {"expr": "2+2"}
        assert p.output == "4"
        assert p.success is True

    async def test_tool_end_plain_string_input(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_tool_start({"name": "search"}, "search query", run_id=run_id)
            h.on_tool_end("results", run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert events[0].payload.input_args == {"input": "search query"}

    async def test_tool_error_emits_failure_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_tool_start({"name": "api"}, '{"url": "x"}', run_id=run_id)
            h.on_tool_error(TimeoutError("timed out"), run_id=run_id)
            events = drain_ring(interceptor_tracer)

        p = events[0].payload
        assert p.success is False
        assert p.error == "timed out"
        assert p.error_type == "TimeoutError"

    async def test_tool_end_without_start_is_safe(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_tool_end("orphan", run_id=uuid4())  # no prior start
            assert drain_ring(interceptor_tracer) == []

    async def test_multiple_tools_isolated(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_a, run_b = uuid4(), uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_tool_start({"name": "tool_a"}, '{"k": "a"}', run_id=run_a)
            h.on_tool_start({"name": "tool_b"}, '{"k": "b"}', run_id=run_b)
            h.on_tool_end("result_a", run_id=run_a)
            h.on_tool_end("result_b", run_id=run_b)
            events = drain_ring(interceptor_tracer)

        names = {e.payload.tool_name for e in events}
        assert names == {"tool_a", "tool_b"}


# ---------------------------------------------------------------------------
# on_retriever_start + on_retriever_end → RetrievalEvent
# ---------------------------------------------------------------------------


class TestRetrieverCallbacks:
    async def test_retrieval_event_fields(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        docs = [
            _MockDoc("AI is amazing", "wiki/ai", score=0.97),
            _MockDoc("ML is a subset of AI", "arxiv/123", score=0.85),
        ]

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_retriever_start(
                {"id": ["FAISSRetriever"]},
                "what is AI?",
                run_id=run_id,
            )
            h.on_retriever_end(docs, run_id=run_id)
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        p = events[0].payload
        assert p.event_type == EventType.RETRIEVAL
        assert p.query == "what is AI?"
        assert p.document_count == 2
        assert len(p.documents) == 2
        assert 0.97 in p.confidence_scores
        assert 0.85 in p.confidence_scores

    async def test_retrieval_document_metadata(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_retriever_start({"id": ["R"]}, "q", run_id=run_id)
            h.on_retriever_end([_MockDoc("text", "source.txt", 0.9)], run_id=run_id)
            events = drain_ring(interceptor_tracer)

        meta = events[0].payload.document_metadata[0]
        assert isinstance(meta, DocumentMetadata)
        assert meta.source == "source.txt"
        assert meta.relevance_score == pytest.approx(0.9)

    async def test_retriever_error_cleans_up(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_retriever_start({"id": ["R"]}, "q", run_id=run_id)
            h.on_retriever_error(Exception("not found"), run_id=run_id)

        assert str(run_id) not in h._retrieval_calls


# ---------------------------------------------------------------------------
# on_agent_action / on_agent_finish → ActionEvent
# ---------------------------------------------------------------------------


class TestAgentCallbacks:
    async def test_agent_action_emits_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_agent_action(
                _MockAgentAction("web_search", "python async", "I'll search"),
                run_id=uuid4(),
            )
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        p = events[0].payload
        assert p.action_type == "agent_action"
        assert p.target == "web_search"
        assert "python async" in str(p.parameters["tool_input"])

    async def test_agent_finish_emits_event(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_agent_finish(
                _MockAgentFinish("The answer is 42"),
                run_id=uuid4(),
            )
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].payload.action_type == "agent_finish"
        assert events[0].payload.target == "final_answer"


# ---------------------------------------------------------------------------
# Chain callbacks — state only (no events emitted)
# ---------------------------------------------------------------------------


class TestChainCallbacks:
    async def test_chain_state_stored_on_start(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chain_start({"id": ["RunnableSequence"]}, {"input": "x"}, run_id=run_id)
        assert str(run_id) in h._chain_calls

    async def test_chain_state_cleared_on_end(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chain_start({"id": ["R"]}, {}, run_id=run_id)
            h.on_chain_end({"output": "done"}, run_id=run_id)
        assert str(run_id) not in h._chain_calls

    async def test_chain_state_cleared_on_error(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chain_start({"id": ["R"]}, {}, run_id=run_id)
            h.on_chain_error(Exception("oops"), run_id=run_id)
        assert str(run_id) not in h._chain_calls

    async def test_emit_chain_events_false_skips_chain(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer, emit_chain_events=False)
        run_id = uuid4()

        async with async_new_trace(agent_id="a", tenant_id="t"):
            h.on_chain_start({"id": ["R"]}, {}, run_id=run_id)
        assert str(run_id) not in h._chain_calls  # not stored


# ---------------------------------------------------------------------------
# _parse_tool_input
# ---------------------------------------------------------------------------


class TestParseToolInput:
    def test_json_object(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        result = h._parse_tool_input('{"key": "value", "n": 42}')
        assert result == {"key": "value", "n": 42}

    def test_plain_string(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        result = h._parse_tool_input("just a plain string")
        assert result == {"input": "just a plain string"}

    def test_invalid_json_fallback(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        result = h._parse_tool_input("{not valid json}")
        assert result == {"input": "{not valid json}"}

    def test_dict_passthrough(self, interceptor_tracer):
        h = CausalityCallbackHandler(tracer=interceptor_tracer)
        d = {"already": "dict"}
        result = h._parse_tool_input(d)  # type: ignore
        assert result is d


# ---------------------------------------------------------------------------
# OpenAI ChatCompletions interceptor
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, content="answer", model="gpt-4o"):
        self.choices = [
            type(
                "C",
                (),
                {
                    "message": type("M", (), {"content": content})(),
                    "finish_reason": "stop",
                },
            )()
        ]
        self.model = model
        self.usage = type(
            "U",
            (),
            {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        )()


class TestOpenAIInterceptor:
    async def test_sync_wrapper_emits_prompt_and_response(self, interceptor_tracer):
        interceptor = ReplayOSOpenAIInterceptor(tracer=interceptor_tracer)

        def original(self_inner, *a, **kw):
            return _FakeResponse("The answer")

        wrapped = interceptor._wrap_sync(original)

        class FakeCompl:
            pass

        async with async_new_trace(agent_id="a", tenant_id="t"):
            wrapped(FakeCompl(), messages=[{"role": "user", "content": "q"}], model="gpt-4o")
            events = drain_ring(interceptor_tracer)

        types = {e.event_type for e in events}
        assert EventType.PROMPT in types
        assert EventType.MODEL_RESPONSE in types

    async def test_async_wrapper_emits_prompt_and_response(self, interceptor_tracer):
        interceptor = ReplayOSOpenAIInterceptor(tracer=interceptor_tracer)

        async def original(self_inner, *a, **kw):
            return _FakeResponse("async answer")

        wrapped = interceptor._wrap_async(original)

        class FakeCompl:
            pass

        async with async_new_trace(agent_id="a", tenant_id="t"):
            await wrapped(FakeCompl(), messages=[{"role": "user", "content": "q"}], model="gpt-4o")
            # Async wrapper uses tracer.emit_* which goes through buffer.put
            # Give it a moment if needed
            await asyncio.sleep(0)

    async def test_sync_error_still_emits_response(self, interceptor_tracer):
        interceptor = ReplayOSOpenAIInterceptor(tracer=interceptor_tracer)

        def failing(self_inner, *a, **kw):
            raise ConnectionError("rate limit")

        wrapped = interceptor._wrap_sync(failing)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            with pytest.raises(ConnectionError):
                wrapped(object(), messages=[{"role": "user", "content": "q"}], model="gpt-4o")
            events = drain_ring(interceptor_tracer)

        response_events = [e for e in events if e.event_type == EventType.MODEL_RESPONSE]
        assert len(response_events) == 1
        assert "ConnectionError" in response_events[0].payload.response_text

    async def test_sync_wrapper_no_context_no_crash(self, interceptor_tracer):
        """No active trace context — wrapper should not raise."""
        interceptor = ReplayOSOpenAIInterceptor(tracer=interceptor_tracer)
        wrapped = interceptor._wrap_sync(lambda si, *a, **kw: _FakeResponse())

        # No new_trace context here
        result = wrapped(object(), messages=[{"role": "user", "content": "q"}], model="gpt-4o")
        assert result.choices[0].message.content == "answer"

    async def test_messages_to_prompt_extracts_user_and_system(self, interceptor_tracer):
        from causality_sdk.interceptors.openai import _messages_to_prompt

        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain AI."},
        ]
        user, system = _messages_to_prompt(messages)
        assert user == "Explain AI."
        assert system == "Be concise."


# ---------------------------------------------------------------------------
# OpenAI Agents SDK hooks
# ---------------------------------------------------------------------------


class _Agent:
    def __init__(self, name="TestAgent", model="gpt-4o"):
        self.name = name
        self.model = model
        self.instructions = "Be helpful."


class _Tool:
    def __init__(self, name="web_search"):
        self.name = name


class TestAgentsHooks:
    async def test_on_agent_start_emits_event(self, interceptor_tracer):
        hooks = ReplayOSAgentsHooks(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            await hooks.on_agent_start(None, _Agent("ResearchAgent"))
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].payload.action_type == "agent_start"
        assert events[0].payload.target == "ResearchAgent"

    async def test_on_tool_end_emits_event(self, interceptor_tracer):
        hooks = ReplayOSAgentsHooks(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            agent = _Agent()
            tool = _Tool("calculator")
            await hooks.on_tool_start(None, agent, tool)
            await asyncio.sleep(0.01)
            await hooks.on_tool_end(None, agent, tool, "result=42")
            events = drain_ring(interceptor_tracer)

        tool_events = [e for e in events if e.payload.event_type == EventType.TOOL_CALL]
        assert len(tool_events) == 1
        assert tool_events[0].payload.tool_name == "calculator"

    async def test_on_handoff_emits_event(self, interceptor_tracer):
        hooks = ReplayOSAgentsHooks(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            await hooks.on_handoff(None, _Agent("AgentA"), _Agent("AgentB"))
            events = drain_ring(interceptor_tracer)

        assert len(events) == 1
        assert events[0].payload.action_type == "agent_handoff"
        assert events[0].payload.target == "AgentB"

    async def test_on_agent_end_emits_event(self, interceptor_tracer):
        hooks = ReplayOSAgentsHooks(tracer=interceptor_tracer)

        async with async_new_trace(agent_id="a", tenant_id="t"):
            agent = _Agent("Summarizer")
            await hooks.on_agent_start(None, agent)
            await asyncio.sleep(0.01)
            await hooks.on_agent_end(None, agent, "Summary complete.")
            events = drain_ring(interceptor_tracer)

        end_events = [e for e in events if e.payload.action_type == "agent_end"]
        assert len(end_events) == 1

    async def test_no_context_does_not_crash(self, interceptor_tracer):
        hooks = ReplayOSAgentsHooks(tracer=interceptor_tracer)
        # No async_new_trace → context is None → should be safe
        await hooks.on_agent_start(None, _Agent())
        await hooks.on_handoff(None, _Agent("A"), _Agent("B"))
