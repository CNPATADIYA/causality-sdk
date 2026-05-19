"""Tests for the core Tracer (tracer.py).

Covers:
- Initialization and lifecycle (start / stop / idempotency)
- Every emit_* method: field mapping, causality, return value
- Sequence numbers increment within a trace and reset across traces
- Context requirement: all emit methods raise without active context
- Global singleton (configure / get_tracer)
- Internal _make_envelope: trace_id / agent_id / tenant_id from context
- Concurrent emission across multiple asyncio tasks
"""

import asyncio
from uuid import uuid4

import pytest

from causality_sdk.core.context import async_new_trace, new_trace
from causality_sdk.core.tracer import Tracer, configure, get_tracer
from causality_sdk.schemas.events import (
    CheckpointState,
    MemoryOperation,
)
from tests.conftest import drain_ring

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestTracerInit:
    def test_defaults(self, tracer_config):
        # We can't call Tracer() here (it would create real HTTPTransport)
        # so just verify TracerConfig fields
        assert tracer_config.agent_id == "test-agent"
        assert tracer_config.tenant_id == "test-tenant"
        assert tracer_config.schema_version == "1.0"
        assert tracer_config.sdk_version == "0.1.0"

    async def test_running_after_start(self, tracer):
        assert tracer._running is True

    async def test_not_running_after_stop(self, tracer):
        await tracer.stop()
        assert tracer._running is False

    async def test_start_idempotent(self, tracer):
        await tracer.start()
        assert tracer._running is True

    async def test_stop_idempotent(self, tracer):
        await tracer.stop()
        await tracer.stop()
        assert tracer._running is False

    async def test_multiple_start_stop_cycles(
        self, tracer_config, mock_transport, mock_storage, monkeypatch
    ):
        monkeypatch.setattr("causality_sdk.core.tracer.build_transport", lambda _: mock_transport)
        monkeypatch.setattr("causality_sdk.core.tracer.LocalStorage", lambda *a, **kw: mock_storage)
        t = Tracer(tracer_config)
        for _ in range(3):
            await t.start()
            assert t._running
            await t.stop()
            assert not t._running


# ---------------------------------------------------------------------------
# Context requirement
# ---------------------------------------------------------------------------


class TestContextRequirement:
    async def test_emit_without_context_raises(self, tracer):
        with pytest.raises(ValueError, match="No active trace context"):
            await tracer.emit_prompt(user_message="no context")

    async def test_model_response_requires_context(self, tracer):
        with pytest.raises(ValueError):
            await tracer.emit_model_response(response_text="x", model_name="m", latency_ms=1)

    async def test_tool_call_requires_context(self, tracer):
        with pytest.raises(ValueError):
            await tracer.emit_tool_call(tool_name="t", input_args={}, output=None, duration_ms=1)

    async def test_retrieval_requires_context(self, tracer):
        with pytest.raises(ValueError):
            await tracer.emit_retrieval(
                query="q", retrieval_source="db", documents=[], document_count=0
            )


# ---------------------------------------------------------------------------
# emit_prompt
# ---------------------------------------------------------------------------


class TestEmitPrompt:
    async def test_minimal(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_prompt(user_message="Hello")
        assert eid is not None
        assert tracer.total_emitted == 1

    async def test_returns_uuid(self, tracer):
        from uuid import UUID

        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_prompt(user_message="test")
        assert isinstance(eid, UUID)

    async def test_full_args(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_prompt(
                user_message="What is AI?",
                system_prompt="You are helpful.",
                model_name="gpt-4",
                temperature=0.7,
                max_tokens=512,
                parameters={"top_p": 0.9},
                memory_chunks_used=["chunk1"],
                retrievals_used=[uuid4()],
                caused_by=[uuid4()],
                influenced_by=[uuid4()],
            )
        assert eid is not None

    async def test_each_call_unique_id(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            id1 = await tracer.emit_prompt(user_message="one")
            id2 = await tracer.emit_prompt(user_message="two")
        assert id1 != id2


# ---------------------------------------------------------------------------
# emit_model_response
# ---------------------------------------------------------------------------


class TestEmitModelResponse:
    async def test_minimal(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_model_response(
                response_text="Hello!", model_name="gpt-4", latency_ms=150.5
            )
        assert eid is not None

    async def test_full_args(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_model_response(
                response_text="Detail",
                model_name="claude-3-opus",
                latency_ms=250.0,
                finish_reason="stop",
                tokens_used={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                confidence_score=0.95,
                influenced_by_memories=["mem1"],
                influenced_by_retrievals=[uuid4()],
                triggered_by=uuid4(),
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_tool_call
# ---------------------------------------------------------------------------


class TestEmitToolCall:
    async def test_success(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_tool_call(
                tool_name="get_weather",
                input_args={"location": "NYC"},
                output={"temp": 72},
                duration_ms=50.0,
                success=True,
            )
        assert eid is not None

    async def test_failure(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_tool_call(
                tool_name="get_weather",
                input_args={"location": "INVALID"},
                output=None,
                duration_ms=25.0,
                success=False,
                error="Location not found",
                error_type="ValueError",
            )
        assert eid is not None

    async def test_with_triggered_by(self, tracer):
        model_response_id = uuid4()
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_tool_call(
                tool_name="search",
                input_args={"q": "test"},
                output={"results": []},
                duration_ms=100.0,
                triggered_by=model_response_id,
                model_response_text="I'll search for that",
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_action
# ---------------------------------------------------------------------------


class TestEmitAction:
    async def test_success(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_action(
                action_type="http_request",
                target="https://api.example.com",
                parameters={"method": "GET"},
                duration_ms=200.0,
                success=True,
                result="OK",
                result_code=200,
            )
        assert eid is not None

    async def test_irreversible_flag(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_action(
                action_type="db_delete",
                target="users_table",
                parameters={"id": 42},
                duration_ms=30.0,
                success=True,
                irreversible=True,
                caused_by=uuid4(),
                decision_chain=[uuid4(), uuid4()],
            )
        assert eid is not None

    async def test_failure(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_action(
                action_type="file_write",
                target="/protected.txt",
                parameters={},
                duration_ms=10.0,
                success=False,
                error="Permission denied",
                result_code=403,
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_retrieval
# ---------------------------------------------------------------------------


class TestEmitRetrieval:
    async def test_minimal(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_retrieval(
                query="ml", retrieval_source="vector_db", documents=[], document_count=0
            )
        assert eid is not None

    async def test_full_args(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_retrieval(
                query="what is RL?",
                retrieval_source="knowledge_base",
                documents=[{"id": "doc1", "text": "RL is..."}],
                document_count=1,
                retrieval_duration_ms=100.0,
                confidence_scores=[0.95],
                embedding_model="all-MiniLM-L6-v2",
                filters_applied={"category": "ai"},
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_memory_read / emit_memory_write
# ---------------------------------------------------------------------------


class TestEmitMemory:
    def _make_op(self, chunk_id: str = "chunk1") -> MemoryOperation:
        return MemoryOperation(
            memory_chunk_id=chunk_id,
            source="user_input",
            content_preview="some content",
        )

    async def test_memory_read_minimal(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_memory_read(
                memory_chunks=[self._make_op()],
                match_count=1,
            )
        assert eid is not None

    async def test_memory_read_full(self, tracer):
        ops = [self._make_op("c1"), self._make_op("c2")]
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_memory_read(
                memory_chunks=ops,
                query="user preferences",
                query_type="similarity_search",
                retrieval_method="vector_search",
                access_duration_ms=75.0,
                match_count=2,
                filter_criteria={"user_id": "123"},
            )
        assert eid is not None

    async def test_memory_write_minimal(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_memory_write(
                memory_chunks=[self._make_op()],
                write_type="new_chunk",
                total_chunks=5,
            )
        assert eid is not None

    async def test_memory_write_full(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_memory_write(
                memory_chunks=[self._make_op()],
                write_type="update",
                total_chunks=10,
                memory_size_bytes=5120,
                write_duration_ms=50.0,
                affected_retrievals=3,
                source_event_id=uuid4(),
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_checkpoint
# ---------------------------------------------------------------------------


class TestEmitCheckpoint:
    async def test_minimal(self, tracer):
        state = CheckpointState(agent_context={"step": 1})
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_checkpoint(state=state)
        assert eid is not None

    async def test_full_args(self, tracer):
        state = CheckpointState(
            memory_state={"k": "v"},
            environment_state={"env": "prod"},
            agent_context={"step": 5},
            conversation_history=[{"role": "user", "content": "hi"}],
        )
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_checkpoint(
                state=state,
                reason="periodic",
                state_size_uncompressed=10240,
                state_size_compressed=2048,
                s3_key="checkpoints/sess/5",
                interval_sequence=5,
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# emit_policy_decision
# ---------------------------------------------------------------------------


class TestEmitPolicyDecision:
    async def test_allow(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_policy_decision(
                policy_name="action_guard",
                decision="allow",
                reasoning="Within safety bounds",
                confidence=0.99,
                policy_version="1.0",
                attributes_evaluated={"risk": "low"},
                evaluated_action="send_email",
            )
        assert eid is not None

    async def test_deny_blocking(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            eid = await tracer.emit_policy_decision(
                policy_name="resource_limit",
                decision="deny",
                reasoning="Exceeds quota",
                blocking=True,
            )
        assert eid is not None


# ---------------------------------------------------------------------------
# Causality and sequence
# ---------------------------------------------------------------------------


class TestCausalityAndSequence:
    async def test_causality_chain(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            pid = await tracer.emit_prompt(user_message="test")
            rid = await tracer.emit_model_response(
                response_text="ok", model_name="gpt-4", latency_ms=100, caused_by=[pid]
            )
            tid = await tracer.emit_tool_call(
                tool_name="s", input_args={}, output={}, duration_ms=10, caused_by=[rid]
            )
        assert pid != rid != tid
        assert tracer.total_emitted == 3

    async def test_envelope_carries_trace_context(self, tracer):
        """Envelope must contain agent_id and tenant_id from the active context."""
        with new_trace(agent_id="my-agent", tenant_id="my-tenant") as ctx:
            await tracer.emit_prompt(user_message="check")
            events = drain_ring(tracer)

        assert len(events) == 1
        env = events[0]
        assert env.agent_id == "my-agent"
        assert env.tenant_id == "my-tenant"
        assert env.trace_id == ctx.trace_id

    async def test_sequence_numbers_increment(self, tracer):
        seqs = []
        with new_trace(agent_id="a", tenant_id="t"):
            for _ in range(4):
                await tracer.emit_prompt(user_message="msg")
                events = drain_ring(tracer)
                seqs.append(events[0].sequence_number)

        assert seqs == sorted(seqs)
        assert len(set(seqs)) == 4  # all distinct

    async def test_sequence_resets_across_traces(self, tracer):
        seqs = []
        for _ in range(3):
            with new_trace(agent_id="a", tenant_id="t"):
                await tracer.emit_prompt(user_message="m")
                events = drain_ring(tracer)
                seqs.append(events[0].sequence_number)

        assert all(s == 0 for s in seqs)

    async def test_influenced_by_stored(self, tracer):
        influence = uuid4()
        with new_trace(agent_id="a", tenant_id="t"):
            await tracer.emit_prompt(user_message="hi", influenced_by=[influence])
            events = drain_ring(tracer)

        assert influence in events[0].influenced_by


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


class TestTracerStats:
    async def test_total_emitted_counts_all(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            for _ in range(7):
                await tracer.emit_prompt(user_message="x")
        assert tracer.total_emitted == 7

    async def test_pending_count_is_non_negative(self, tracer):
        with new_trace(agent_id="a", tenant_id="t"):
            await tracer.emit_prompt(user_message="x")
        assert tracer.pending_count >= 0


# ---------------------------------------------------------------------------
# Global singleton
# ---------------------------------------------------------------------------


class TestGlobalTracer:
    def test_configure_returns_tracer(self, tracer_config):
        t = configure(tracer_config)
        assert isinstance(t, Tracer)
        assert t.config.agent_id == tracer_config.agent_id

    def test_get_tracer_returns_configured(self, tracer_config):
        t = configure(tracer_config)
        assert get_tracer() is t

    def test_get_tracer_before_configure_raises(self):
        import causality_sdk.core.tracer as tm

        original = tm._global_tracer
        tm._global_tracer = None
        try:
            with pytest.raises(RuntimeError, match="not configured"):
                get_tracer()
        finally:
            tm._global_tracer = original


# ---------------------------------------------------------------------------
# Concurrent emission
# ---------------------------------------------------------------------------


class TestConcurrentEmission:
    async def test_concurrent_emits_all_captured(self, tracer):
        async def one_trace(i: int):
            async with async_new_trace(agent_id=f"a{i}", tenant_id="t"):
                await tracer.emit_prompt(user_message=f"msg-{i}")

        await asyncio.gather(*(one_trace(i) for i in range(10)))
        assert tracer.total_emitted == 10

    async def test_concurrent_traces_have_unique_trace_ids(self, tracer):
        collected: list = []

        async def one_trace(i: int):
            async with async_new_trace(agent_id=f"a{i}", tenant_id="t"):
                await tracer.emit_prompt(user_message=f"msg-{i}")
                events = drain_ring(tracer)
                if events:
                    collected.append(events[0].trace_id)

        await asyncio.gather(*(one_trace(i) for i in range(5)))
        assert len(set(collected)) == len(collected)  # all unique
