"""Tests for event schemas (schemas/events.py).

Covers:
- All 9 event payload types: creation with required fields
- EventEnvelope: wrapping every payload type
- EventBatch: construction and field validation
- Round-trip JSON serialisation / deserialisation (model_dump_json → model_validate_json)
- Pydantic validation errors for missing required fields and out-of-range values
- UUID uniqueness across independently-created envelopes
- Timestamp ordering for sequentially-created events
- Immutability (frozen model)
- Causality edge list fields
"""

import time
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from causality_sdk.schemas.events import (
    ActionEvent,
    CheckpointState,
    DocumentMetadata,
    EventBatch,
    EventEnvelope,
    EventType,
    MemoryOperation,
    MemoryReadEvent,
    MemoryWriteEvent,
    ModelResponseEvent,
    PolicyDecisionEvent,
    PromptEvent,
    ReplayCheckpointEvent,
    RetrievalEvent,
    ToolCallEvent,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _envelope(payload, **overrides) -> EventEnvelope:
    defaults = dict(
        event_id=uuid4(),
        event_type=payload.event_type,
        trace_id=uuid4(),
        span_id=uuid4(),
        agent_id="test-agent",
        session_id=uuid4(),
        tenant_id="test-tenant",
        timestamp=datetime.now(timezone.utc),
        sequence_number=0,
        payload=payload,
    )
    defaults.update(overrides)
    return EventEnvelope(**defaults)


def _prompt(**kw) -> PromptEvent:
    return PromptEvent(event_type=EventType.PROMPT, user_message="hi", **kw)


# ---------------------------------------------------------------------------
# PromptEvent
# ---------------------------------------------------------------------------


class TestPromptEvent:
    def test_minimal(self):
        e = PromptEvent(event_type=EventType.PROMPT, user_message="hello")
        assert e.user_message == "hello"
        assert e.system_prompt is None
        assert e.temperature is None

    def test_full(self):
        e = PromptEvent(
            event_type=EventType.PROMPT,
            user_message="What is AI?",
            system_prompt="Be concise.",
            model_name="gpt-4o",
            temperature=0.7,
            max_tokens=512,
            parameters={"top_p": 0.9},
            memory_chunks_used=["c1", "c2"],
            retrievals_used=[uuid4()],
        )
        assert e.model_name == "gpt-4o"
        assert e.temperature == 0.7

    def test_temperature_lower_bound(self):
        e = PromptEvent(event_type=EventType.PROMPT, user_message="x", temperature=0.0)
        assert e.temperature == 0.0

    def test_temperature_upper_bound(self):
        e = PromptEvent(event_type=EventType.PROMPT, user_message="x", temperature=2.0)
        assert e.temperature == 2.0

    def test_temperature_out_of_range_raises(self):
        with pytest.raises(ValidationError):
            PromptEvent(event_type=EventType.PROMPT, user_message="x", temperature=2.1)

    def test_temperature_negative_raises(self):
        with pytest.raises(ValidationError):
            PromptEvent(event_type=EventType.PROMPT, user_message="x", temperature=-0.1)

    def test_missing_user_message_raises(self):
        with pytest.raises(ValidationError):
            PromptEvent(event_type=EventType.PROMPT)

    def test_frozen(self):
        e = PromptEvent(event_type=EventType.PROMPT, user_message="x")
        with pytest.raises(Exception):
            e.user_message = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# RetrievalEvent
# ---------------------------------------------------------------------------


class TestRetrievalEvent:
    def test_minimal(self):
        e = RetrievalEvent(
            event_type=EventType.RETRIEVAL,
            query="search",
            retrieval_source="vector_db",
            documents=[],
            document_count=0,
        )
        assert e.query == "search"
        assert e.document_count == 0

    def test_with_documents_and_scores(self):
        e = RetrievalEvent(
            event_type=EventType.RETRIEVAL,
            query="q",
            retrieval_source="faiss",
            documents=[{"content": "text"}],
            document_count=1,
            confidence_scores=[0.95],
            embedding_model="all-MiniLM",
            document_metadata=[
                DocumentMetadata(
                    source="file.txt",
                    relevance_score=0.95,
                )
            ],
        )
        assert e.confidence_scores == [0.95]

    def test_negative_count_raises(self):
        with pytest.raises(ValidationError):
            RetrievalEvent(
                event_type=EventType.RETRIEVAL,
                query="q",
                retrieval_source="db",
                documents=[],
                document_count=-1,
            )


# ---------------------------------------------------------------------------
# ToolCallEvent
# ---------------------------------------------------------------------------


class TestToolCallEvent:
    def test_success(self):
        e = ToolCallEvent(
            event_type=EventType.TOOL_CALL,
            tool_name="calculator",
            input_args={"expr": "2+2"},
            output=4,
            duration_ms=10.0,
            success=True,
        )
        assert e.success is True
        assert e.error is None

    def test_failure(self):
        e = ToolCallEvent(
            event_type=EventType.TOOL_CALL,
            tool_name="calculator",
            input_args={"expr": "1/0"},
            output=None,
            duration_ms=5.0,
            success=False,
            error="Division by zero",
            error_type="ZeroDivisionError",
        )
        assert e.success is False
        assert e.error == "Division by zero"

    def test_negative_duration_raises(self):
        with pytest.raises(ValidationError):
            ToolCallEvent(
                event_type=EventType.TOOL_CALL,
                tool_name="t",
                input_args={},
                output=None,
                duration_ms=-1.0,
                success=True,
            )


# ---------------------------------------------------------------------------
# MemoryReadEvent / MemoryWriteEvent
# ---------------------------------------------------------------------------


class TestMemoryEvents:
    def _op(self, chunk_id: str = "c1") -> MemoryOperation:
        return MemoryOperation(memory_chunk_id=chunk_id, source="user_input")

    def test_memory_read_minimal(self):
        e = MemoryReadEvent(
            event_type=EventType.MEMORY_READ,
            memory_chunks=[self._op()],
            match_count=1,
        )
        assert e.match_count == 1

    def test_memory_read_full(self):
        e = MemoryReadEvent(
            event_type=EventType.MEMORY_READ,
            memory_chunks=[self._op("a"), self._op("b")],
            query="prefs",
            query_type="similarity_search",
            retrieval_method="vector_search",
            access_duration_ms=50.0,
            match_count=2,
            filter_criteria={"user": "123"},
        )
        assert e.match_count == 2
        assert e.query == "prefs"

    def test_memory_write_minimal(self):
        e = MemoryWriteEvent(
            event_type=EventType.MEMORY_WRITE,
            memory_chunks=[self._op()],
            write_type="new_chunk",
            total_chunks=1,
        )
        assert e.write_type == "new_chunk"

    def test_memory_write_full(self):
        e = MemoryWriteEvent(
            event_type=EventType.MEMORY_WRITE,
            memory_chunks=[self._op()],
            write_type="update",
            total_chunks=10,
            memory_size_bytes=4096,
            write_duration_ms=30.0,
            affected_retrievals=5,
            source_event_id=uuid4(),
        )
        assert e.affected_retrievals == 5

    def test_memory_operation_fields(self):
        op = MemoryOperation(
            memory_chunk_id="chunk-123",
            source="retrieval",
            content_hash="abc123",
            content_preview="first 500 chars...",
            embedding_model="text-embedding-ada-002",
        )
        assert op.memory_chunk_id == "chunk-123"
        assert op.source == "retrieval"


# ---------------------------------------------------------------------------
# ActionEvent
# ---------------------------------------------------------------------------


class TestActionEvent:
    def test_success(self):
        e = ActionEvent(
            event_type=EventType.ACTION,
            action_type="send_email",
            target="user@example.com",
            parameters={"subject": "Hello"},
            duration_ms=200.0,
            success=True,
        )
        assert e.irreversible is False

    def test_irreversible_flag(self):
        e = ActionEvent(
            event_type=EventType.ACTION,
            action_type="db_delete",
            target="users",
            parameters={},
            duration_ms=10.0,
            success=True,
            irreversible=True,
        )
        assert e.irreversible is True

    def test_decision_chain(self):
        chain = [uuid4(), uuid4()]
        e = ActionEvent(
            event_type=EventType.ACTION,
            action_type="deploy",
            target="prod",
            parameters={},
            duration_ms=5000.0,
            success=True,
            decision_chain=chain,
        )
        assert len(e.decision_chain) == 2


# ---------------------------------------------------------------------------
# ModelResponseEvent
# ---------------------------------------------------------------------------


class TestModelResponseEvent:
    def test_minimal(self):
        e = ModelResponseEvent(
            event_type=EventType.MODEL_RESPONSE,
            model_name="gpt-4",
            response_text="Hello!",
            latency_ms=150.0,
        )
        assert e.finish_reason is None
        assert e.confidence_score is None

    def test_full(self):
        e = ModelResponseEvent(
            event_type=EventType.MODEL_RESPONSE,
            model_name="claude-3-opus",
            response_text="Detailed response",
            latency_ms=300.0,
            finish_reason="stop",
            tokens_used={"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
            confidence_score=0.97,
            influenced_by_memories=["mem1"],
            influenced_by_retrievals=[uuid4()],
            triggered_by=uuid4(),
        )
        assert e.confidence_score == 0.97

    def test_confidence_score_upper_bound(self):
        with pytest.raises(ValidationError):
            ModelResponseEvent(
                event_type=EventType.MODEL_RESPONSE,
                model_name="m",
                response_text="x",
                latency_ms=0.0,
                confidence_score=1.5,
            )

    def test_confidence_score_lower_bound(self):
        with pytest.raises(ValidationError):
            ModelResponseEvent(
                event_type=EventType.MODEL_RESPONSE,
                model_name="m",
                response_text="x",
                latency_ms=0.0,
                confidence_score=-0.1,
            )

    def test_negative_latency_raises(self):
        with pytest.raises(ValidationError):
            ModelResponseEvent(
                event_type=EventType.MODEL_RESPONSE,
                model_name="m",
                response_text="x",
                latency_ms=-1.0,
            )


# ---------------------------------------------------------------------------
# PolicyDecisionEvent
# ---------------------------------------------------------------------------


class TestPolicyDecisionEvent:
    def test_allow(self):
        e = PolicyDecisionEvent(
            event_type=EventType.POLICY_DECISION,
            policy_name="content_filter",
            decision="allow",
            reasoning="Clean content",
        )
        assert e.blocking is False

    def test_deny_blocking(self):
        e = PolicyDecisionEvent(
            event_type=EventType.POLICY_DECISION,
            policy_name="safety_guard",
            decision="deny",
            reasoning="Harmful content",
            blocking=True,
            confidence=0.99,
        )
        assert e.blocking is True
        assert e.confidence == 0.99


# ---------------------------------------------------------------------------
# ReplayCheckpointEvent
# ---------------------------------------------------------------------------


class TestReplayCheckpointEvent:
    def test_minimal(self):
        e = ReplayCheckpointEvent(
            event_type=EventType.REPLAY_CHECKPOINT,
            checkpoint_id=uuid4(),
            state=CheckpointState(),
            state_size_uncompressed=0,
            reason="periodic",
        )
        assert e.compression_algorithm == "zstd"

    def test_with_state(self):
        state = CheckpointState(
            memory_state={"key": "val"},
            agent_context={"step": 10},
            conversation_history=[{"role": "user", "content": "hi"}],
        )
        e = ReplayCheckpointEvent(
            event_type=EventType.REPLAY_CHECKPOINT,
            checkpoint_id=uuid4(),
            state=state,
            state_size_uncompressed=1024,
            state_size_compressed=200,
            s3_key="checkpoints/sess/10.cbor",
            reason="major_decision",
            interval_sequence=10,
        )
        assert e.state.agent_context == {"step": 10}


# ---------------------------------------------------------------------------
# EventEnvelope round-trip for all payload types
# ---------------------------------------------------------------------------


class TestEventEnvelopeRoundTrip:
    def _round_trip(self, env: EventEnvelope) -> EventEnvelope:
        json_str = env.model_dump_json()
        return EventEnvelope.model_validate_json(json_str)

    def test_prompt_round_trip(self):
        env = _envelope(_prompt(model_name="gpt-4", temperature=0.5))
        restored = self._round_trip(env)
        assert restored.event_id == env.event_id
        assert restored.payload.user_message == "hi"
        assert restored.payload.model_name == "gpt-4"

    def test_retrieval_round_trip(self):
        payload = RetrievalEvent(
            event_type=EventType.RETRIEVAL,
            query="test",
            retrieval_source="db",
            documents=[{"text": "doc"}],
            document_count=1,
            confidence_scores=[0.9],
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.query == "test"
        assert restored.payload.confidence_scores == [0.9]

    def test_tool_call_round_trip(self):
        payload = ToolCallEvent(
            event_type=EventType.TOOL_CALL,
            tool_name="search",
            input_args={"q": "python"},
            output={"results": []},
            duration_ms=42.0,
            success=True,
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.tool_name == "search"
        assert restored.payload.duration_ms == 42.0

    def test_model_response_round_trip(self):
        payload = ModelResponseEvent(
            event_type=EventType.MODEL_RESPONSE,
            model_name="claude-3",
            response_text="Hello",
            latency_ms=100.0,
            tokens_used={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.tokens_used["prompt_tokens"] == 5

    def test_action_round_trip(self):
        payload = ActionEvent(
            event_type=EventType.ACTION,
            action_type="email",
            target="a@b.com",
            parameters={},
            duration_ms=100.0,
            success=True,
            irreversible=True,
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.irreversible is True

    def test_checkpoint_round_trip(self):
        payload = ReplayCheckpointEvent(
            event_type=EventType.REPLAY_CHECKPOINT,
            checkpoint_id=uuid4(),
            state=CheckpointState(agent_context={"n": 3}),
            state_size_uncompressed=512,
            reason="periodic",
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.state.agent_context == {"n": 3}

    def test_policy_decision_round_trip(self):
        payload = PolicyDecisionEvent(
            event_type=EventType.POLICY_DECISION,
            policy_name="p",
            decision="deny",
            reasoning="r",
            blocking=True,
        )
        restored = self._round_trip(_envelope(payload))
        assert restored.payload.blocking is True


# ---------------------------------------------------------------------------
# EventEnvelope: causality fields
# ---------------------------------------------------------------------------


class TestEventEnvelopeCausality:
    def test_caused_by_and_influenced_by(self):
        cause = uuid4()
        influence = uuid4()
        env = EventEnvelope(
            event_id=uuid4(),
            event_type=EventType.PROMPT,
            trace_id=uuid4(),
            span_id=uuid4(),
            agent_id="a",
            session_id=uuid4(),
            tenant_id="t",
            timestamp=datetime.now(timezone.utc),
            sequence_number=0,
            caused_by=[cause],
            influenced_by=[influence],
            payload=_prompt(),
        )
        assert cause in env.caused_by
        assert influence in env.influenced_by

    def test_schema_version_default(self):
        env = _envelope(_prompt())
        assert env.schema_version == "1.0"

    def test_source_framework_optional(self):
        env = _envelope(_prompt())
        assert env.source_framework is None


# ---------------------------------------------------------------------------
# EventBatch
# ---------------------------------------------------------------------------


class TestEventBatch:
    def test_batch_creation(self):
        events = [_envelope(_prompt()) for _ in range(3)]
        batch = EventBatch(
            events=events,
            batch_id=uuid4(),
            batch_timestamp=datetime.now(timezone.utc),
            event_count=3,
            total_size_bytes=9999,
        )
        assert batch.event_count == 3
        assert len(batch.events) == 3

    def test_zero_event_count_raises(self):
        with pytest.raises(ValidationError):
            EventBatch(
                events=[_envelope(_prompt())],
                batch_id=uuid4(),
                batch_timestamp=datetime.now(timezone.utc),
                event_count=0,  # ge=1 constraint
                total_size_bytes=100,
            )

    def test_zero_size_raises(self):
        with pytest.raises(ValidationError):
            EventBatch(
                events=[_envelope(_prompt())],
                batch_id=uuid4(),
                batch_timestamp=datetime.now(timezone.utc),
                event_count=1,
                total_size_bytes=0,  # ge=1 constraint
            )

    def test_round_trip_json(self):
        events = [_envelope(_prompt())]
        batch = EventBatch(
            events=events,
            batch_id=uuid4(),
            batch_timestamp=datetime.now(timezone.utc),
            event_count=1,
            total_size_bytes=500,
        )
        restored = EventBatch.model_validate_json(batch.model_dump_json())
        assert restored.batch_id == batch.batch_id
        assert len(restored.events) == 1


# ---------------------------------------------------------------------------
# UUID uniqueness
# ---------------------------------------------------------------------------


class TestUUIDUniqueness:
    def test_event_ids_are_unique(self):
        ids = [_envelope(_prompt()).event_id for _ in range(100)]
        assert len(set(ids)) == 100

    def test_trace_ids_are_unique(self):
        ids = [_envelope(_prompt()).trace_id for _ in range(50)]
        assert len(set(ids)) == 50


# ---------------------------------------------------------------------------
# Timestamp ordering
# ---------------------------------------------------------------------------


class TestTimestampOrdering:
    def test_sequential_timestamps_non_decreasing(self):
        envelopes = []
        for _ in range(10):
            envelopes.append(_envelope(_prompt()))
            time.sleep(0.001)

        timestamps = [e.timestamp for e in envelopes]
        for a, b in zip(timestamps, timestamps[1:]):
            assert a <= b

    def test_timestamp_is_utc_aware(self):
        env = _envelope(_prompt())
        assert env.timestamp.tzinfo is not None


# ---------------------------------------------------------------------------
# EventType enum
# ---------------------------------------------------------------------------


class TestEventTypeEnum:
    def test_all_values_defined(self):
        expected = {
            "prompt_event",
            "retrieval_event",
            "tool_call_event",
            "memory_read_event",
            "memory_write_event",
            "action_event",
            "model_response_event",
            "policy_decision_event",
            "replay_checkpoint_event",
        }
        actual = {e.value for e in EventType}
        assert actual == expected
