"""Main tracing engine for event emission and management.

Central API for creating and emitting events. Manages buffer lifecycle,
context propagation, and transport.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4

from causality_sdk.core.buffer import BufferConfig, EventBuffer
from causality_sdk.core.context import TraceContext, get_or_raise
from causality_sdk.core.transport import TransportConfig, build_transport
from causality_sdk.schemas.events import (
    ActionEvent,
    CheckpointState,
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
from causality_sdk.storage.local import LocalStorage

logger = logging.getLogger(__name__)


@dataclass
class TracerConfig:
    """Configuration for event tracer."""

    agent_id: str
    tenant_id: str
    session_id: Optional[UUID] = None
    api_url: str = "http://localhost:8000"
    api_key: Optional[str] = None
    kafka_bootstrap: Optional[str] = None
    buffer_config: BufferConfig = field(default_factory=BufferConfig)
    source_framework: Optional[str] = None
    enable_local_storage: bool = True
    local_db_path: str = "~/.replayos/events.db"
    schema_version: str = "1.0"
    sdk_version: str = "0.1.0"


class Tracer:
    """Main event tracing engine."""

    def __init__(self, config: TracerConfig):
        """Initialize tracer.

        Args:
            config: Tracer configuration
        """
        self.config = config
        self._transport = build_transport(
            TransportConfig(
                base_url=config.api_url,
                api_key=config.api_key,
                kafka_bootstrap=config.kafka_bootstrap,
            )
        )
        self._local_storage = LocalStorage(config.local_db_path)
        self._buffer = EventBuffer(config.buffer_config, self._transport, self._local_storage)
        self._running = False

    async def start(self) -> None:
        """Start tracer (buffer background task)."""
        if self._running:
            return
        self._running = True
        await self._buffer.start()
        logger.info(
            "Tracer started: agent_id=%s, tenant_id=%s", self.config.agent_id, self.config.tenant_id
        )

    async def stop(self) -> None:
        """Stop tracer (graceful flush and shutdown)."""
        if not self._running:
            return
        self._running = False
        await self._buffer.stop()
        logger.info("Tracer stopped")

    async def emit(
        self,
        payload,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit a typed event payload.

        Args:
            payload: Event payload (PromptEvent, ModelResponseEvent, etc.)
            caused_by: List of event IDs that caused this event
            influenced_by: List of event IDs that influenced this event

        Returns:
            UUID of the emitted event

        Raises:
            ValueError: If no active trace context
        """
        ctx = get_or_raise()
        envelope = self._make_envelope(payload, caused_by, influenced_by, ctx)
        await self._buffer.put(envelope)
        return envelope.event_id

    def _make_envelope(
        self,
        payload,
        caused_by: Optional[list[UUID]],
        influenced_by: Optional[list[UUID]],
        ctx: TraceContext,
    ) -> EventEnvelope:
        """Create EventEnvelope from payload and context.

        Args:
            payload: Event payload
            caused_by: Direct cause event IDs
            influenced_by: Influencing event IDs
            ctx: Current trace context

        Returns:
            Complete EventEnvelope
        """
        return EventEnvelope(
            event_id=uuid4(),
            event_type=payload.event_type,
            trace_id=ctx.trace_id,
            span_id=ctx.span_id,
            parent_event_id=None,  # Managed by context.py
            agent_id=ctx.agent_id,
            session_id=ctx.session_id,
            tenant_id=ctx.tenant_id,
            timestamp=datetime.now(timezone.utc),
            sequence_number=ctx.next_sequence(),
            schema_version=ctx.schema_version,
            caused_by=caused_by or [],
            influenced_by=influenced_by or [],
            source_framework=ctx.source_framework,
            sdk_version=ctx.sdk_version,
            payload=payload,
        )

    async def emit_prompt(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        parameters: Optional[dict] = None,
        memory_chunks_used: Optional[list[str]] = None,
        retrievals_used: Optional[list[UUID]] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit PromptEvent.

        Args:
            user_message: User's message to LLM
            system_prompt: System prompt (optional)
            model_name: LLM model name (optional)
            temperature: Temperature parameter (optional)
            max_tokens: Max tokens parameter (optional)
            parameters: Other LLM parameters (optional)
            memory_chunks_used: Memory IDs in context (optional)
            retrievals_used: RetrievalEvent IDs (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted PromptEvent
        """
        payload = PromptEvent(
            event_type=EventType.PROMPT,
            system_prompt=system_prompt,
            user_message=user_message,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            parameters=parameters or {},
            memory_chunks_used=memory_chunks_used or [],
            retrievals_used=retrievals_used or [],
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_model_response(
        self,
        response_text: str,
        model_name: str,
        latency_ms: float,
        finish_reason: Optional[str] = None,
        tokens_used: Optional[dict[str, int]] = None,
        confidence_score: Optional[float] = None,
        influenced_by_memories: Optional[list[str]] = None,
        influenced_by_retrievals: Optional[list[UUID]] = None,
        triggered_by: Optional[UUID] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit ModelResponseEvent.

        Args:
            response_text: Model's text response
            model_name: LLM model name
            latency_ms: Response latency in milliseconds
            finish_reason: Why model stopped (optional)
            tokens_used: Token usage dict (optional)
            confidence_score: Model confidence [0, 1] (optional)
            influenced_by_memories: Memory chunk IDs (optional)
            influenced_by_retrievals: RetrievalEvent IDs (optional)
            triggered_by: PromptEvent ID that triggered this (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted ModelResponseEvent
        """
        payload = ModelResponseEvent(
            event_type=EventType.MODEL_RESPONSE,
            model_name=model_name,
            response_text=response_text,
            finish_reason=finish_reason,
            tokens_used=tokens_used,
            confidence_score=confidence_score,
            latency_ms=latency_ms,
            influenced_by_memories=influenced_by_memories or [],
            influenced_by_retrievals=influenced_by_retrievals or [],
            triggered_by=triggered_by,
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_tool_call(
        self,
        tool_name: str,
        input_args: dict[str, Any],
        output: Any,
        duration_ms: float,
        success: bool = True,
        error: Optional[str] = None,
        error_type: Optional[str] = None,
        triggered_by: Optional[UUID] = None,
        model_response_text: Optional[str] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit ToolCallEvent.

        Args:
            tool_name: Name of tool/function called
            input_args: Arguments passed to tool
            output: Return value from tool
            duration_ms: Execution time in milliseconds
            success: Whether call succeeded (default: True)
            error: Error message if failed (optional)
            error_type: Exception type if failed (optional)
            triggered_by: ModelResponseEvent ID (optional)
            model_response_text: Response text that triggered call (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted ToolCallEvent
        """
        payload = ToolCallEvent(
            event_type=EventType.TOOL_CALL,
            tool_name=tool_name,
            input_args=input_args,
            output=output,
            duration_ms=duration_ms,
            success=success,
            error=error,
            error_type=error_type,
            triggered_by=triggered_by,
            model_response_text=model_response_text,
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_action(
        self,
        action_type: str,
        target: str,
        parameters: dict,
        duration_ms: float,
        success: bool = True,
        result: Optional[str] = None,
        result_code: Optional[int] = None,
        error: Optional[str] = None,
        irreversible: bool = False,
        caused_by: Optional[UUID] = None,
        decision_chain: Optional[list[UUID]] = None,
        cause_by_list: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit ActionEvent.

        Args:
            action_type: Type of action
            target: Action target
            parameters: Action parameters
            duration_ms: Execution time in milliseconds
            success: Whether action succeeded (default: True)
            result: Result from action (optional)
            result_code: HTTP/exit code (optional)
            error: Error if failed (optional)
            irreversible: Whether action cannot be undone (default: False)
            caused_by: ToolCallEvent ID (optional)
            decision_chain: Full decision chain IDs (optional)
            cause_by_list: List of causal IDs (optional, overrides caused_by)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted ActionEvent
        """
        payload = ActionEvent(
            event_type=EventType.ACTION,
            action_type=action_type,
            target=target,
            parameters=parameters,
            duration_ms=duration_ms,
            success=success,
            result=result,
            result_code=result_code,
            error=error,
            irreversible=irreversible,
            caused_by=caused_by,
            decision_chain=decision_chain or [],
        )
        cause_by = cause_by_list
        if cause_by_list is None and caused_by is not None:
            cause_by = [caused_by]
        return await self.emit(payload, cause_by, influenced_by)

    async def emit_retrieval(
        self,
        query: str,
        retrieval_source: str,
        documents: list[dict],
        document_count: int,
        retrieval_duration_ms: Optional[float] = None,
        confidence_scores: Optional[list[float]] = None,
        embedding_model: Optional[str] = None,
        filters_applied: Optional[dict] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit RetrievalEvent.

        Args:
            query: Search query
            retrieval_source: Source system name
            documents: Retrieved documents
            document_count: Number of documents
            retrieval_duration_ms: Retrieval time (optional)
            confidence_scores: Relevance scores (optional)
            embedding_model: Embedding model (optional)
            filters_applied: Filters applied (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted RetrievalEvent
        """
        payload = RetrievalEvent(
            event_type=EventType.RETRIEVAL,
            query=query,
            retrieval_source=retrieval_source,
            documents=documents,
            document_count=document_count,
            retrieval_duration_ms=retrieval_duration_ms,
            confidence_scores=confidence_scores,
            embedding_model=embedding_model,
            filters_applied=filters_applied or {},
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_memory_read(
        self,
        memory_chunks: list[MemoryOperation],
        query: Optional[str] = None,
        query_type: str = "similarity_search",
        retrieval_method: str = "vector_search",
        access_duration_ms: Optional[float] = None,
        match_count: int = 0,
        filter_criteria: Optional[dict] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit MemoryReadEvent.

        Args:
            memory_chunks: Memory chunks read
            query: Query used (optional)
            query_type: Type of query (default: similarity_search)
            retrieval_method: Method used (default: vector_search)
            access_duration_ms: Access time (optional)
            match_count: Number of matches (default: 0)
            filter_criteria: Filters applied (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted MemoryReadEvent
        """
        payload = MemoryReadEvent(
            event_type=EventType.MEMORY_READ,
            memory_chunks=memory_chunks,
            query=query,
            query_type=query_type,
            retrieval_method=retrieval_method,
            access_duration_ms=access_duration_ms,
            match_count=match_count,
            filter_criteria=filter_criteria or {},
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_memory_write(
        self,
        memory_chunks: list[MemoryOperation],
        write_type: str,
        total_chunks: int,
        memory_size_bytes: Optional[int] = None,
        write_duration_ms: Optional[float] = None,
        affected_retrievals: Optional[int] = None,
        source_event_id: Optional[UUID] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit MemoryWriteEvent.

        Args:
            memory_chunks: Chunks being written
            write_type: Type of write (new_chunk, update, delete, etc.)
            total_chunks: Total chunks after write
            memory_size_bytes: Memory size (optional)
            write_duration_ms: Write time (optional)
            affected_retrievals: Number of affected retrievals (optional)
            source_event_id: Triggering event (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted MemoryWriteEvent
        """
        payload = MemoryWriteEvent(
            event_type=EventType.MEMORY_WRITE,
            memory_chunks=memory_chunks,
            write_type=write_type,
            total_chunks=total_chunks,
            memory_size_bytes=memory_size_bytes,
            write_duration_ms=write_duration_ms,
            affected_retrievals=affected_retrievals,
            source_event_id=source_event_id,
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_checkpoint(
        self,
        state: CheckpointState,
        reason: str = "periodic",
        state_size_uncompressed: Optional[int] = None,
        state_size_compressed: Optional[int] = None,
        s3_key: Optional[str] = None,
        interval_sequence: Optional[int] = None,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit ReplayCheckpointEvent.

        Args:
            state: CheckpointState to capture
            reason: Why checkpoint created (default: periodic)
            state_size_uncompressed: Uncompressed size (optional)
            state_size_compressed: Compressed size (optional)
            s3_key: S3 path (optional)
            interval_sequence: Periodic sequence number (optional)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted ReplayCheckpointEvent
        """
        payload = ReplayCheckpointEvent(
            event_type=EventType.REPLAY_CHECKPOINT,
            checkpoint_id=uuid4(),
            state=state,
            state_size_uncompressed=state_size_uncompressed or 0,
            state_size_compressed=state_size_compressed,
            s3_key=s3_key,
            reason=reason,
            interval_sequence=interval_sequence,
        )
        return await self.emit(payload, caused_by, influenced_by)

    async def emit_policy_decision(
        self,
        policy_name: str,
        decision: str,
        reasoning: str,
        confidence: Optional[float] = None,
        policy_version: Optional[str] = None,
        attributes_evaluated: Optional[dict] = None,
        evaluated_action: Optional[str] = None,
        blocking: bool = False,
        caused_by: Optional[list[UUID]] = None,
        influenced_by: Optional[list[UUID]] = None,
    ) -> UUID:
        """Emit PolicyDecisionEvent.

        Args:
            policy_name: Policy name
            decision: Decision made (allow, deny, escalate, etc.)
            reasoning: Decision reasoning
            confidence: Decision confidence (optional)
            policy_version: Policy version (optional)
            attributes_evaluated: Attributes evaluated (optional)
            evaluated_action: Action evaluated (optional)
            blocking: Whether decision blocks execution (default: False)
            caused_by: Causal event IDs (optional)
            influenced_by: Influencing event IDs (optional)

        Returns:
            UUID of emitted PolicyDecisionEvent
        """
        payload = PolicyDecisionEvent(
            event_type=EventType.POLICY_DECISION,
            policy_name=policy_name,
            decision=decision,
            reasoning=reasoning,
            confidence=confidence,
            policy_version=policy_version,
            attributes_evaluated=attributes_evaluated or {},
            evaluated_action=evaluated_action,
            blocking=blocking,
        )
        return await self.emit(payload, caused_by, influenced_by)

    @property
    def pending_count(self) -> int:
        """Number of pending events."""
        return self._buffer.pending_count

    @property
    def total_emitted(self) -> int:
        """Total events emitted."""
        return self._buffer.total_emitted

    @property
    def total_flushed(self) -> int:
        """Total events successfully flushed."""
        return self._buffer.total_flushed

    @property
    def total_failed(self) -> int:
        """Total events failed to send."""
        return self._buffer.total_failed


# Global singleton
_global_tracer: Optional[Tracer] = None


def configure(config: TracerConfig) -> Tracer:
    """Configure and return global tracer instance.

    Args:
        config: Tracer configuration

    Returns:
        Configured Tracer instance
    """
    global _global_tracer
    _global_tracer = Tracer(config)
    return _global_tracer


def get_tracer() -> Tracer:
    """Get global tracer instance.

    Returns:
        Global Tracer

    Raises:
        RuntimeError: If tracer not configured
    """
    if _global_tracer is None:
        raise RuntimeError("Tracer not configured. Call configure() first.")
    return _global_tracer
