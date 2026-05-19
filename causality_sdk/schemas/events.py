"""
ReplayOS Event Schema — Pydantic v2 Models

Complete event schema for AI agent runtime causality tracking.
All events are immutable, append-only, and causally linked.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


class EventType(str, Enum):
    """Enumeration of all event types captured by ReplayOS SDK."""

    PROMPT = "prompt_event"
    RETRIEVAL = "retrieval_event"
    TOOL_CALL = "tool_call_event"
    MEMORY_READ = "memory_read_event"
    MEMORY_WRITE = "memory_write_event"
    ACTION = "action_event"
    MODEL_RESPONSE = "model_response_event"
    POLICY_DECISION = "policy_decision_event"
    REPLAY_CHECKPOINT = "replay_checkpoint_event"


class ToolInfo(BaseModel):
    """Metadata about a tool that was called."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Tool/function name")
    description: Optional[str] = Field(None, description="Tool description")
    input_schema: Optional[dict[str, Any]] = Field(None, description="JSON schema of tool inputs")


class DocumentMetadata(BaseModel):
    """Metadata about a retrieved document."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(description="Document source (file, url, db, etc.)")
    document_id: Optional[str] = Field(None, description="Unique identifier in source system")
    relevance_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Relevance score [0,1]"
    )
    chunk_index: Optional[int] = Field(None, description="Position if document was chunked")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Arbitrary document metadata"
    )


class MemoryOperation(BaseModel):
    """A single memory read or write operation."""

    model_config = ConfigDict(frozen=True)

    memory_chunk_id: str = Field(description="Unique identifier for the memory chunk")
    content_hash: Optional[str] = Field(None, description="SHA256 hash of memory content")
    content_preview: Optional[str] = Field(
        None, description="First 500 chars of content for debugging"
    )
    source: str = Field(description="Where memory came from (user_input, system, retrieval, etc.)")
    embedding_model: Optional[str] = Field(None, description="If embedded, which model was used")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata")


# =============================================================================
# BASE EVENT ENVELOPE
# =============================================================================


class BaseEvent(BaseModel):
    """
    Base envelope that wraps all events.

    Every event has these fields. The payload field contains type-specific data.
    """

    model_config = ConfigDict(frozen=True)

    # --- Identifiers ---
    event_id: UUID = Field(description="Globally unique event identifier")
    event_type: EventType = Field(description="Type of this event")
    trace_id: UUID = Field(
        description="Trace ID — ties all events in a single agent execution together"
    )
    span_id: UUID = Field(
        description="Span ID — local ordering within parent span (usually same as agent execution)"
    )
    parent_event_id: Optional[UUID] = Field(None, description="Parent event if nested")

    # --- Context ---
    agent_id: str = Field(description="Unique identifier of the agent producing this event")
    session_id: UUID = Field(description="Session ID — logical grouping of related traces")
    tenant_id: str = Field(description="Tenant/organization ID for multi-tenancy isolation")

    # --- Temporal ---
    timestamp: datetime = Field(description="When this event occurred (UTC, ISO 8601)")
    sequence_number: int = Field(ge=0, description="Sequence number within trace (0-indexed)")

    # --- Schema ---
    schema_version: str = Field(default="1.0", description="Event schema version")

    # --- Causality ---
    caused_by: list[UUID] = Field(
        default_factory=list,
        description="Event IDs that directly caused this event (parent-child in causality DAG)",
    )
    influenced_by: list[UUID] = Field(
        default_factory=list,
        description="Event IDs that influenced this event (used to build 'influenced_by' edges in causality graph)",
    )

    # --- Metadata ---
    source_framework: Optional[str] = Field(
        None, description="Framework that generated this event (langchain, openai, crewai, etc.)"
    )
    sdk_version: Optional[str] = Field(None, description="SDK version that created this event")
    custom_attributes: dict[str, Any] = Field(
        default_factory=dict, description="Custom key-value attributes for extensibility"
    )


# =============================================================================
# EVENT TYPES
# =============================================================================


class PromptEvent(BaseModel):
    """
    Event emitted when a prompt (system + user message) is sent to an LLM.

    **Causality**: Influences ModelResponseEvent.
    **Mutates**: Into next PromptEvent in same trace if prompt is modified.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.PROMPT] = EventType.PROMPT

    system_prompt: Optional[str] = Field(None, description="System prompt content")
    user_message: str = Field(description="User message sent to LLM")
    message_history: Optional[list[dict[str, str]]] = Field(
        None, description="Previous messages in conversation [{role, content}, ...]"
    )
    model_name: Optional[str] = Field(None, description="LLM model being called")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="Temperature parameter")
    max_tokens: Optional[int] = Field(None, ge=1, description="Max tokens parameter")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Other LLM parameters (top_p, frequency_penalty, etc.)"
    )
    prompt_hash: Optional[str] = Field(None, description="SHA256 hash of the full prompt")
    token_count_estimate: Optional[int] = Field(None, ge=0, description="Estimated token count")

    # --- Causality fields ---
    memory_chunks_used: list[str] = Field(
        default_factory=list,
        description="IDs of memory chunks that were in context (used to build influenced_by edges)",
    )
    retrievals_used: list[UUID] = Field(
        default_factory=list, description="RetrievalEvent IDs that provided context"
    )


class RetrievalEvent(BaseModel):
    """
    Event emitted when the agent retrieves documents from external sources (RAG, vector DB, etc.).

    **Causality**: Influences PromptEvent and ModelResponseEvent.
    **Usage**: Provides context to LLM decisions.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.RETRIEVAL] = EventType.RETRIEVAL

    query: str = Field(description="Retrieval query/search text")
    query_hash: Optional[str] = Field(None, description="SHA256 hash of query")
    retrieval_source: str = Field(
        description="Source system (vector_db, knowledge_base, web_search, file_system, etc.)"
    )
    documents: list[dict[str, Any]] = Field(
        description="Retrieved documents [{content, metadata}, ...]"
    )
    document_count: int = Field(ge=0, description="Number of documents retrieved")
    document_metadata: list[DocumentMetadata] = Field(
        default_factory=list, description="Metadata about each document"
    )
    retrieval_duration_ms: Optional[float] = Field(None, ge=0, description="Time to retrieve (ms)")
    confidence_scores: Optional[list[float]] = Field(
        None, description="Relevance/confidence scores for each document"
    )
    embedding_model: Optional[str] = Field(
        None, description="If vector search, embedding model used"
    )
    filters_applied: dict[str, Any] = Field(
        default_factory=dict,
        description="Any filters applied to retrieval (date_range, tags, etc.)",
    )


class ToolCallEvent(BaseModel):
    """
    Event emitted when the agent calls a tool or function.

    **Causality**: Triggered by ModelResponseEvent, causes ActionEvent.
    **Usage**: Tracks what tools were called, with what inputs, and what they returned.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.TOOL_CALL] = EventType.TOOL_CALL

    tool_name: str = Field(description="Name of the tool/function called")
    tool_description: Optional[str] = Field(None, description="Tool description")
    input_args: dict[str, Any] = Field(description="Arguments passed to tool")
    input_hash: Optional[str] = Field(None, description="SHA256 hash of input_args")
    output: Any = Field(description="Return value/output from tool")
    output_hash: Optional[str] = Field(None, description="SHA256 hash of output")
    error: Optional[str] = Field(None, description="Error message if tool call failed")
    error_type: Optional[str] = Field(None, description="Exception type if failed")
    duration_ms: float = Field(ge=0, description="How long the tool call took (ms)")
    success: bool = Field(description="Whether the tool call succeeded")

    # --- Causality fields ---
    triggered_by: Optional[UUID] = Field(
        None, description="ModelResponseEvent ID that triggered this"
    )
    model_response_text: Optional[str] = Field(
        None, description="The model response that led to this tool call"
    )


class MemoryReadEvent(BaseModel):
    """
    Event emitted when the agent reads from its memory/knowledge base.

    **Causality**: Influences PromptEvent and ModelResponseEvent.
    **Usage**: Tracks what memories were accessed and how they influenced decisions.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.MEMORY_READ] = EventType.MEMORY_READ

    memory_chunks: list[MemoryOperation] = Field(description="Memory chunks that were read")
    query: Optional[str] = Field(None, description="Query used to retrieve memories")
    query_type: str = Field(
        default="similarity_search",
        description="Type of query (similarity_search, exact_match, keyword_search, etc.)",
    )
    retrieval_method: str = Field(
        default="vector_search",
        description="How memories were retrieved (vector_search, keyword_search, graph_traversal, etc.)",
    )
    access_duration_ms: Optional[float] = Field(None, ge=0, description="Time to read memory (ms)")
    match_count: int = Field(ge=0, description="Number of matches returned")
    filter_criteria: dict[str, Any] = Field(
        default_factory=dict, description="Any filters applied (tags, time_range, etc.)"
    )


class MemoryWriteEvent(BaseModel):
    """
    Event emitted when the agent writes to its memory/knowledge base.

    **Causality**: Writes to memory affect future reads and decisions.
    **Usage**: Tracks knowledge accumulation and potential memory poisoning.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.MEMORY_WRITE] = EventType.MEMORY_WRITE

    memory_chunks: list[MemoryOperation] = Field(description="Chunks being written")
    write_type: str = Field(description="Type of write (new_chunk, update, delete, append, etc.)")
    total_chunks: int = Field(ge=0, description="Total chunks in memory after write")
    memory_size_bytes: Optional[int] = Field(None, ge=0, description="Approximate memory size")
    write_duration_ms: Optional[float] = Field(None, ge=0, description="Time to write (ms)")
    affected_retrievals: Optional[int] = Field(
        None, description="Estimated number of future retrievals affected by this write"
    )

    # --- Causality fields ---
    source_event_id: Optional[UUID] = Field(
        None,
        description="Event ID that triggered this write (e.g., ActionEvent, ToolCallEvent)",
    )


class ActionEvent(BaseModel):
    """
    Event emitted when the agent takes an action in the external world.

    **Causality**: Caused by ToolCallEvent, follows from decision chain.
    **Usage**: Tracks what the agent actually did (sent email, deployed code, modified DB, etc.).
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.ACTION] = EventType.ACTION

    action_type: str = Field(description="Type of action (send_email, deploy, modify_db, etc.)")
    target: str = Field(description="Target of the action (email address, service name, etc.)")
    parameters: dict[str, Any] = Field(description="Action parameters")
    parameters_hash: Optional[str] = Field(None, description="SHA256 hash of parameters")
    result: Optional[str] = Field(None, description="Result/response from the action")
    result_code: Optional[int] = Field(None, description="HTTP/exit code if applicable")
    error: Optional[str] = Field(None, description="Error if action failed")
    duration_ms: float = Field(ge=0, description="How long the action took (ms)")
    success: bool = Field(description="Whether action succeeded")
    irreversible: bool = Field(
        default=False, description="True if this action cannot be undone (destructive)"
    )

    # --- Causality fields ---
    caused_by: Optional[UUID] = Field(None, description="ToolCallEvent that caused this")
    decision_chain: list[UUID] = Field(
        default_factory=list,
        description="Full chain of decision event IDs that led to this action (for ancestry queries)",
    )


class ModelResponseEvent(BaseModel):
    """
    Event emitted when an LLM returns a response to the agent.

    **Causality**: Triggered by PromptEvent, influences ToolCallEvent and ModelResponseEvent.
    **Usage**: Tracks what the model said and what influenced it (memories, retrievals, etc.).
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.MODEL_RESPONSE] = EventType.MODEL_RESPONSE

    model_name: str = Field(description="LLM model name")
    response_text: str = Field(description="Model's text response")
    response_hash: Optional[str] = Field(None, description="SHA256 hash of response")
    finish_reason: Optional[str] = Field(
        None, description="Why the model stopped (stop, length, tool_use, etc.)"
    )
    tokens_used: Optional[dict[str, int]] = Field(
        None, description="Token usage {prompt_tokens, completion_tokens, total_tokens}"
    )
    confidence_score: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Model confidence in this response"
    )
    latency_ms: float = Field(ge=0, description="Time for model to respond (ms)")

    # --- Causality fields ---
    influenced_by_memories: list[str] = Field(
        default_factory=list, description="Memory chunk IDs that influenced this response"
    )
    influenced_by_retrievals: list[UUID] = Field(
        default_factory=list, description="RetrievalEvent IDs in context"
    )
    triggered_by: Optional[UUID] = Field(None, description="PromptEvent that triggered this")


class PolicyDecisionEvent(BaseModel):
    """
    Event emitted when a policy engine or governance layer makes a decision.

    **Causality**: Policy decisions constrain downstream actions.
    **Usage**: Tracks governance, compliance, safety checks.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.POLICY_DECISION] = EventType.POLICY_DECISION

    policy_name: str = Field(description="Name of the policy that was evaluated")
    policy_version: Optional[str] = Field(None, description="Version of the policy")
    decision: str = Field(description="Decision made (allow, deny, escalate, etc.)")
    reasoning: str = Field(description="Explanation of the decision")
    reasoning_hash: Optional[str] = Field(None, description="SHA256 hash of reasoning")
    confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Confidence in this decision"
    )
    attributes_evaluated: dict[str, Any] = Field(
        default_factory=dict, description="Attributes checked by the policy"
    )

    # --- Causality fields ---
    evaluated_action: Optional[str] = Field(None, description="Action that was evaluated")
    blocking: bool = Field(
        default=False, description="Whether this policy decision blocks downstream execution"
    )


class CheckpointState(BaseModel):
    """State snapshot captured at a checkpoint."""

    model_config = ConfigDict(frozen=True)

    memory_state: Optional[dict[str, Any]] = Field(
        None, description="Agent's memory/knowledge base state"
    )
    environment_state: Optional[dict[str, Any]] = Field(
        None, description="External environment state relevant to agent"
    )
    agent_context: Optional[dict[str, Any]] = Field(
        None,
        description="Agent's internal state (variables, configuration, mode, etc.)",
    )
    conversation_history: Optional[list[dict[str, Any]]] = Field(
        None, description="Full conversation history up to this point"
    )


class ReplayCheckpointEvent(BaseModel):
    """
    Event emitted to capture a checkpoint snapshot for efficient partial replay.

    **Purpose**: Enables replaying from a checkpoint without reprocessing all prior events.
    **Compression**: Checkpoints are zstd-compressed and stored in S3.
    **Retention**: Default 30 days; configurable per tenant.
    """

    model_config = ConfigDict(frozen=True)

    event_type: Literal[EventType.REPLAY_CHECKPOINT] = EventType.REPLAY_CHECKPOINT

    checkpoint_id: UUID = Field(description="Unique checkpoint identifier")
    state: CheckpointState = Field(description="Captured state")
    state_size_uncompressed: int = Field(ge=0, description="Size before compression (bytes)")
    state_size_compressed: Optional[int] = Field(
        None, ge=0, description="Size after compression (bytes)"
    )
    compression_algorithm: str = Field(
        default="zstd", description="Compression algorithm used (zstd)"
    )
    s3_key: Optional[str] = Field(
        None,
        description="S3 path where checkpoint is stored: {tenant_id}/{trace_id}/{checkpoint_id}.cbor",
    )

    # --- Metadata ---
    reason: str = Field(
        description="Why checkpoint was created (periodic, tool_call, major_decision, user_requested, etc.)"
    )
    interval_sequence: Optional[int] = Field(
        None, description="If periodic, which interval number this is"
    )


# =============================================================================
# COMPOSITE EVENT TYPE
# =============================================================================


Event = Union[
    PromptEvent,
    RetrievalEvent,
    ToolCallEvent,
    MemoryReadEvent,
    MemoryWriteEvent,
    ActionEvent,
    ModelResponseEvent,
    PolicyDecisionEvent,
    ReplayCheckpointEvent,
]
"""Union type of all possible event types."""


# =============================================================================
# WRAPPER TYPES
# =============================================================================


class EventEnvelope(BaseModel):
    """
    Complete event with both base envelope and typed payload.

    Use this as the serialization/deserialization wrapper.
    """

    model_config = ConfigDict(frozen=True)

    # Base envelope fields
    event_id: UUID
    event_type: EventType
    trace_id: UUID
    span_id: UUID
    parent_event_id: Optional[UUID] = None
    agent_id: str
    session_id: UUID
    tenant_id: str
    timestamp: datetime
    sequence_number: int
    schema_version: str = "1.0"
    caused_by: list[UUID] = Field(default_factory=list)
    influenced_by: list[UUID] = Field(default_factory=list)
    source_framework: Optional[str] = None
    sdk_version: Optional[str] = None
    custom_attributes: dict[str, Any] = Field(default_factory=dict)

    # Payload (discriminated union by event_type)
    payload: Event = Field(discriminator="event_type")


class EventBatch(BaseModel):
    """Batch of events for efficient transmission to the ingest API."""

    model_config = ConfigDict(frozen=True)

    events: list[EventEnvelope] = Field(description="Events in this batch")
    batch_id: UUID = Field(description="Unique batch identifier")
    batch_timestamp: datetime = Field(description="When batch was created")
    event_count: int = Field(ge=1, description="Number of events in batch")
    total_size_bytes: int = Field(ge=1, description="Total serialized size of batch")
    compression_ratio: Optional[float] = Field(
        None, ge=0.0, description="Compression ratio if gzipped"
    )
    api_key_hash: Optional[str] = Field(None, description="Hash of API key (for audit)")


# =============================================================================
# SCHEMA METADATA
# =============================================================================


class CausalityEdgeDefinition(BaseModel):
    """Definition of a causality edge type that can exist between event types."""

    model_config = ConfigDict(frozen=True)

    source_event_type: EventType
    target_event_type: EventType
    edge_label: str = Field(description="Edge relationship type (e.g., 'INFLUENCED_BY')")
    description: str = Field(description="When/why this edge is created")
    fields_used: list[str] = Field(description="Event fields that determine this edge")


# Causality edge definitions (for documentation/validation)
CAUSALITY_EDGES = [
    CausalityEdgeDefinition(
        source_event_type=EventType.MEMORY_READ,
        target_event_type=EventType.MODEL_RESPONSE,
        edge_label="INFLUENCED_BY",
        description="Memory chunks read influence the model response",
        fields_used=["influenced_by_memories"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.RETRIEVAL,
        target_event_type=EventType.MODEL_RESPONSE,
        edge_label="INFLUENCED_BY",
        description="Retrieved documents influence the model response",
        fields_used=["influenced_by_retrievals"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.PROMPT,
        target_event_type=EventType.MODEL_RESPONSE,
        edge_label="TRIGGERED_BY",
        description="Prompt triggers the model response",
        fields_used=["triggered_by"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.MODEL_RESPONSE,
        target_event_type=EventType.TOOL_CALL,
        edge_label="TRIGGERED_BY",
        description="Model response triggers tool call",
        fields_used=["triggered_by"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.TOOL_CALL,
        target_event_type=EventType.ACTION,
        edge_label="CAUSED_BY",
        description="Tool call causes action",
        fields_used=["caused_by"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.PROMPT,
        target_event_type=EventType.PROMPT,
        edge_label="MUTATED_INTO",
        description="Prompt is modified into next version in same trace",
        fields_used=["caused_by"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.MEMORY_WRITE,
        target_event_type=EventType.MEMORY_READ,
        edge_label="AFFECTS",
        description="Memory write affects subsequent reads",
        fields_used=["affected_retrievals"],
    ),
    CausalityEdgeDefinition(
        source_event_type=EventType.POLICY_DECISION,
        target_event_type=EventType.ACTION,
        edge_label="CONSTRAINS",
        description="Policy decision constrains action execution",
        fields_used=["blocking"],
    ),
]
