"""ReplayOS Causality SDK for AI agent runtime tracing.

Zero-change instrumentation for LangChain, CrewAI, OpenAI, and custom agents.
Captures complete causality graphs for replaying and debugging AI decisions.
"""

from causality_sdk.agent import TracedAgent
from causality_sdk.core.context import (
    TraceContext,
    async_new_span,
    async_new_trace,
    context_from_headers,
    context_to_headers,
    current_context,
    get_or_raise,
    new_span,
    new_trace,
)
from causality_sdk.core.tracer import Tracer, TracerConfig, configure, get_tracer
from causality_sdk.decorators import (
    trace_agent_action,
    trace_llm_call,
    trace_tool,
)
from causality_sdk.schemas.events import (
    ActionEvent,
    CheckpointState,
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

__version__ = "0.1.0"

__all__ = [
    "Tracer",
    "TracerConfig",
    "configure",
    "get_tracer",
    "TracedAgent",
    "TraceContext",
    "new_trace",
    "async_new_trace",
    "new_span",
    "async_new_span",
    "current_context",
    "get_or_raise",
    "context_to_headers",
    "context_from_headers",
    "trace_tool",
    "trace_agent_action",
    "trace_llm_call",
    "EventType",
    "EventEnvelope",
    "EventBatch",
    "PromptEvent",
    "ModelResponseEvent",
    "RetrievalEvent",
    "ToolCallEvent",
    "MemoryReadEvent",
    "MemoryWriteEvent",
    "ActionEvent",
    "PolicyDecisionEvent",
    "ReplayCheckpointEvent",
    "CheckpointState",
    "MemoryOperation",
]
