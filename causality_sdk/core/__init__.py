"""Core tracing engine and utilities."""

from causality_sdk.core.buffer import BufferConfig, EventBuffer
from causality_sdk.core.context import (
    TraceContext,
    current_context,
    get_or_raise,
    new_span,
    new_trace,
)
from causality_sdk.core.tracer import Tracer, TracerConfig, configure, get_tracer
from causality_sdk.core.transport import (
    CompositeTransport,
    HTTPTransport,
    KafkaTransport,
    Transport,
    TransportConfig,
    build_transport,
)

__all__ = [
    "TraceContext",
    "new_trace",
    "new_span",
    "current_context",
    "get_or_raise",
    "Tracer",
    "TracerConfig",
    "configure",
    "get_tracer",
    "EventBuffer",
    "BufferConfig",
    "Transport",
    "HTTPTransport",
    "KafkaTransport",
    "CompositeTransport",
    "TransportConfig",
    "build_transport",
]
