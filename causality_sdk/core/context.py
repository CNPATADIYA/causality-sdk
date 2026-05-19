"""Trace context management with contextvars and distributed tracing support.

Provides asyncio-safe context propagation across coroutines and tasks.
contextvars are automatically copied to child tasks spawned by asyncio,
so no manual propagation is needed within a single process.

Distributed propagation across HTTP boundaries uses:
- W3C Trace Context ``traceparent`` header (standard)
- ReplayOS custom headers for additional fields (agent_id, tenant_id, etc.)

Thread-local fallback: sync code that cannot use contextvars can read/write
``_thread_local_context`` directly, but async code always wins.
"""

import threading
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID, uuid4


@dataclass
class TraceContext:
    """Active execution trace context.

    Immutable except for the atomic sequence counter (thread-safe via Lock).
    ``baggage`` carries arbitrary key-value metadata that propagates with the
    context (e.g. request_id, user_id, deployment_env).
    """

    trace_id: UUID
    span_id: UUID
    parent_span_id: Optional[UUID]
    agent_id: str
    session_id: UUID
    tenant_id: str
    schema_version: str = "1.0"
    source_framework: Optional[str] = None
    sdk_version: str = "0.1.0"
    baggage: dict[str, str] = field(default_factory=dict)

    _sequence_counter: int = field(default=0, init=False, repr=False)
    _sequence_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def next_sequence(self) -> int:
        """Atomically increment and return the next sequence number."""
        with self._sequence_lock:
            n = self._sequence_counter
            self._sequence_counter += 1
            return n

    @property
    def w3c_traceparent(self) -> str:
        """W3C Trace Context traceparent header value.

        Format: ``00-<trace_id_hex>-<span_id_hex_8bytes>-01``
        The flags byte is always ``01`` (sampled).
        """
        trace_hex = self.trace_id.hex
        # W3C parent-id is 8 bytes (16 hex chars); use first 8 bytes of span_id
        span_hex = self.span_id.hex[:16]
        return f"00-{trace_hex}-{span_hex}-01"


# ---------------------------------------------------------------------------
# Context variables
# ---------------------------------------------------------------------------

# Automatically propagated to child asyncio Tasks
_current_context: ContextVar[Optional[TraceContext]] = ContextVar("_current_context", default=None)

# Thread-local fallback for synchronous code that cannot use contextvars
_thread_local = threading.local()


def current_context() -> Optional[TraceContext]:
    """Return the active trace context, or None if outside a trace."""
    ctx = _current_context.get()
    if ctx is not None:
        return ctx
    return getattr(_thread_local, "context", None)


def get_or_raise() -> TraceContext:
    """Return the active trace context, raising ValueError if none is active."""
    ctx = current_context()
    if ctx is None:
        raise ValueError("No active trace context. Use new_trace() or async_new_trace().")
    return ctx


# ---------------------------------------------------------------------------
# Sync context managers
# ---------------------------------------------------------------------------


@contextmanager
def new_trace(
    agent_id: str,
    tenant_id: str,
    session_id: Optional[UUID] = None,
    source_framework: Optional[str] = None,
    sdk_version: str = "0.1.0",
    baggage: Optional[dict[str, str]] = None,
):
    """Create a new root trace context (sync).

    Generates fresh ``trace_id`` and ``span_id``, resets sequence to 0.
    Use for new agent executions or user sessions.

    Usage::

        with new_trace(agent_id="bot-v1", tenant_id="acme") as ctx:
            tracer.emit_prompt(...)
    """
    ctx = TraceContext(
        trace_id=uuid4(),
        span_id=uuid4(),
        parent_span_id=None,
        agent_id=agent_id,
        session_id=session_id or uuid4(),
        tenant_id=tenant_id,
        source_framework=source_framework,
        sdk_version=sdk_version,
        baggage=dict(baggage) if baggage else {},
    )
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)


@contextmanager
def new_span(parent_context: Optional[TraceContext] = None):
    """Create a nested span within the current trace (sync).

    Inherits ``trace_id`` and ``session_id`` from the parent; generates a new
    ``span_id``. Use for nested tool calls or sub-agent invocations.

    Usage::

        with new_span():
            tracer.emit_tool_call(...)
    """
    if parent_context is None:
        parent_context = get_or_raise()

    ctx = TraceContext(
        trace_id=parent_context.trace_id,
        span_id=uuid4(),
        parent_span_id=parent_context.span_id,
        agent_id=parent_context.agent_id,
        session_id=parent_context.session_id,
        tenant_id=parent_context.tenant_id,
        source_framework=parent_context.source_framework,
        sdk_version=parent_context.sdk_version,
        baggage=dict(parent_context.baggage),
    )
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)


# ---------------------------------------------------------------------------
# Async context managers
# ---------------------------------------------------------------------------


@asynccontextmanager
async def async_new_trace(
    agent_id: str,
    tenant_id: str,
    session_id: Optional[UUID] = None,
    source_framework: Optional[str] = None,
    sdk_version: str = "0.1.0",
    baggage: Optional[dict[str, str]] = None,
):
    """Async variant of ``new_trace``.

    Usage::

        async with async_new_trace(agent_id="bot-v1", tenant_id="acme") as ctx:
            await tracer.emit_prompt(...)
    """
    ctx = TraceContext(
        trace_id=uuid4(),
        span_id=uuid4(),
        parent_span_id=None,
        agent_id=agent_id,
        session_id=session_id or uuid4(),
        tenant_id=tenant_id,
        source_framework=source_framework,
        sdk_version=sdk_version,
        baggage=dict(baggage) if baggage else {},
    )
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)


@asynccontextmanager
async def async_new_span(parent_context: Optional[TraceContext] = None):
    """Async variant of ``new_span``.

    Usage::

        async with async_new_span():
            await tracer.emit_tool_call(...)
    """
    if parent_context is None:
        parent_context = get_or_raise()

    ctx = TraceContext(
        trace_id=parent_context.trace_id,
        span_id=uuid4(),
        parent_span_id=parent_context.span_id,
        agent_id=parent_context.agent_id,
        session_id=parent_context.session_id,
        tenant_id=parent_context.tenant_id,
        source_framework=parent_context.source_framework,
        sdk_version=parent_context.sdk_version,
        baggage=dict(parent_context.baggage),
    )
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)


# ---------------------------------------------------------------------------
# Distributed tracing: header serialisation / deserialisation
# ---------------------------------------------------------------------------

_HEADER_TRACE_ID = "X-Trace-Id"
_HEADER_SPAN_ID = "X-Span-Id"
_HEADER_TENANT_ID = "X-Tenant-Id"
_HEADER_AGENT_ID = "X-Agent-Id"
_HEADER_SESSION_ID = "X-Session-Id"
_HEADER_TRACEPARENT = "traceparent"  # W3C standard


def context_to_headers(ctx: Optional[TraceContext] = None) -> dict[str, str]:
    """Serialize context to HTTP headers.

    Returns both the W3C ``traceparent`` header and ReplayOS custom headers
    so downstream services can use whichever format they understand.
    """
    if ctx is None:
        ctx = current_context()
    if ctx is None:
        return {}

    headers = {
        _HEADER_TRACEPARENT: ctx.w3c_traceparent,
        _HEADER_TRACE_ID: str(ctx.trace_id),
        _HEADER_SPAN_ID: str(ctx.span_id),
        _HEADER_TENANT_ID: ctx.tenant_id,
        _HEADER_AGENT_ID: ctx.agent_id,
        _HEADER_SESSION_ID: str(ctx.session_id),
    }

    # Propagate baggage as individual headers: baggage-<key>: <value>
    for k, v in ctx.baggage.items():
        headers[f"baggage-{k}"] = v

    return headers


def context_from_headers(headers: dict[str, str]) -> Optional[TraceContext]:
    """Deserialize context from HTTP headers.

    Accepts both W3C ``traceparent`` and ReplayOS custom headers.
    Returns None if required fields are missing or malformed.
    """
    norm = {k.lower(): v for k, v in headers.items()}

    try:
        # Prefer explicit ReplayOS headers; fall back to traceparent
        trace_id_str = norm.get(_HEADER_TRACE_ID.lower())
        span_id_str = norm.get(_HEADER_SPAN_ID.lower())

        if not trace_id_str and "traceparent" in norm:
            parts = norm["traceparent"].split("-")
            if len(parts) == 4:
                trace_id_str = parts[1]
                # W3C parent-id is 8 bytes; pad to 16 bytes for a valid UUID
                span_id_str = parts[2].ljust(32, "0")

        if not trace_id_str or not span_id_str:
            return None

        trace_id = UUID(trace_id_str)
        span_id = UUID(span_id_str)
        tenant_id = norm.get(_HEADER_TENANT_ID.lower(), "")
        agent_id = norm.get(_HEADER_AGENT_ID.lower(), "")
        session_id_str = norm.get(_HEADER_SESSION_ID.lower())
        session_id = UUID(session_id_str) if session_id_str else uuid4()

        baggage = {k[len("baggage-") :]: v for k, v in norm.items() if k.startswith("baggage-")}

        return TraceContext(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=None,
            agent_id=agent_id,
            session_id=session_id,
            tenant_id=tenant_id,
            baggage=baggage,
        )
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Thread-local helpers (for sync code that cannot use contextvars)
# ---------------------------------------------------------------------------


def set_thread_context(ctx: TraceContext) -> None:
    """Bind ``ctx`` to the current thread (sync fallback for non-asyncio code).

    Async code always takes precedence; this only affects threads where no
    asyncio event loop is running.
    """
    _thread_local.context = ctx


def clear_thread_context() -> None:
    """Remove the thread-local context binding."""
    _thread_local.context = None
