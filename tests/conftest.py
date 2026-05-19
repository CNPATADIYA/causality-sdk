"""Shared pytest fixtures for the ReplayOS SDK test suite.

Design notes
------------
- No ``event_loop`` fixture: pytest-asyncio ≥ 0.21 manages it via
  ``asyncio_mode = "auto"`` in pyproject.toml.
- The ``tracer`` fixture uses ``monkeypatch`` so the real HTTPTransport
  (and its httpx.AsyncClient) is never constructed, avoiding ResourceWarning.
- ``interceptor_tracer`` leaves the buffer un-started so tests can inspect
  the ring buffer directly without racing against a background flush task.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from causality_sdk.core.buffer import BufferConfig, EventBuffer
from causality_sdk.core.tracer import Tracer, TracerConfig
from causality_sdk.schemas.events import EventEnvelope, EventType, PromptEvent
from causality_sdk.storage.local import LocalStorage

# ---------------------------------------------------------------------------
# Module-level helpers (importable by test files)
# ---------------------------------------------------------------------------


def make_envelope(
    *,
    event_type: EventType = EventType.PROMPT,
    user_message: str = "test",
    sequence_number: int = 0,
    agent_id: str = "test-agent",
    tenant_id: str = "test-tenant",
) -> EventEnvelope:
    """Factory for a minimal but fully-valid EventEnvelope."""
    return EventEnvelope(
        event_id=uuid4(),
        event_type=event_type,
        trace_id=uuid4(),
        span_id=uuid4(),
        agent_id=agent_id,
        session_id=uuid4(),
        tenant_id=tenant_id,
        timestamp=datetime.now(timezone.utc),
        sequence_number=sequence_number,
        payload=PromptEvent(
            event_type=EventType.PROMPT,
            user_message=user_message,
        ),
    )


def drain_ring(tracer: Tracer) -> list:
    """Drain all events currently in the tracer's ring buffer."""
    ring = tracer._buffer._ring
    return ring.drain(len(ring))


class RecordingTransport:
    """In-memory transport that records every batch it receives."""

    def __init__(self) -> None:
        self.batches: list = []

    async def send_batch(self, batch) -> None:
        self.batches.append(batch)

    @property
    def events(self) -> list:
        return [e for b in self.batches for e in b.events]

    @property
    def call_count(self) -> int:
        return len(self.batches)

    def reset(self) -> None:
        self.batches.clear()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_transport() -> AsyncMock:
    """AsyncMock transport — succeeds by default."""
    transport = AsyncMock()
    transport.send_batch = AsyncMock(return_value=None)
    transport.circuit_state = None
    return transport


@pytest.fixture
def recording_transport() -> RecordingTransport:
    return RecordingTransport()


@pytest.fixture
def mock_storage() -> MagicMock:
    """Fully-mocked LocalStorage."""
    storage = MagicMock(spec=LocalStorage)
    storage.initialize = AsyncMock(return_value=None)
    storage.store_events = AsyncMock(return_value=None)
    storage.mark_sent = AsyncMock(return_value=None)
    storage.load_pending = AsyncMock(return_value=[])
    storage.count_pending = AsyncMock(return_value=0)
    storage.prune_old = AsyncMock(return_value=0)
    storage.prune_unsent_old = AsyncMock(return_value=0)
    return storage


@pytest.fixture
async def tmp_storage(tmp_path) -> LocalStorage:
    """Real LocalStorage backed by a temp SQLite file."""
    storage = LocalStorage(
        db_path=str(tmp_path / "test.db"),
        retention_hours=1.0,
    )
    await storage.initialize()
    return storage


@pytest.fixture
def fast_buffer_config() -> BufferConfig:
    """BufferConfig with tiny intervals for fast test execution."""
    return BufferConfig(
        max_size=1_000,
        flush_interval_ms=30,
        batch_size=10,
        max_retries=2,
        base_retry_delay_s=0.001,
        drain_interval_s=30.0,
    )


@pytest.fixture
async def started_buffer(
    fast_buffer_config: BufferConfig,
    mock_transport: AsyncMock,
    mock_storage: MagicMock,
) -> EventBuffer:
    """Running EventBuffer with mocked I/O."""
    buf = EventBuffer(fast_buffer_config, mock_transport, mock_storage)
    await buf.start()
    yield buf
    if buf._running:
        await buf.stop()


@pytest.fixture
def tracer_config() -> TracerConfig:
    return TracerConfig(
        agent_id="test-agent",
        tenant_id="test-tenant",
        api_url="http://localhost:8000",
        api_key="test-key",
    )


@pytest.fixture
async def tracer(
    tracer_config: TracerConfig,
    mock_transport: AsyncMock,
    mock_storage: MagicMock,
    monkeypatch,
) -> Tracer:
    """Started Tracer using mocked transport and storage.

    monkeypatch prevents the real HTTPTransport / httpx.AsyncClient from
    being instantiated, avoiding ResourceWarning in tests.
    """
    monkeypatch.setattr(
        "causality_sdk.core.tracer.build_transport",
        lambda _cfg: mock_transport,
    )
    monkeypatch.setattr(
        "causality_sdk.core.tracer.LocalStorage",
        lambda *_a, **_kw: mock_storage,
    )
    t = Tracer(tracer_config)
    await t.start()
    yield t
    if t._running:
        await t.stop()


@pytest.fixture
async def tracer_with_mocks(tracer: Tracer) -> Tracer:
    """Backward-compat alias for ``tracer``."""
    return tracer


@pytest.fixture
def interceptor_tracer(
    tracer_config: TracerConfig,
    mock_transport: AsyncMock,
    mock_storage: MagicMock,
    monkeypatch,
) -> Tracer:
    """Un-started Tracer for interceptor tests.

    Buffer exists but is NOT running — no background flushing.
    Call ``drain_ring(t)`` to inspect what put_sync stored.
    """
    monkeypatch.setattr(
        "causality_sdk.core.tracer.build_transport",
        lambda _cfg: mock_transport,
    )
    monkeypatch.setattr(
        "causality_sdk.core.tracer.LocalStorage",
        lambda *_a, **_kw: mock_storage,
    )
    return Tracer(tracer_config)
