"""Tests for transport layer (transport.py).

Covers:
- CircuitBreaker: CLOSED → OPEN → HALF_OPEN → CLOSED state machine
- CircuitBreaker: fast-fail when OPEN, one probe in HALF_OPEN
- HTTPTransport: successful POST, Authorization header, gzip encoding
- HTTPTransport: circuit breaker integration on HTTP errors
- HTTPTransport: 4xx / 5xx raises TransportError
- HTTPTransport: network error raises TransportError
- KafkaTransport: import guard when confluent-kafka absent
- CompositeTransport: primary success, primary fail → fallback, both fail
- build_transport: factory function
- _SyncStreamWrapper / _AsyncStreamWrapper: chunk accumulation
"""

import asyncio
import gzip
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
import respx

from causality_sdk.core.transport import (
    CircuitBreaker,
    CircuitState,
    CompositeTransport,
    HTTPTransport,
    TransportConfig,
    TransportError,
    build_transport,
)
from causality_sdk.interceptors.openai import _AsyncStreamWrapper, _SyncStreamWrapper
from causality_sdk.schemas.events import (
    EventBatch,
)
from tests.conftest import make_envelope

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_batch(n: int = 2) -> EventBatch:
    events = [make_envelope() for _ in range(n)]
    return EventBatch(
        events=events,
        batch_id=uuid4(),
        batch_timestamp=datetime.now(timezone.utc),
        event_count=n,
        total_size_bytes=sum(len(e.model_dump_json().encode()) for e in events),
    )


BASE_URL = "http://testserver"


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------


class TestCircuitBreaker:
    async def test_initial_state_is_closed(self):
        cb = CircuitBreaker()
        assert cb.state is CircuitState.CLOSED

    async def test_closed_allows_requests(self):
        cb = CircuitBreaker(fail_threshold=5)
        assert await cb.allow_request() is True

    async def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(fail_threshold=3, recovery_timeout_s=60)
        for _ in range(3):
            await cb.record_failure()
        assert cb.state is CircuitState.OPEN

    async def test_open_blocks_requests(self):
        cb = CircuitBreaker(fail_threshold=1, recovery_timeout_s=60)
        await cb.record_failure()
        assert await cb.allow_request() is False

    async def test_open_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker(fail_threshold=1, recovery_timeout_s=0.04)
        await cb.record_failure()
        assert cb.state is CircuitState.OPEN

        await asyncio.sleep(0.06)
        allowed = await cb.allow_request()
        assert allowed is True
        assert cb.state is CircuitState.HALF_OPEN

    async def test_half_open_success_closes_circuit(self):
        cb = CircuitBreaker(fail_threshold=1, success_threshold=1, recovery_timeout_s=0.01)
        await cb.record_failure()
        await asyncio.sleep(0.02)
        await cb.allow_request()  # transitions to HALF_OPEN
        await cb.record_success()
        assert cb.state is CircuitState.CLOSED

    async def test_half_open_failure_reopens_circuit(self):
        cb = CircuitBreaker(fail_threshold=1, success_threshold=1, recovery_timeout_s=0.01)
        await cb.record_failure()
        await asyncio.sleep(0.02)
        await cb.allow_request()  # HALF_OPEN
        await cb.record_failure()
        assert cb.state is CircuitState.OPEN

    async def test_success_resets_failure_count(self):
        cb = CircuitBreaker(fail_threshold=3)
        await cb.record_failure()
        await cb.record_failure()
        await cb.record_success()
        await cb.record_failure()  # only 1 failure after reset
        assert cb.state is CircuitState.CLOSED

    async def test_multiple_successes_needed_to_close(self):
        cb = CircuitBreaker(fail_threshold=1, success_threshold=2, recovery_timeout_s=0.01)
        await cb.record_failure()
        await asyncio.sleep(0.02)
        await cb.allow_request()  # HALF_OPEN
        await cb.record_success()
        assert cb.state is CircuitState.HALF_OPEN
        await cb.record_success()
        assert cb.state is CircuitState.CLOSED


# ---------------------------------------------------------------------------
# HTTPTransport
# ---------------------------------------------------------------------------


class TestHTTPTransport:
    def _config(self, **kw) -> TransportConfig:
        defaults = dict(
            base_url=BASE_URL,
            api_key="secret",
            timeout_s=5.0,
            verify_ssl=False,
            circuit_fail_threshold=10,  # high so circuit doesn't open during tests
            gzip_min_bytes=1024,
        )
        defaults.update(kw)
        return TransportConfig(**defaults)

    async def test_successful_post(self):
        config = self._config()
        transport = HTTPTransport(config)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/ingest/batch").mock(
                return_value=httpx.Response(200, json={"status": "ok"})
            )
            await transport.send_batch(make_batch())

        await transport.close()

    async def test_authorization_header_sent(self):
        config = self._config(api_key="my-api-key")
        transport = HTTPTransport(config)

        with respx.mock:
            route = respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(200))
            await transport.send_batch(make_batch())
            request = route.calls[0].request
            assert request.headers["authorization"] == "Bearer my-api-key"

        await transport.close()

    async def test_small_payload_not_gzipped(self):
        # gzip_min_bytes=10000 means our small batch won't be compressed
        config = self._config(gzip_min_bytes=10_000)
        transport = HTTPTransport(config)

        with respx.mock:
            route = respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(200))
            await transport.send_batch(make_batch(1))
            request = route.calls[0].request
            assert "content-encoding" not in request.headers

        await transport.close()

    async def test_large_payload_gzipped(self):
        # Use a very low gzip threshold so our batch IS compressed
        config = self._config(gzip_min_bytes=1)
        transport = HTTPTransport(config)

        with respx.mock:
            route = respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(200))
            await transport.send_batch(make_batch(5))
            request = route.calls[0].request
            assert request.headers.get("content-encoding") == "gzip"
            # Verify body is valid gzip
            gzip.decompress(request.content)

        await transport.close()

    async def test_4xx_raises_transport_error(self):
        config = self._config()
        transport = HTTPTransport(config)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/ingest/batch").mock(
                return_value=httpx.Response(401, json={"detail": "Unauthorized"})
            )
            with pytest.raises(TransportError, match="401"):
                await transport.send_batch(make_batch())

        await transport.close()

    async def test_5xx_raises_transport_error(self):
        config = self._config()
        transport = HTTPTransport(config)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(503))
            with pytest.raises(TransportError):
                await transport.send_batch(make_batch())

        await transport.close()

    async def test_network_error_raises_transport_error(self):
        config = self._config()
        transport = HTTPTransport(config)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/ingest/batch").mock(
                side_effect=httpx.ConnectError("connection refused")
            )
            with pytest.raises(TransportError, match="request error"):
                await transport.send_batch(make_batch())

        await transport.close()

    async def test_circuit_breaker_opens_on_repeated_failures(self):
        config = self._config(
            circuit_fail_threshold=2,
            circuit_recovery_timeout_s=60.0,
        )
        transport = HTTPTransport(config)

        with respx.mock:
            respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(503))
            for _ in range(2):
                try:
                    await transport.send_batch(make_batch())
                except TransportError:
                    pass

        assert transport.circuit_state is CircuitState.OPEN

        # Next request should fast-fail without hitting the network
        with pytest.raises(TransportError, match="Circuit breaker"):
            await transport.send_batch(make_batch())

        await transport.close()

    async def test_circuit_breaker_recovers(self):
        config = self._config(
            circuit_fail_threshold=1,
            circuit_success_threshold=1,
            circuit_recovery_timeout_s=0.03,
        )
        transport = HTTPTransport(config)

        with respx.mock:
            route = respx.post(f"{BASE_URL}/v1/ingest/batch")

            # Trip circuit
            route.mock(return_value=httpx.Response(503))
            try:
                await transport.send_batch(make_batch())
            except TransportError:
                pass

            assert transport.circuit_state is CircuitState.OPEN

            # Wait for recovery window
            await asyncio.sleep(0.05)

            # Probe succeeds → circuit closes
            route.mock(return_value=httpx.Response(200))
            await transport.send_batch(make_batch())
            assert transport.circuit_state is CircuitState.CLOSED

        await transport.close()

    async def test_no_api_key_no_auth_header(self):
        config = TransportConfig(base_url=BASE_URL, api_key=None, verify_ssl=False)
        transport = HTTPTransport(config)

        with respx.mock:
            route = respx.post(f"{BASE_URL}/v1/ingest/batch").mock(return_value=httpx.Response(200))
            await transport.send_batch(make_batch())
            request = route.calls[0].request
            assert "authorization" not in request.headers

        await transport.close()


# ---------------------------------------------------------------------------
# KafkaTransport
# ---------------------------------------------------------------------------


class TestKafkaTransport:
    def test_import_error_when_confluent_kafka_missing(self):
        from causality_sdk.core.transport import KafkaTransport

        with patch.dict("sys.modules", {"confluent_kafka": None}):
            with pytest.raises(ImportError, match="confluent-kafka"):
                KafkaTransport(TransportConfig(kafka_bootstrap="localhost:9092"))

    async def test_send_batch_calls_producer(self):
        mock_producer = MagicMock()
        mock_producer.produce = MagicMock()
        mock_producer.flush = MagicMock(return_value=0)

        mock_kafka = MagicMock()
        mock_kafka.Producer = MagicMock(return_value=mock_producer)
        mock_kafka.KafkaError = Exception

        from causality_sdk.core.transport import KafkaTransport

        with patch.dict("sys.modules", {"confluent_kafka": mock_kafka}):
            transport = KafkaTransport(TransportConfig(kafka_bootstrap="localhost:9092"))
            await transport.send_batch(make_batch(3))

        assert mock_producer.produce.call_count == 3
        mock_producer.flush.assert_called_once()


# ---------------------------------------------------------------------------
# CompositeTransport
# ---------------------------------------------------------------------------


class TestCompositeTransport:
    async def test_primary_success(self):
        primary = AsyncMock()
        primary.send_batch = AsyncMock(return_value=None)
        fallback = AsyncMock()

        transport = CompositeTransport(primary, fallback)
        await transport.send_batch(make_batch())

        primary.send_batch.assert_called_once()
        fallback.send_batch.assert_not_called()

    async def test_falls_back_on_primary_failure(self):
        primary = AsyncMock()
        primary.send_batch = AsyncMock(side_effect=TransportError("primary failed"))
        fallback = AsyncMock()
        fallback.send_batch = AsyncMock(return_value=None)

        transport = CompositeTransport(primary, fallback)
        await transport.send_batch(make_batch())

        fallback.send_batch.assert_called_once()

    async def test_raises_if_both_fail(self):
        primary = AsyncMock()
        primary.send_batch = AsyncMock(side_effect=TransportError("primary"))
        fallback = AsyncMock()
        fallback.send_batch = AsyncMock(side_effect=TransportError("fallback"))

        transport = CompositeTransport(primary, fallback)
        with pytest.raises(TransportError, match="Both transports failed"):
            await transport.send_batch(make_batch())

    async def test_no_fallback_reraises(self):
        primary = AsyncMock()
        primary.send_batch = AsyncMock(side_effect=TransportError("primary"))

        transport = CompositeTransport(primary, fallback=None)
        with pytest.raises(TransportError, match="primary"):
            await transport.send_batch(make_batch())

    async def test_circuit_state_delegates_to_primary(self):
        primary = AsyncMock()
        primary.circuit_state = CircuitState.OPEN
        transport = CompositeTransport(primary)
        assert transport.circuit_state is CircuitState.OPEN


# ---------------------------------------------------------------------------
# build_transport factory
# ---------------------------------------------------------------------------


class TestBuildTransport:
    def test_returns_http_transport_by_default(self):
        config = TransportConfig(base_url="http://api", kafka_bootstrap=None)
        transport = build_transport(config)
        assert isinstance(transport, HTTPTransport)

    def test_returns_composite_when_kafka_configured(self):
        mock_producer = MagicMock()
        mock_producer.flush = MagicMock(return_value=0)
        mock_kafka = MagicMock()
        mock_kafka.Producer = MagicMock(return_value=mock_producer)
        mock_kafka.KafkaError = Exception

        with patch.dict("sys.modules", {"confluent_kafka": mock_kafka}):
            config = TransportConfig(base_url="http://api", kafka_bootstrap="kafka:9092")
            transport = build_transport(config)
        assert isinstance(transport, CompositeTransport)

    def test_falls_back_to_http_when_kafka_unavailable(self):
        with patch.dict("sys.modules", {"confluent_kafka": None}):
            config = TransportConfig(base_url="http://api", kafka_bootstrap="kafka:9092")
            transport = build_transport(config)
        assert isinstance(transport, HTTPTransport)


# ---------------------------------------------------------------------------
# Streaming wrappers (from openai.py)
# ---------------------------------------------------------------------------


class TestSyncStreamWrapper:
    def test_accumulates_tokens(self):
        class FakeChunk:
            def __init__(self, content):
                self.choices = [type("c", (), {"delta": type("d", (), {"content": content})()})()]

        received_text = []

        def on_done(text, last):
            received_text.append(text)

        chunks = [FakeChunk(t) for t in ["Hello", " ", "world"]]
        wrapper = _SyncStreamWrapper(iter(chunks), on_done)

        list(wrapper)  # consume iterator

        assert received_text == ["Hello world"]

    def test_skips_empty_content(self):
        class FakeChunk:
            def __init__(self, content):
                self.choices = [type("c", (), {"delta": type("d", (), {"content": content})()})()]

        received = []
        wrapper = _SyncStreamWrapper(
            iter([FakeChunk("hi"), FakeChunk(None), FakeChunk("!")]),
            lambda t, _: received.append(t),
        )
        list(wrapper)
        assert received == ["hi!"]

    def test_chunk_still_yielded_to_caller(self):
        class FakeChunk:
            def __init__(self, t):
                self.choices = [type("c", (), {"delta": type("d", (), {"content": t})()})()]

        yielded = []
        wrapper = _SyncStreamWrapper(
            iter([FakeChunk("a"), FakeChunk("b")]),
            lambda *_: None,
        )
        for chunk in wrapper:
            yielded.append(chunk)
        assert len(yielded) == 2


class TestAsyncStreamWrapper:
    async def test_accumulates_tokens_async(self):
        class FakeChunk:
            def __init__(self, t):
                self.choices = [type("c", (), {"delta": type("d", (), {"content": t})()})()]

        received = []

        async def on_done(text, last):
            received.append(text)

        async def gen():
            for t in ["foo", " ", "bar"]:
                yield FakeChunk(t)

        wrapper = _AsyncStreamWrapper(gen(), on_done)
        async for _ in wrapper:
            pass

        assert received == ["foo bar"]

    async def test_chunks_yielded_to_caller(self):
        class FakeChunk:
            def __init__(self, t):
                self.choices = [type("c", (), {"delta": type("d", (), {"content": t})()})()]

        async def gen():
            for t in ["x", "y"]:
                yield FakeChunk(t)

        async def noop(*_):
            pass

        yielded = []
        wrapper = _AsyncStreamWrapper(gen(), noop)
        async for chunk in wrapper:
            yielded.append(chunk)
        assert len(yielded) == 2
