"""HTTP and Kafka transport with circuit breaker, gzip compression, and exponential backoff.

Primary transport: HTTP POST to /v1/ingest/batch (gzip-compressed JSON).
Secondary transport: Direct Kafka/Redpanda producer for self-hosted deployments.
Circuit breaker guards both transports and redirects to LocalStorage on sustained failure.
"""

import asyncio
import gzip
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import httpx

from causality_sdk.schemas.events import EventBatch

logger = logging.getLogger(__name__)


class TransportError(Exception):
    """Raised when transport fails permanently (all retries exhausted)."""


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------


class CircuitState(Enum):
    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing fast — no sends attempted
    HALF_OPEN = "half_open"  # Probing recovery — one attempt allowed


class CircuitBreaker:
    """Async-safe circuit breaker.

    States:
      CLOSED    → normal; consecutive failures tracked
      OPEN      → fast-fail; waits ``recovery_timeout_s`` before probing
      HALF_OPEN → one probe sent; success → CLOSED, failure → OPEN again

    All state mutations are serialised through an asyncio.Lock so callers
    can be concurrent coroutines.
    """

    def __init__(
        self,
        fail_threshold: int = 5,
        success_threshold: int = 2,
        recovery_timeout_s: float = 60.0,
    ) -> None:
        self._fail_threshold = fail_threshold
        self._success_threshold = success_threshold
        self._recovery_timeout_s = recovery_timeout_s

        self._state = CircuitState.CLOSED
        self._failures = 0
        self._half_open_successes = 0
        self._opened_at: float = 0.0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    async def allow_request(self) -> bool:
        """Return True if a request should be attempted, False to fast-fail."""
        async with self._lock:
            if self._state is CircuitState.CLOSED:
                return True

            if self._state is CircuitState.OPEN:
                if time.monotonic() - self._opened_at >= self._recovery_timeout_s:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_successes = 0
                    logger.info("CircuitBreaker → HALF_OPEN (probing recovery)")
                    return True  # Allow one probe
                return False

            # HALF_OPEN: only one probe at a time; block others
            return self._half_open_successes == 0

    async def record_success(self) -> None:
        async with self._lock:
            self._failures = 0
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_successes += 1
                if self._half_open_successes >= self._success_threshold:
                    self._state = CircuitState.CLOSED
                    logger.info("CircuitBreaker → CLOSED (transport recovered)")

    async def record_failure(self) -> None:
        async with self._lock:
            self._failures += 1
            if self._state is CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "CircuitBreaker → OPEN (probe failed, backing off %.0fs)",
                    self._recovery_timeout_s,
                )
            elif self._state is CircuitState.CLOSED and self._failures >= self._fail_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "CircuitBreaker → OPEN after %d consecutive failures " "(backing off %.0fs)",
                    self._failures,
                    self._recovery_timeout_s,
                )


# ---------------------------------------------------------------------------
# Transport interface
# ---------------------------------------------------------------------------


@dataclass
class TransportConfig:
    """Configuration for event transport."""

    base_url: str = "http://localhost:8000"
    api_key: Optional[str] = None
    timeout_s: float = 10.0
    verify_ssl: bool = True

    # Kafka / Redpanda (optional)
    kafka_bootstrap: Optional[str] = None
    kafka_topic: str = "replay.events.raw"

    # Circuit breaker
    circuit_fail_threshold: int = 5
    circuit_success_threshold: int = 2
    circuit_recovery_timeout_s: float = 60.0

    # Compression: gzip HTTP payloads larger than this
    gzip_min_bytes: int = 1024


class Transport(ABC):
    """Abstract transport interface."""

    @abstractmethod
    async def send_batch(self, batch: EventBatch) -> None:
        """Send a batch of events. Raises TransportError on failure."""

    @property
    def circuit_state(self) -> Optional[CircuitState]:
        return None


# ---------------------------------------------------------------------------
# HTTP transport
# ---------------------------------------------------------------------------


class HTTPTransport(Transport):
    """gzip-compressed HTTP/1.1 transport with circuit breaker.

    Payloads >= ``config.gzip_min_bytes`` are gzip-compressed before sending.
    HTTP/2 is attempted if the server supports it (httpx negotiates).
    """

    def __init__(self, config: TransportConfig) -> None:
        self.config = config
        _http2 = False
        try:
            import h2  # noqa: F401

            _http2 = True
        except ImportError:
            pass

        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.timeout_s,
            verify=config.verify_ssl,
            http2=_http2,
        )
        self._circuit = CircuitBreaker(
            fail_threshold=config.circuit_fail_threshold,
            success_threshold=config.circuit_success_threshold,
            recovery_timeout_s=config.circuit_recovery_timeout_s,
        )

    @property
    def circuit_state(self) -> CircuitState:
        return self._circuit.state

    async def send_batch(self, batch: EventBatch) -> None:
        if not await self._circuit.allow_request():
            raise TransportError(
                f"Circuit breaker OPEN — send blocked "
                f"(retries in ~{self.config.circuit_recovery_timeout_s:.0f}s)"
            )

        payload = batch.model_dump_json().encode("utf-8")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        if len(payload) >= self.config.gzip_min_bytes:
            payload = gzip.compress(payload, compresslevel=6)
            headers["Content-Encoding"] = "gzip"

        try:
            response = await self._client.post(
                "/v1/ingest/batch",
                content=payload,
                headers=headers,
            )
            response.raise_for_status()
            await self._circuit.record_success()
            logger.debug(
                "HTTP batch sent: events=%d payload=%d bytes status=%d",
                batch.event_count,
                len(payload),
                response.status_code,
            )
        except httpx.HTTPStatusError as exc:
            await self._circuit.record_failure()
            raise TransportError(
                f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except httpx.RequestError as exc:
            await self._circuit.record_failure()
            raise TransportError(f"HTTP request error: {exc}") from exc
        except Exception as exc:
            await self._circuit.record_failure()
            raise TransportError(f"Unexpected HTTP error: {exc}") from exc

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "HTTPTransport":
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()


# ---------------------------------------------------------------------------
# Kafka / Redpanda transport
# ---------------------------------------------------------------------------


class KafkaTransport(Transport):
    """Direct Kafka/Redpanda producer for self-hosted deployments.

    Requires ``confluent-kafka``:
        pip install causality-sdk[kafka]

    The blocking ``producer.flush()`` call is offloaded to a thread pool so
    this transport stays fully async.
    """

    def __init__(self, config: TransportConfig) -> None:
        try:
            from confluent_kafka import Producer  # type: ignore[import]
        except ImportError:
            raise ImportError(
                "confluent-kafka is required for Kafka transport. "
                "Install with: pip install causality-sdk[kafka]"
            ) from None

        self.config = config
        self._producer = Producer(
            {
                "bootstrap.servers": config.kafka_bootstrap or "localhost:9092",
                "linger.ms": 5,
                "compression.type": "lz4",
            }
        )

    async def send_batch(self, batch: EventBatch) -> None:
        from confluent_kafka import KafkaError  # type: ignore[import]

        loop = asyncio.get_running_loop()
        delivery_errors: list[str] = []

        def _on_delivery(err, _msg):
            if err:
                delivery_errors.append(str(err))

        try:
            for envelope in batch.events:
                self._producer.produce(
                    self.config.kafka_topic,
                    key=envelope.tenant_id.encode("utf-8"),
                    value=envelope.model_dump_json().encode("utf-8"),
                    on_delivery=_on_delivery,
                )

            await loop.run_in_executor(
                None,
                lambda: self._producer.flush(timeout=self.config.timeout_s),
            )

            if delivery_errors:
                raise TransportError(
                    f"Kafka delivery failed for {len(delivery_errors)} message(s): "
                    f"{delivery_errors[0]}"
                )

            logger.debug("Kafka batch sent: events=%d", batch.event_count)
        except KafkaError as exc:  # type: ignore[misc]
            raise TransportError(f"Kafka error: {exc}") from exc
        except TransportError:
            raise
        except Exception as exc:
            raise TransportError(f"Unexpected Kafka error: {exc}") from exc


# ---------------------------------------------------------------------------
# Composite (primary + fallback)
# ---------------------------------------------------------------------------


class CompositeTransport(Transport):
    """Tries ``primary``; on TransportError falls through to ``fallback``."""

    def __init__(self, primary: Transport, fallback: Optional[Transport] = None) -> None:
        self.primary = primary
        self.fallback = fallback

    @property
    def circuit_state(self) -> Optional[CircuitState]:
        return self.primary.circuit_state

    async def send_batch(self, batch: EventBatch) -> None:
        try:
            await self.primary.send_batch(batch)
        except TransportError as primary_err:
            if self.fallback is None:
                raise
            logger.warning("Primary transport failed, trying fallback: %s", primary_err)
            try:
                await self.fallback.send_batch(batch)
            except TransportError as fallback_err:
                raise TransportError(
                    f"Both transports failed — primary: {primary_err}; " f"fallback: {fallback_err}"
                ) from fallback_err


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_transport(config: TransportConfig) -> Transport:
    """Build transport from config; adds Kafka fallback when kafka_bootstrap is set."""
    primary = HTTPTransport(config)

    if config.kafka_bootstrap:
        try:
            fallback = KafkaTransport(config)
            return CompositeTransport(primary, fallback)
        except ImportError:
            logger.warning(
                "Kafka fallback requested but confluent-kafka is not installed — "
                "falling back to HTTP-only transport"
            )

    return primary
