"""Async event ring buffer with batching, circuit breaker awareness, and graceful shutdown.

Decouples hot path (event emission) from I/O (transport). Events enter the
ring buffer in O(1) with zero I/O. A background task flushes every 100ms OR
when 100 events accumulate — whichever comes first.

On transport failure the buffer automatically falls back to LocalStorage.
A separate drain task retries local events when connectivity is restored.
SIGTERM/SIGINT trigger graceful drain before process exit.
"""

import asyncio
import collections
import logging
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from causality_sdk.schemas.events import EventBatch, EventEnvelope
from causality_sdk.storage.local import LocalStorage

logger = logging.getLogger(__name__)


@dataclass
class BufferConfig:
    """Configuration for the event buffer."""

    max_size: int = 10_000
    flush_interval_ms: int = 100
    batch_size: int = 100
    max_retries: int = 5
    base_retry_delay_s: float = 1.0
    drain_interval_s: float = 30.0


class _RingBuffer:
    """Fixed-capacity ring buffer backed by a deque.

    When full, the *oldest* event is silently evicted so the newest always win.
    All operations are O(1).
    """

    def __init__(self, maxsize: int) -> None:
        self._buf: collections.deque[EventEnvelope] = collections.deque(maxlen=maxsize)
        self._maxsize = maxsize
        self._dropped = 0

    def put(self, item: EventEnvelope) -> bool:
        """Append item. Returns False if an old item had to be dropped."""
        was_full = len(self._buf) == self._maxsize
        self._buf.append(item)
        if was_full:
            self._dropped += 1
        return not was_full

    def drain(self, n: int) -> list[EventEnvelope]:
        """Remove and return up to n items from the front."""
        count = min(n, len(self._buf))
        result: list[EventEnvelope] = []
        for _ in range(count):
            result.append(self._buf.popleft())
        return result

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def dropped(self) -> int:
        return self._dropped


class EventBuffer:
    """Async event ring buffer with background flush.

    Contract:
    - ``put()`` / ``put_sync()`` never block and never do I/O.
    - Flushing happens every ``flush_interval_ms`` ms OR when ``batch_size``
      events accumulate — whichever fires first.
    - On transport failure, events are persisted to ``LocalStorage``.
    - A drain task retries local events every ``drain_interval_s`` seconds.
    - SIGTERM / SIGINT trigger graceful shutdown.
    """

    def __init__(
        self,
        config: BufferConfig,
        transport,
        local_storage: LocalStorage,
    ) -> None:
        self.config = config
        self.transport = transport
        self.local_storage = local_storage

        self._ring = _RingBuffer(config.max_size)
        self._flush_event = asyncio.Event()
        self._flush_task: Optional[asyncio.Task] = None
        self._drain_task: Optional[asyncio.Task] = None
        self._running = False

        self._total_emitted = 0
        self._total_flushed = 0
        self._total_failed = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def put(self, envelope: EventEnvelope) -> None:
        """Add event to ring buffer. Never blocks, never does I/O."""
        accepted = self._ring.put(envelope)
        if not accepted:
            logger.warning(
                "Ring buffer overflow (max=%d): oldest event evicted. event_id=%s",
                self.config.max_size,
                envelope.event_id,
            )
        self._total_emitted += 1

        if len(self._ring) >= self.config.batch_size:
            self._flush_event.set()

    def put_sync(self, envelope: EventEnvelope) -> None:
        """Synchronous variant of ``put()`` for non-async call sites."""
        accepted = self._ring.put(envelope)
        if not accepted:
            logger.warning(
                "Ring buffer overflow (max=%d): oldest event evicted. event_id=%s",
                self.config.max_size,
                envelope.event_id,
            )
        self._total_emitted += 1

        if len(self._ring) >= self.config.batch_size:
            try:
                self._flush_event.set()
            except RuntimeError:
                pass  # No running loop in this thread; periodic timer will catch it

    async def start(self) -> None:
        """Start background flush + drain tasks and register signal handlers."""
        if self._running:
            return
        self._running = True
        await self.local_storage.initialize()
        self._flush_task = asyncio.create_task(self._flush_loop(), name="causality-flush")
        self._drain_task = asyncio.create_task(self._drain_local_loop(), name="causality-drain")
        self._register_signal_handlers()
        logger.info(
            "EventBuffer started: max_size=%d batch_size=%d flush_interval=%dms",
            self.config.max_size,
            self.config.batch_size,
            self.config.flush_interval_ms,
        )

    async def stop(self) -> None:
        """Graceful shutdown: flush remaining events then stop background tasks."""
        if not self._running:
            return
        self._running = False

        for task in (self._drain_task, self._flush_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Final sweep — drain whatever remains in the ring
        remaining = self._ring.drain(len(self._ring))
        if remaining:
            logger.info("Flushing %d remaining events on shutdown", len(remaining))
            await self._send_or_persist(remaining)

        logger.info(
            "EventBuffer stopped: emitted=%d flushed=%d failed=%d ring_dropped=%d",
            self._total_emitted,
            self._total_flushed,
            self._total_failed,
            self._ring.dropped,
        )

    # ------------------------------------------------------------------
    # Background tasks
    # ------------------------------------------------------------------

    def _register_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()

        def _graceful_shutdown():
            logger.info("Shutdown signal received — flushing EventBuffer")
            asyncio.create_task(self.stop())

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, _graceful_shutdown)
            except (RuntimeError, NotImplementedError):
                pass  # Windows / non-main thread

    async def _flush_loop(self) -> None:
        """Flush on 100ms timer OR when batch_size events accumulate."""
        interval = self.config.flush_interval_ms / 1000.0

        while self._running:
            try:
                try:
                    await asyncio.wait_for(self._flush_event.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    pass

                self._flush_event.clear()

                # Drain ring completely (possibly multiple batches)
                while len(self._ring) > 0:
                    batch = self._ring.drain(self.config.batch_size)
                    if batch:
                        await self._send_or_persist(batch)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Unexpected error in flush loop: %s", exc, exc_info=True)

    async def _drain_local_loop(self) -> None:
        """Periodically retry events that were saved to local storage."""
        while self._running:
            try:
                await asyncio.sleep(self.config.drain_interval_s)

                pending_count = await self.local_storage.count_pending()
                if pending_count == 0:
                    continue

                logger.info("Retrying %d locally buffered events", pending_count)
                pending = await self.local_storage.load_pending(limit=500)
                if not pending:
                    continue

                try:
                    batch = self._make_batch(pending)
                    await self.transport.send_batch(batch)
                    await self.local_storage.mark_sent([str(e.event_id) for e in pending])
                    await self.local_storage.prune_old()
                    self._total_flushed += len(pending)
                    logger.info("Drained %d events from local storage", len(pending))
                except Exception as exc:
                    logger.warning("Local storage drain failed: %s", exc)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Error in drain loop: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _send_or_persist(self, events: list[EventEnvelope]) -> None:
        """Send events to transport; persist to local storage on final failure."""
        if not events:
            return

        batch = self._make_batch(events)
        delay = 0.0

        for attempt in range(self.config.max_retries):
            if attempt > 0:
                await asyncio.sleep(delay)
            try:
                await self.transport.send_batch(batch)
                self._total_flushed += len(events)
                logger.debug(
                    "Flushed %d events (attempt %d/%d)",
                    len(events),
                    attempt + 1,
                    self.config.max_retries,
                )
                return
            except Exception as exc:
                delay = self.config.base_retry_delay_s * (2**attempt)
                if attempt < self.config.max_retries - 1:
                    logger.warning(
                        "Transport failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        self.config.max_retries,
                        delay,
                        exc,
                    )
                else:
                    logger.error(
                        "Transport failed after %d attempts, persisting to local storage: %s",
                        self.config.max_retries,
                        exc,
                    )

        try:
            await self.local_storage.store_events(events)
            self._total_failed += len(events)
        except Exception as storage_exc:
            logger.error("Local storage write failed: %s", storage_exc)
            self._total_failed += len(events)

    @staticmethod
    def _make_batch(events: list[EventEnvelope]) -> EventBatch:
        return EventBatch(
            events=events,
            batch_id=uuid4(),
            batch_timestamp=datetime.now(timezone.utc),
            event_count=len(events),
            total_size_bytes=sum(len(e.model_dump_json().encode("utf-8")) for e in events),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pending_count(self) -> int:
        return len(self._ring)

    @property
    def total_emitted(self) -> int:
        return self._total_emitted

    @property
    def total_flushed(self) -> int:
        return self._total_flushed

    @property
    def total_failed(self) -> int:
        return self._total_failed
