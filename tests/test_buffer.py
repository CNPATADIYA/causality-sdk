"""Tests for EventBuffer and _RingBuffer (buffer.py).

Covers:
- _RingBuffer: overflow eviction, drain, dropped counter
- EventBuffer lifecycle: start / stop / idempotency
- put / put_sync: emitted counter, ring size, batch-size trigger
- _send_or_persist: retry, exponential backoff, fallback to storage
- _make_batch: batch metadata correctness
- Flush loop: timer trigger, batch-size trigger, full drain per iteration
- Drain loop: retries locally stored events when transport recovers
- Graceful shutdown: stop() drains ring before exiting
- Concurrency: many simultaneous puts are safe
"""

import asyncio
from unittest.mock import AsyncMock


from causality_sdk.core.buffer import BufferConfig, EventBuffer, _RingBuffer
from tests.conftest import make_envelope

# ---------------------------------------------------------------------------
# _RingBuffer unit tests
# ---------------------------------------------------------------------------


class TestRingBuffer:
    def test_put_within_capacity(self):
        rb = _RingBuffer(5)
        for i in range(5):
            assert rb.put(f"item-{i}") is True
        assert len(rb) == 5
        assert rb.dropped == 0

    def test_overflow_evicts_oldest(self):
        rb = _RingBuffer(3)
        for i in range(5):
            rb.put(f"item-{i}")
        assert len(rb) == 3
        assert rb.dropped == 2
        items = rb.drain(3)
        # Oldest two ("item-0", "item-1") were evicted; ring holds last 3
        assert items == ["item-2", "item-3", "item-4"]

    def test_put_returns_false_on_overflow(self):
        rb = _RingBuffer(1)
        rb.put("first")
        result = rb.put("second")  # evicts "first"
        assert result is False
        assert rb.dropped == 1

    def test_drain_up_to_n(self):
        rb = _RingBuffer(10)
        for i in range(6):
            rb.put(i)
        drained = rb.drain(4)
        assert len(drained) == 4
        assert len(rb) == 2

    def test_drain_more_than_available(self):
        rb = _RingBuffer(10)
        for i in range(3):
            rb.put(i)
        drained = rb.drain(100)
        assert len(drained) == 3
        assert len(rb) == 0

    def test_drain_empty_buffer(self):
        rb = _RingBuffer(10)
        assert rb.drain(5) == []

    def test_maxlen_zero_drops_everything(self):
        rb = _RingBuffer(0)
        rb.put("x")
        assert len(rb) == 0
        assert rb.dropped >= 1

    def test_dropped_accumulates(self):
        rb = _RingBuffer(2)
        for i in range(10):
            rb.put(i)
        assert rb.dropped == 8


# ---------------------------------------------------------------------------
# EventBuffer lifecycle
# ---------------------------------------------------------------------------


class TestBufferLifecycle:
    async def test_not_running_before_start(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        assert buf._running is False

    async def test_running_after_start(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        assert buf._running is True
        await buf.stop()

    async def test_start_idempotent(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        task1 = buf._flush_task
        await buf.start()
        assert buf._flush_task is task1  # same task, no duplicate
        await buf.stop()

    async def test_stop_sets_not_running(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        await buf.stop()
        assert buf._running is False

    async def test_stop_idempotent(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        await buf.stop()
        await buf.stop()  # second call is a no-op
        assert buf._running is False

    async def test_stop_cancels_flush_task(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        task = buf._flush_task
        await buf.stop()
        assert task.done()

    async def test_flush_and_drain_tasks_created(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        await buf.start()
        assert buf._flush_task is not None
        assert buf._drain_task is not None
        await buf.stop()

    async def test_multiple_start_stop_cycles(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        for _ in range(3):
            await buf.start()
            assert buf._running
            await buf.stop()
            assert not buf._running


# ---------------------------------------------------------------------------
# put() / put_sync()
# ---------------------------------------------------------------------------


class TestPut:
    async def test_put_increments_emitted(self, started_buffer):
        await started_buffer.put(make_envelope())
        assert started_buffer.total_emitted == 1

    async def test_put_multiple(self, started_buffer):
        for _ in range(5):
            await started_buffer.put(make_envelope())
        assert started_buffer.total_emitted == 5
        assert started_buffer.pending_count == 5

    async def test_put_overflow_evicts_oldest(self, mock_transport, mock_storage):
        cfg = BufferConfig(max_size=3, flush_interval_ms=10_000)
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        for _ in range(6):
            await buf.put(make_envelope())

        assert buf.total_emitted == 6
        assert buf._ring.dropped == 3
        assert buf.pending_count == 3
        await buf.stop()

    async def test_put_sync_adds_event(self, started_buffer):
        started_buffer.put_sync(make_envelope())
        assert started_buffer.total_emitted == 1

    async def test_put_sync_overflow_increments_dropped(self, mock_transport, mock_storage):
        cfg = BufferConfig(max_size=1, flush_interval_ms=10_000)
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        buf.put_sync(make_envelope())
        buf.put_sync(make_envelope())

        assert buf._ring.dropped == 1
        await buf.stop()

    async def test_put_triggers_flush_at_batch_size(self, mock_transport, mock_storage):
        """Putting batch_size events should set the flush event."""
        cfg = BufferConfig(
            max_size=1_000,
            flush_interval_ms=5_000,  # long timer so timer doesn't fire
            batch_size=5,
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        for _ in range(5):
            await buf.put(make_envelope())

        await asyncio.sleep(0.05)  # let background flush run
        assert mock_transport.send_batch.call_count >= 1
        await buf.stop()


# ---------------------------------------------------------------------------
# _send_or_persist
# ---------------------------------------------------------------------------


class TestSendOrPersist:
    async def test_success_increments_flushed(
        self, mock_transport, mock_storage, fast_buffer_config
    ):
        buf = EventBuffer(fast_buffer_config, mock_transport, mock_storage)
        await buf.start()
        events = [make_envelope() for _ in range(3)]
        await buf._send_or_persist(events)

        assert buf.total_flushed == 3
        mock_transport.send_batch.assert_called_once()
        await buf.stop()

    async def test_empty_list_is_no_op(self, mock_transport, mock_storage, fast_buffer_config):
        buf = EventBuffer(fast_buffer_config, mock_transport, mock_storage)
        await buf.start()
        await buf._send_or_persist([])
        mock_transport.send_batch.assert_not_called()
        assert buf.total_flushed == 0
        await buf.stop()

    async def test_retries_on_failure_then_succeeds(self, mock_storage):
        transport = AsyncMock()
        transport.send_batch = AsyncMock(
            side_effect=[Exception("net err"), Exception("timeout"), None]
        )
        cfg = BufferConfig(max_retries=3, base_retry_delay_s=0.001)
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        await buf._send_or_persist([make_envelope()])

        assert buf.total_flushed == 1
        assert transport.send_batch.call_count == 3
        await buf.stop()

    async def test_falls_back_to_storage_after_all_retries(self, mock_storage):
        transport = AsyncMock()
        transport.send_batch = AsyncMock(side_effect=Exception("always fails"))
        cfg = BufferConfig(max_retries=2, base_retry_delay_s=0.001)
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        await buf._send_or_persist([make_envelope()])

        assert buf.total_failed == 1
        mock_storage.store_events.assert_called_once()
        await buf.stop()

    async def test_storage_failure_does_not_raise(self, mock_storage):
        transport = AsyncMock()
        transport.send_batch = AsyncMock(side_effect=Exception("net"))
        mock_storage.store_events = AsyncMock(side_effect=Exception("disk full"))
        cfg = BufferConfig(max_retries=1, base_retry_delay_s=0.001)
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        await buf._send_or_persist([make_envelope()])  # must not raise

        assert buf.total_failed == 1
        await buf.stop()


# ---------------------------------------------------------------------------
# _make_batch
# ---------------------------------------------------------------------------


class TestMakeBatch:
    async def test_batch_metadata(self, started_buffer):
        events = [make_envelope(), make_envelope()]
        batch = started_buffer._make_batch(events)

        assert batch.batch_id is not None
        assert batch.event_count == 2
        assert batch.total_size_bytes > 0
        assert batch.batch_timestamp is not None
        assert len(batch.events) == 2

    async def test_batch_passed_to_transport(
        self, mock_transport, mock_storage, fast_buffer_config
    ):
        buf = EventBuffer(fast_buffer_config, mock_transport, mock_storage)
        await buf.start()
        events = [make_envelope()]
        await buf._send_or_persist(events)

        call_args = mock_transport.send_batch.call_args
        batch = call_args[0][0]
        assert batch.event_count == 1
        assert batch.total_size_bytes > 0
        await buf.stop()


# ---------------------------------------------------------------------------
# Flush loop behaviour
# ---------------------------------------------------------------------------


class TestFlushLoop:
    async def test_timer_triggers_flush(self, mock_transport, mock_storage):
        cfg = BufferConfig(
            flush_interval_ms=40, batch_size=1000, max_retries=1, base_retry_delay_s=0.001
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        for _ in range(5):
            await buf.put(make_envelope())

        await asyncio.sleep(0.12)  # > 3 × flush_interval

        assert buf.total_flushed >= 5
        await buf.stop()

    async def test_drain_ring_completely_per_tick(self, mock_transport, mock_storage):
        """Buffer drains ALL pending events per flush tick, not just one batch."""
        cfg = BufferConfig(
            max_size=500,
            flush_interval_ms=40,
            batch_size=5,
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        # 20 events → 4 batches of 5
        for _ in range(20):
            await buf.put(make_envelope())

        await asyncio.sleep(0.15)

        assert buf.total_flushed >= 20
        await buf.stop()

    async def test_batch_size_trigger_flushes_without_waiting_for_timer(
        self, mock_transport, mock_storage
    ):
        """100 events in the ring triggers flush before the 10-second timer fires."""
        cfg = BufferConfig(
            max_size=5_000,
            flush_interval_ms=10_000,  # 10 s — won't fire during test
            batch_size=10,
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        # Fill exactly batch_size
        for _ in range(10):
            await buf.put(make_envelope())

        await asyncio.sleep(0.08)

        assert mock_transport.send_batch.call_count >= 1
        await buf.stop()


# ---------------------------------------------------------------------------
# Drain loop
# ---------------------------------------------------------------------------


class TestDrainLoop:
    async def test_drain_loop_sends_locally_stored_events(self, mock_storage):
        """When count_pending > 0, drain loop calls transport and marks sent."""
        transport = AsyncMock()
        transport.send_batch = AsyncMock(return_value=None)

        pending = [make_envelope()]
        mock_storage.count_pending = AsyncMock(side_effect=[1, 0])  # 1 then 0
        mock_storage.load_pending = AsyncMock(return_value=pending)

        cfg = BufferConfig(
            flush_interval_ms=5_000,
            drain_interval_s=0.04,  # 40 ms for fast test
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        await asyncio.sleep(0.12)

        mock_storage.mark_sent.assert_called()
        await buf.stop()

    async def test_drain_loop_handles_transport_failure_gracefully(self, mock_storage):
        transport = AsyncMock()
        transport.send_batch = AsyncMock(side_effect=Exception("net"))
        mock_storage.count_pending = AsyncMock(return_value=1)
        mock_storage.load_pending = AsyncMock(return_value=[make_envelope()])

        cfg = BufferConfig(drain_interval_s=0.04, max_retries=1, base_retry_delay_s=0.001)
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        await asyncio.sleep(0.12)  # drain loop fires at least once, fails, keeps running
        assert buf._running  # buffer still running despite drain failure
        await buf.stop()


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------


class TestGracefulShutdown:
    async def test_stop_flushes_remaining_ring_events(self, mock_transport, mock_storage):
        cfg = BufferConfig(
            flush_interval_ms=60_000,  # timer won't fire during test
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        for _ in range(4):
            await buf.put(make_envelope())

        assert buf.pending_count == 4
        await buf.stop()

        assert buf.total_flushed >= 4

    async def test_stop_flush_on_transport_failure_persists_to_storage(self, mock_storage):
        transport = AsyncMock()
        transport.send_batch = AsyncMock(side_effect=Exception("down"))
        cfg = BufferConfig(
            flush_interval_ms=60_000,
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, transport, mock_storage)
        await buf.start()

        for _ in range(3):
            await buf.put(make_envelope())

        await buf.stop()

        mock_storage.store_events.assert_called()


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:
    async def test_concurrent_puts(self, started_buffer):
        tasks = [started_buffer.put(make_envelope()) for _ in range(50)]
        await asyncio.gather(*tasks)
        assert started_buffer.total_emitted == 50

    async def test_concurrent_puts_with_flush(self, mock_transport, mock_storage):
        cfg = BufferConfig(
            flush_interval_ms=30,
            batch_size=5,
            max_retries=1,
            base_retry_delay_s=0.001,
        )
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        async def producer():
            for _ in range(20):
                await buf.put(make_envelope())
                await asyncio.sleep(0.005)

        await producer()
        await asyncio.sleep(0.12)

        assert buf.total_emitted == 20
        assert buf.total_flushed >= 20
        await buf.stop()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    async def test_pending_count_property(self, mock_transport, mock_storage):
        cfg = BufferConfig(flush_interval_ms=60_000)
        buf = EventBuffer(cfg, mock_transport, mock_storage)
        await buf.start()

        assert buf.pending_count == 0
        for _ in range(3):
            await buf.put(make_envelope())
        assert buf.pending_count == 3
        await buf.stop()

    async def test_statistics_properties_start_at_zero(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        assert buf.total_emitted == 0
        assert buf.total_flushed == 0
        assert buf.total_failed == 0
        assert buf.pending_count == 0

    async def test_default_config_values(self, mock_transport, mock_storage):
        buf = EventBuffer(BufferConfig(), mock_transport, mock_storage)
        assert buf.config.max_size == 10_000
        assert buf.config.flush_interval_ms == 100
        assert buf.config.batch_size == 100
        assert buf.config.max_retries == 5
