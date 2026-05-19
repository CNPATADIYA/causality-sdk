"""Tests for LocalStorage (storage/local.py).

Covers:
- WAL mode is enabled on initialize()
- store_events: single, batch, idempotent INSERT OR REPLACE
- load_pending: ordering by created_at, limit parameter
- mark_sent: updates sent_at, clears from pending
- count_pending: correct count before and after mark_sent
- prune_old: only removes sent events older than retention window
- prune_unsent_old: drops unsent events past retention window
- Compression: payloads above threshold are zstd-compressed if available
- Corrupted rows: skipped and tombstoned in load_pending
- Concurrent writes are safe (WAL allows multiple readers + one writer)
"""

import asyncio
import time
from datetime import datetime, timezone
from unittest.mock import patch
from uuid import uuid4

import aiosqlite
import pytest

from causality_sdk.schemas.events import EventEnvelope, EventType, PromptEvent
from causality_sdk.storage.local import LocalStorage, _ZSTD_THRESHOLD_BYTES

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _envelope(sequence_number: int = 0) -> EventEnvelope:
    return EventEnvelope(
        event_id=uuid4(),
        event_type=EventType.PROMPT,
        trace_id=uuid4(),
        span_id=uuid4(),
        agent_id="test-agent",
        session_id=uuid4(),
        tenant_id="test-tenant",
        timestamp=datetime.now(timezone.utc),
        sequence_number=sequence_number,
        payload=PromptEvent(
            event_type=EventType.PROMPT,
            user_message=f"message-{sequence_number}",
        ),
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestInitialize:
    async def test_creates_db_file(self, tmp_path):
        db_path = tmp_path / "events.db"
        storage = LocalStorage(db_path=str(db_path))
        await storage.initialize()
        assert db_path.exists()

    async def test_creates_parent_dirs(self, tmp_path):
        db_path = tmp_path / "nested" / "dir" / "events.db"
        storage = LocalStorage(db_path=str(db_path))
        await storage.initialize()
        assert db_path.exists()

    async def test_idempotent_initialize(self, tmp_storage):
        """Calling initialize() twice must not raise."""
        await tmp_storage.initialize()

    async def test_wal_mode_enabled(self, tmp_path):
        db_path = tmp_path / "wal.db"
        storage = LocalStorage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            async with db.execute("PRAGMA journal_mode") as cur:
                row = await cur.fetchone()
        assert row[0].lower() == "wal"


# ---------------------------------------------------------------------------
# store_events
# ---------------------------------------------------------------------------


class TestStoreEvents:
    async def test_store_single(self, tmp_storage):
        envelope = _envelope()
        await tmp_storage.store_events([envelope])
        assert await tmp_storage.count_pending() == 1

    async def test_store_multiple(self, tmp_storage):
        envelopes = [_envelope(i) for i in range(5)]
        await tmp_storage.store_events(envelopes)
        assert await tmp_storage.count_pending() == 5

    async def test_store_empty_is_noop(self, tmp_storage):
        await tmp_storage.store_events([])  # must not raise
        assert await tmp_storage.count_pending() == 0

    async def test_store_is_idempotent(self, tmp_storage):
        """INSERT OR REPLACE: storing the same event twice keeps count = 1."""
        env = _envelope()
        await tmp_storage.store_events([env])
        await tmp_storage.store_events([env])  # same event_id
        assert await tmp_storage.count_pending() == 1

    async def test_stored_events_not_yet_sent(self, tmp_storage):
        await tmp_storage.store_events([_envelope()])
        pending = await tmp_storage.load_pending()
        assert len(pending) == 1


# ---------------------------------------------------------------------------
# load_pending
# ---------------------------------------------------------------------------


class TestLoadPending:
    async def test_returns_in_created_at_order(self, tmp_storage):
        for i in range(5):
            e = _envelope(i)
            await tmp_storage.store_events([e])
            time.sleep(0.002)

        pending = await tmp_storage.load_pending()
        [p.payload.message_history or p.sequence_number for p in pending]
        # Sequence numbers should be in ascending order (oldest first)
        actual_seqs = [p.sequence_number for p in pending]
        assert actual_seqs == sorted(actual_seqs)

    async def test_respects_limit(self, tmp_storage):
        for i in range(10):
            await tmp_storage.store_events([_envelope(i)])
        pending = await tmp_storage.load_pending(limit=3)
        assert len(pending) == 3

    async def test_returns_only_unsent(self, tmp_storage):
        envelopes = [_envelope(i) for i in range(4)]
        await tmp_storage.store_events(envelopes)
        await tmp_storage.mark_sent([str(envelopes[0].event_id), str(envelopes[1].event_id)])

        pending = await tmp_storage.load_pending()
        assert len(pending) == 2

    async def test_empty_when_all_sent(self, tmp_storage):
        e = _envelope()
        await tmp_storage.store_events([e])
        await tmp_storage.mark_sent([str(e.event_id)])
        pending = await tmp_storage.load_pending()
        assert pending == []

    async def test_round_trip_preserves_payload(self, tmp_storage):
        original = _envelope(42)
        await tmp_storage.store_events([original])
        pending = await tmp_storage.load_pending()

        assert len(pending) == 1
        restored = pending[0]
        assert restored.event_id == original.event_id
        assert restored.payload.user_message == "message-42"


# ---------------------------------------------------------------------------
# mark_sent
# ---------------------------------------------------------------------------


class TestMarkSent:
    async def test_mark_sent_removes_from_pending(self, tmp_storage):
        envs = [_envelope(i) for i in range(3)]
        await tmp_storage.store_events(envs)

        await tmp_storage.mark_sent([str(envs[0].event_id)])
        assert await tmp_storage.count_pending() == 2

    async def test_mark_sent_empty_list_is_noop(self, tmp_storage):
        e = _envelope()
        await tmp_storage.store_events([e])
        await tmp_storage.mark_sent([])
        assert await tmp_storage.count_pending() == 1

    async def test_mark_sent_nonexistent_id_is_safe(self, tmp_storage):
        await tmp_storage.mark_sent([str(uuid4())])  # no match; must not raise


# ---------------------------------------------------------------------------
# count_pending
# ---------------------------------------------------------------------------


class TestCountPending:
    async def test_zero_initially(self, tmp_storage):
        assert await tmp_storage.count_pending() == 0

    async def test_increments_on_store(self, tmp_storage):
        for i in range(4):
            await tmp_storage.store_events([_envelope(i)])
        assert await tmp_storage.count_pending() == 4

    async def test_decrements_on_mark_sent(self, tmp_storage):
        envs = [_envelope(i) for i in range(3)]
        await tmp_storage.store_events(envs)
        await tmp_storage.mark_sent([str(e.event_id) for e in envs[:2]])
        assert await tmp_storage.count_pending() == 1


# ---------------------------------------------------------------------------
# prune_old
# ---------------------------------------------------------------------------


class TestPruneOld:
    async def test_does_not_prune_fresh_sent(self, tmp_storage):
        """Events sent moments ago are within retention — must NOT be pruned."""
        e = _envelope()
        await tmp_storage.store_events([e])
        await tmp_storage.mark_sent([str(e.event_id)])

        pruned = await tmp_storage.prune_old()
        assert pruned == 0

    async def test_prunes_old_sent_events(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "prune.db"), retention_hours=0.0)
        await storage.initialize()

        e = _envelope()
        await storage.store_events([e])

        # Manually set sent_at to a long time ago
        ancient = time.time() - 9999
        async with aiosqlite.connect(str(storage.db_path)) as db:
            await db.execute(
                "UPDATE events SET sent_at = ? WHERE id = ?",
                (ancient, str(e.event_id)),
            )
            await db.commit()

        pruned = await storage.prune_old()
        assert pruned == 1
        assert await storage.count_pending() == 0

    async def test_prune_does_not_touch_unsent(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "p2.db"), retention_hours=0.0)
        await storage.initialize()

        e = _envelope()
        await storage.store_events([e])
        # Not marked sent — should not be pruned by prune_old
        pruned = await storage.prune_old()
        assert pruned == 0
        assert await storage.count_pending() == 1


# ---------------------------------------------------------------------------
# prune_unsent_old
# ---------------------------------------------------------------------------


class TestPruneUnsentOld:
    async def test_drops_old_unsent_events(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "unsent.db"), retention_hours=0.0)
        await storage.initialize()

        e = _envelope()
        await storage.store_events([e])

        # Force created_at to a long time ago
        async with aiosqlite.connect(str(storage.db_path)) as db:
            await db.execute(
                "UPDATE events SET created_at = ? WHERE id = ?",
                (time.time() - 9999, str(e.event_id)),
            )
            await db.commit()

        dropped = await storage.prune_unsent_old()
        assert dropped == 1
        assert await storage.count_pending() == 0

    async def test_fresh_unsent_not_dropped(self, tmp_storage):
        await tmp_storage.store_events([_envelope()])
        dropped = await tmp_storage.prune_unsent_old()
        assert dropped == 0
        assert await tmp_storage.count_pending() == 1


# ---------------------------------------------------------------------------
# Compression (zstd)
# ---------------------------------------------------------------------------


class TestCompression:
    def test_compress_small_payload_not_compressed(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "c.db"))
        small = b"x" * 10
        data, compressed = storage._compress(small)
        assert compressed is False
        assert data == small

    def test_compress_large_payload_compressed_if_zstd_available(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "c.db"))
        large = b"x" * (_ZSTD_THRESHOLD_BYTES + 100)

        if storage._zstd is None:
            pytest.skip("zstandard not installed")

        data, compressed = storage._compress(large)
        assert compressed is True
        assert len(data) < len(large)

    def test_decompress_round_trip(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "c.db"))
        if storage._zstd is None:
            pytest.skip("zstandard not installed")

        original = b"hello world " * 500  # > threshold
        compressed_data, was_compressed = storage._compress(original)
        assert was_compressed
        restored = storage._decompress(compressed_data, True)
        assert restored == original

    def test_decompress_uncompressed_data(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "c.db"))
        raw = b"small payload"
        result = storage._decompress(raw, False)
        assert result == raw

    async def test_compressed_events_survive_round_trip(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "comp.db"), retention_hours=24.0)
        await storage.initialize()

        if storage._zstd is None:
            pytest.skip("zstandard not installed")

        # Monkey-patch the threshold to force compression even on small payloads
        __import__("causality_sdk.storage.local", fromlist=["_ZSTD_THRESHOLD_BYTES"])

        with patch("causality_sdk.storage.local._ZSTD_THRESHOLD_BYTES", 1):
            # Re-create storage so it picks up the patched threshold
            s2 = LocalStorage(db_path=str(tmp_path / "comp.db"), retention_hours=24.0)
            env = _envelope(99)
            await s2.store_events([env])
            pending = await s2.load_pending()

        assert len(pending) == 1
        assert pending[0].event_id == env.event_id


# ---------------------------------------------------------------------------
# Corrupted row handling
# ---------------------------------------------------------------------------


class TestCorruptedRows:
    async def test_corrupted_row_is_skipped_and_tombstoned(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "corrupt.db"))
        await storage.initialize()

        # Insert a valid event
        good = _envelope(1)
        await storage.store_events([good])

        # Manually insert a corrupted row
        bad_id = str(uuid4())
        async with aiosqlite.connect(str(storage.db_path)) as db:
            await db.execute(
                "INSERT INTO events (id, data, compressed, created_at) VALUES (?,?,?,?)",
                (bad_id, b"not valid json at all!", 0, time.time()),
            )
            await db.commit()

        # load_pending should return only the good event
        pending = await storage.load_pending()
        assert len(pending) == 1
        assert pending[0].event_id == good.event_id

        # The corrupted row should have been tombstoned (sent_at set)
        async with aiosqlite.connect(str(storage.db_path)) as db:
            async with db.execute("SELECT sent_at FROM events WHERE id = ?", (bad_id,)) as cur:
                row = await cur.fetchone()
        assert row[0] is not None  # tombstoned


# ---------------------------------------------------------------------------
# Concurrent access
# ---------------------------------------------------------------------------


class TestConcurrentAccess:
    async def test_concurrent_stores_all_succeed(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "conc.db"))
        await storage.initialize()

        envelopes = [_envelope(i) for i in range(20)]

        async def store_one(env):
            await storage.store_events([env])

        await asyncio.gather(*(store_one(e) for e in envelopes))
        assert await storage.count_pending() == 20

    async def test_concurrent_load_and_store(self, tmp_path):
        storage = LocalStorage(db_path=str(tmp_path / "rw.db"))
        await storage.initialize()

        await storage.store_events([_envelope(i) for i in range(10)])

        async def reader():
            return await storage.load_pending()

        async def writer():
            await storage.store_events([_envelope(99)])

        results = await asyncio.gather(reader(), writer())
        assert isinstance(results[0], list)
