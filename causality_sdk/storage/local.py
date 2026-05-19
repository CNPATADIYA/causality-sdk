"""Local SQLite storage with WAL mode, zstd compression, and configurable retention.

Events are persisted here when the transport pipeline is unavailable.
The EventBuffer's drain task retries them automatically when connectivity
is restored.

Design choices:
- WAL journal mode: concurrent readers + writer without table-level locking
- PRAGMA synchronous=NORMAL: safe (no data loss on OS crash) and fast with WAL
- zstd compression: payloads > 4 KB are compressed at level 3 (~3-5x ratio)
- 24-hour default retention: sent events are pruned; unsent events older than
  the retention window are dropped (they will never be sent anyway)
"""

import logging
import time
from pathlib import Path

import aiosqlite
from pydantic import ValidationError

from causality_sdk.schemas.events import EventEnvelope

logger = logging.getLogger(__name__)

_ZSTD_THRESHOLD_BYTES = 4096
_WAL_PRAGMAS = [
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA cache_size=-8000",  # 8 MB page cache
    "PRAGMA temp_store=MEMORY",
]


def _try_import_zstd():
    try:
        import zstandard  # type: ignore[import]

        return zstandard
    except ImportError:
        return None


class LocalStorage:
    """Async SQLite storage for offline event persistence.

    Features
    --------
    - WAL mode for concurrent writes without full-table locks
    - Optional zstd compression for large payloads (>4 KB)
    - Configurable retention period (default 24 h)
    - ``prune_old()`` removes sent events; ``prune_unsent_old()`` drops
      expired unsent events that will never be deliverable
    """

    def __init__(
        self,
        db_path: str = "~/.replayos/events.db",
        retention_hours: float = 24.0,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_hours = retention_hours
        self._zstd = _try_import_zstd()

        if self._zstd is None:
            logger.debug(
                "zstandard not installed — payload compression disabled. "
                "Install with: pip install zstandard"
            )

    # ------------------------------------------------------------------
    # Schema setup
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Create tables and enable WAL mode. Idempotent."""
        async with aiosqlite.connect(str(self.db_path)) as db:
            for pragma in _WAL_PRAGMAS:
                await db.execute(pragma)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id          TEXT    PRIMARY KEY,
                    data        BLOB    NOT NULL,
                    compressed  INTEGER NOT NULL DEFAULT 0,
                    created_at  REAL    NOT NULL,
                    sent_at     REAL    NULL
                )
                """)
            # Partial index covers only unsent rows — keeps it small and fast
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_pending
                    ON events (created_at)
                    WHERE sent_at IS NULL
                """)
            await db.commit()
            logger.info(
                "LocalStorage initialized at %s (WAL, retention=%.1fh)",
                self.db_path,
                self.retention_hours,
            )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def store_events(self, envelopes: list[EventEnvelope]) -> None:
        """Persist events to SQLite. Existing rows are replaced (idempotent)."""
        if not envelopes:
            return

        now = time.time()
        rows: list[tuple] = []
        for envelope in envelopes:
            raw = envelope.model_dump_json().encode("utf-8")
            blob, compressed = self._compress(raw)
            rows.append((str(envelope.event_id), blob, int(compressed), now))

        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executemany(
                """
                INSERT OR REPLACE INTO events (id, data, compressed, created_at)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            await db.commit()

        logger.debug("Stored %d events to local SQLite", len(envelopes))

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def load_pending(self, limit: int = 500) -> list[EventEnvelope]:
        """Return up to ``limit`` unsent events ordered by creation time.

        Corrupted rows are marked as sent so they don't block future reads.
        """
        envelopes: list[EventEnvelope] = []
        corrupted: list[tuple] = []
        now = time.time()

        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            async with db.execute(
                """
                SELECT id, data, compressed FROM events
                WHERE sent_at IS NULL
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ) as cursor:
                async for event_id, data, compressed in cursor:
                    try:
                        raw = self._decompress(bytes(data), bool(compressed))
                        envelope = EventEnvelope.model_validate_json(raw)
                        envelopes.append(envelope)
                    except (ValidationError, Exception) as exc:
                        logger.error(
                            "Corrupted event %s in local storage — skipping: %s",
                            event_id,
                            exc,
                        )
                        corrupted.append((now, event_id))

            if corrupted:
                await db.executemany("UPDATE events SET sent_at = ? WHERE id = ?", corrupted)
                await db.commit()

        logger.debug("Loaded %d pending events from local storage", len(envelopes))
        return envelopes

    # ------------------------------------------------------------------
    # Mark sent
    # ------------------------------------------------------------------

    async def mark_sent(self, event_ids: list[str]) -> None:
        """Mark events as successfully delivered."""
        if not event_ids:
            return

        now = time.time()
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executemany(
                "UPDATE events SET sent_at = ? WHERE id = ?",
                [(now, eid) for eid in event_ids],
            )
            await db.commit()

        logger.debug("Marked %d events as sent", len(event_ids))

    # ------------------------------------------------------------------
    # Counts
    # ------------------------------------------------------------------

    async def count_pending(self) -> int:
        """Return number of unsent events."""
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            async with db.execute("SELECT COUNT(*) FROM events WHERE sent_at IS NULL") as cursor:
                row = await cursor.fetchone()
                return row[0] if row else 0

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------

    async def prune_old(self) -> int:
        """Delete sent events older than ``retention_hours``. Returns row count."""
        cutoff = time.time() - self.retention_hours * 3600
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            cursor = await db.execute(
                "DELETE FROM events WHERE sent_at IS NOT NULL AND sent_at < ?",
                (cutoff,),
            )
            await db.commit()
            deleted = cursor.rowcount

        if deleted:
            logger.info("Pruned %d sent events (retention=%.1fh)", deleted, self.retention_hours)
        return deleted

    async def prune_unsent_old(self) -> int:
        """Drop unsent events older than ``retention_hours`` (undeliverable).

        Returns row count. These events existed only in local storage and will
        never be delivered; holding them indefinitely wastes disk space.
        """
        cutoff = time.time() - self.retention_hours * 3600
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            cursor = await db.execute(
                "DELETE FROM events WHERE sent_at IS NULL AND created_at < ?",
                (cutoff,),
            )
            await db.commit()
            dropped = cursor.rowcount

        if dropped:
            logger.warning(
                "Dropped %d unsent events older than %.1fh (retention limit exceeded)",
                dropped,
                self.retention_hours,
            )
        return dropped

    # ------------------------------------------------------------------
    # Compression helpers
    # ------------------------------------------------------------------

    def _compress(self, data: bytes) -> tuple[bytes, bool]:
        if self._zstd and len(data) >= _ZSTD_THRESHOLD_BYTES:
            cctx = self._zstd.ZstdCompressor(level=3)
            return cctx.compress(data), True
        return data, False

    def _decompress(self, data: bytes, compressed: bool) -> bytes:
        if compressed and self._zstd:
            dctx = self._zstd.ZstdDecompressor()
            return dctx.decompress(data)
        return data
