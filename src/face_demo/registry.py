"""Compact, local identity vault with an in-process gallery snapshot cache.

The vault keeps one L2-normalised prototype per identity plus its observation
count. Raw embeddings and source images are not retained. New observations are
folded into the running prototype, so the query cost depends on the number of
identities instead of the number of enrolment photos.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import DB_PATH


def _normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError("embedding norm is zero")
    return vector / norm


class FaceRegistry:
    """SQLite-backed prototype store used by both the CLI and experiments."""

    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = Path(path)
        self._conn = sqlite3.connect(str(self.path))
        self._snapshot: tuple[tuple[str, ...], np.ndarray] | None = None
        self._snapshot_data_version: int | None = None
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS identity_profiles (
                name TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                observations INTEGER NOT NULL CHECK (observations > 0),
                updated_at TEXT NOT NULL
            )
            """
        )
        self._migrate_legacy()
        self._conn.commit()

    def _migrate_legacy(self) -> None:
        """Consolidate the original per-sample table once, then drop it."""
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_entries'"
        ).fetchone()
        if not exists:
            return
        rows = self._conn.execute(
            "SELECT name, embedding FROM face_entries ORDER BY id"
        ).fetchall()
        for name, blob in rows:
            self._enroll(_normalise(np.frombuffer(blob, dtype=np.float32)), name)
        self._conn.execute("DROP TABLE face_entries")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _enroll(self, embedding: np.ndarray, name: str) -> None:
        row = self._conn.execute(
            "SELECT embedding, observations FROM identity_profiles WHERE name=?",
            (name,),
        ).fetchone()
        if row is None:
            prototype, count = embedding, 1
        else:
            old = np.frombuffer(row[0], dtype=np.float32)
            count = int(row[1]) + 1
            prototype = _normalise((old * (count - 1) + embedding) / count)
        self._conn.execute(
            """
            INSERT INTO identity_profiles(name, embedding, observations, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                embedding=excluded.embedding,
                observations=excluded.observations,
                updated_at=excluded.updated_at
            """,
            (name, prototype.astype(np.float32).tobytes(), count, self._now()),
        )
        self._snapshot = None

    def enroll(self, name: str, embedding: np.ndarray, source: str = "") -> None:
        """Add an observation to an identity prototype.

        ``source`` is accepted for compatibility with the original API but is
        deliberately not persisted: the vault stores no source provenance.
        """
        del source
        if not name.strip():
            raise ValueError("name must not be empty")
        self._enroll(_normalise(embedding), name)
        self._conn.commit()

    def names(self) -> list[str]:
        return [r[0] for r in self._conn.execute(
            "SELECT name FROM identity_profiles ORDER BY name")]

    def profile(self, name: str) -> tuple[np.ndarray, int] | None:
        row = self._conn.execute(
            "SELECT embedding, observations FROM identity_profiles WHERE name=?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32), int(row[1])

    def count_samples(self, name: str | None = None) -> int:
        if name is None:
            return int(self._conn.execute(
                "SELECT COALESCE(SUM(observations), 0) FROM identity_profiles").fetchone()[0])
        row = self.profile(name)
        return 0 if row is None else row[1]

    def remove(self, name: str) -> bool:
        cur = self._conn.execute("DELETE FROM identity_profiles WHERE name=?", (name,))
        self._conn.commit()
        if cur.rowcount > 0:
            self._snapshot = None
        return cur.rowcount > 0

    def _read_embeddings(self) -> tuple[list[str], np.ndarray]:
        rows = self._conn.execute(
            "SELECT name, embedding FROM identity_profiles ORDER BY name").fetchall()
        if not rows:
            return [], np.zeros((0, 512), dtype=np.float32)
        names = [r[0] for r in rows]
        return names, np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    def all_embeddings(self) -> tuple[list[str], np.ndarray]:
        """Return a name-ordered gallery; the returned matrix is a read-only snapshot."""
        data_version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        if self._snapshot is None or data_version != self._snapshot_data_version:
            names, matrix = self._read_embeddings()
            matrix.setflags(write=False)
            self._snapshot = (tuple(names), matrix)
            self._snapshot_data_version = data_version
        names, matrix = self._snapshot
        return list(names), matrix

    def close(self) -> None:
        self._conn.close()

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM identity_profiles").fetchone()[0])
