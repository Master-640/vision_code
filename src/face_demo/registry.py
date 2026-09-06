"""注册库：SQLite 后端，模拟云端特征库。

表结构 face_entries(id, name, source, embedding BLOB)：
- name     身份（逻辑主键）
- embedding 512 维 float32 的原始字节（向量列，用于余弦检索）
- 匹配仍是全库扫描；规模化后可换 pgvector/FAISS 做 ANN 检索（答辩口径）
"""

import sqlite3
from pathlib import Path

import numpy as np

from .config import DB_PATH


class FaceRegistry:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS face_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source TEXT,
                embedding BLOB NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_face_name ON face_entries(name)")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def enroll(self, name: str, embedding: np.ndarray, source: str = "") -> None:
        """注册一个人脸样本（同一人可多条，匹配时取最高分）。"""
        blob = np.asarray(embedding, dtype=np.float32).tobytes()
        self._conn.execute(
            "INSERT INTO face_entries(name, source, embedding) VALUES (?, ?, ?)",
            (name, source, blob),
        )
        self._conn.commit()

    def names(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT name FROM face_entries ORDER BY name").fetchall()
        return [r[0] for r in rows]

    def all_embeddings(self) -> tuple[list[str], np.ndarray]:
        """返回 (每条样本的名字, (N,512) 矩阵)。"""
        rows = self._conn.execute(
            "SELECT name, embedding FROM face_entries ORDER BY id").fetchall()
        names: list[str] = []
        vecs: list[np.ndarray] = []
        for name, blob in rows:
            names.append(name)
            vecs.append(np.frombuffer(blob, dtype=np.float32))
        mat = np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)
        return names, mat

    def count_samples(self, name: str | None = None) -> int:
        if name is None:
            return int(self._conn.execute(
                "SELECT COUNT(*) FROM face_entries").fetchone()[0])
        return int(self._conn.execute(
            "SELECT COUNT(*) FROM face_entries WHERE name = ?", (name,)).fetchone()[0])

    def remove(self, name: str) -> bool:
        cur = self._conn.execute(
            "DELETE FROM face_entries WHERE name = ?", (name,))
        self._conn.commit()
        return cur.rowcount > 0

    def __len__(self) -> int:
        return int(self._conn.execute(
            "SELECT COUNT(DISTINCT name) FROM face_entries").fetchone()[0])
