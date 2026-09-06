"""注册库：JSON 持久化 {name: {"embedding": [...], "source": str}}。

注册库在"手机/云端"层级里对应云端特征库；这里用本地 JSON 模拟。
"""

import json
from pathlib import Path

import numpy as np

from .config import REGISTRY_FILE


class FaceRegistry:
    def __init__(self, path: Path = REGISTRY_FILE):
        self.path = path
        self._data: dict = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def enroll(self, name: str, embedding: np.ndarray, source: str = "") -> None:
        """注册一个人脸（可多次注册同一人，匹配时取最高分）。"""
        if name not in self._data:
            self._data[name] = {"embeddings": [], "sources": []}
        self._data[name]["embeddings"].append(
            np.asarray(embedding, dtype=np.float32).tolist())
        self._data[name]["sources"].append(source)
        self.save()

    def names(self) -> list[str]:
        return sorted(self._data.keys())

    def all_embeddings(self) -> tuple[list[str], np.ndarray]:
        """返回 (名字列表, (N,512) 矩阵)，每条注册样本对应一行。"""
        names: list[str] = []
        vecs: list[np.ndarray] = []
        for name, rec in self._data.items():
            for v in rec["embeddings"]:
                names.append(name)
                vecs.append(np.asarray(v, dtype=np.float32))
        return names, np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)

    def remove(self, name: str) -> bool:
        if name in self._data:
            del self._data[name]
            self.save()
            return True
        return False

    def __len__(self) -> int:
        return len(self._data)
