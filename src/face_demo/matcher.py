"""匹配：余弦相似度 + 阈值判定（对应答辩口径的"云端比对"）。"""

import numpy as np

from .config import MATCH_THRESHOLD
from .registry import FaceRegistry


class FaceMatcher:
    def __init__(self, registry: FaceRegistry, threshold: float = MATCH_THRESHOLD):
        self.registry = registry
        self.threshold = threshold

    def match(self, query: np.ndarray) -> tuple[str | None, float]:
        """返回 (最相似注册人, 分数)；低于阈值时名字为 None（判为陌生人）。

        所有向量均已 L2 归一化，余弦相似度 = 点积。
        """
        query = np.asarray(query, dtype=np.float32)
        names, mat = self.registry.all_embeddings()
        if mat.shape[0] == 0:
            return None, 0.0
        scores = mat @ query  # (N,)
        idx = int(np.argmax(scores))
        best = float(scores[idx])
        if best < self.threshold:
            return None, best
        return names[idx], best
