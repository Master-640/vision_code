"""特征提取：MobileFaceNet（insightface w600k_mbf）→ 512 维 L2 归一化向量。

预处理口径与 insightface 一致：像素 (x - 127.5) / 127.5，映射到 [-1,1]。
依赖 assets/models/mobilefacenet.onnx（download_assets.py 拉取）。
"""

import numpy as np
import onnxruntime as ort
from pathlib import Path

from .config import EMB_MODEL


class FaceEmbedder:
    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else EMB_MODEL
        if not self.model_path.exists():
            raise FileNotFoundError(f"特征模型缺失: {self.model_path}\n请先运行 src/scripts/download_assets.py")
        self._sess = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """输入 112×112×3 uint8 对齐图，输出 512 维归一化向量。"""
        img = aligned_bgr.astype(np.float32)
        img = (img - 127.5) / 127.5                # -> [-1, 1]
        blob = img.transpose(2, 0, 1)[None, ...]   # (1,3,112,112)
        feat = self._sess.run(None, {self._input_name: blob})[0].flatten()
        norm = np.linalg.norm(feat)
        if norm < 1e-6:
            raise ValueError("特征向量模长为 0")
        return (feat / norm).astype(np.float32)
