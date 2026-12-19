"""YuNet 人脸检测：输入 BGR 图，输出人脸框 + 5 关键点 + 置信度。

依赖 assets/models/face_detection_yunet_2023mar.onnx（download_assets.py 拉取）。
"""

import cv2
import numpy as np

from .config import DET_MODEL


class FaceDetector:
    def __init__(self, score_threshold: float = 0.7, nms_threshold: float = 0.3,
                 top_k: int = 5000):
        if not DET_MODEL.exists():
            raise FileNotFoundError(f"检测模型缺失: {DET_MODEL}\n请先运行 src/scripts/download_assets.py")
        # 按字节加载，避开 OpenCV 的 ONNX 路径接口在中文目录下读取失败。
        self._det = cv2.FaceDetectorYN_create(
            "onnx", DET_MODEL.read_bytes(), "", (320, 320),
            score_threshold, nms_threshold, top_k,
        )

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """返回列表，每项: {"bbox": [x,y,w,h], "landmarks": (5,2), "score": float}"""
        h, w = image_bgr.shape[:2]
        self._det.setInputSize((w, h))
        ok, faces = self._det.detect(image_bgr)
        if not ok or faces is None:
            return []
        result = []
        for f in faces:
            result.append({
                "bbox": f[0:4].astype(int),
                "landmarks": f[4:14].reshape(5, 2),
                "score": float(f[14]),
            })
        return result


def draw_faces(image_bgr: np.ndarray, faces: list[dict]) -> np.ndarray:
    """画框与关键点，用于可视化验证。"""
    out = image_bgr.copy()
    for f in faces:
        x, y, w, h = f["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        for (lx, ly) in f["landmarks"]:
            cv2.circle(out, (int(lx), int(ly)), 2, (0, 0, 255), -1)
        cv2.putText(out, f"{f['score']:.2f}", (x, max(10, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return out
