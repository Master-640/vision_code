"""人脸对齐：把 5 关键点仿射变换到 ArcFace 模板坐标，输出 112×112。

模板点顺序与 YuNet 输出一致：右眼、左眼、鼻尖、右嘴角、左嘴角。
坐标来自 InsightFace 的 arcface_sim 模板（112×112）。
"""

import cv2
import numpy as np

from .config import ALIGN_SIZE

DST_POINTS = np.array([
    [38.2946, 51.6963],   # 右眼
    [73.5318, 51.5014],   # 左眼
    [56.0252, 71.7366],   # 鼻尖
    [41.5493, 92.3655],   # 右嘴角
    [70.7299, 92.2041],   # 左嘴角
], dtype=np.float32)


def align_face(image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """按 5 点估计相似变换并对齐到 ALIGN_SIZE×ALIGN_SIZE。

    landmarks: shape (5,2)，顺序与 DST_POINTS 一致（右眼/左眼/鼻/右嘴角/左嘴角）。
    返回 uint8 BGR 对齐图。
    """
    src = np.asarray(landmarks, dtype=np.float32)
    # 先尝试相似变换（只允许平移旋转缩放），失败退化为完整仿射
    transform, inlier = cv2.estimateAffinePartial2D(src, DST_POINTS)
    if transform is None or not inlier.sum() >= 3:
        transform, _ = cv2.estimateAffine2D(src, DST_POINTS)
        if transform is None:
            raise ValueError("landmarks 无法估计对齐变换")
    aligned = cv2.warpAffine(
        image_bgr, transform, (ALIGN_SIZE, ALIGN_SIZE),
        flags=cv2.INTER_LINEAR,
    )
    return aligned
