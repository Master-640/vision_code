"""OpenCV 图像文件读写的 Unicode 路径兼容封装。"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


def imread(path: str | os.PathLike[str], flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """与 ``cv2.imread`` 相同，但通过内存缓冲区解码，支持 Windows 中文路径。"""
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, flags)


def imwrite(path: str | os.PathLike[str], image: np.ndarray,
            params: list[int] | None = None) -> bool:
    """与 ``cv2.imwrite`` 相同，但通过内存缓冲区编码，支持 Windows 中文路径。"""
    target = Path(path)
    if not target.suffix:
        return False
    try:
        ok, encoded = cv2.imencode(target.suffix, image, params or [])
        if not ok:
            return False
        target.write_bytes(encoded.tobytes())
    except (OSError, cv2.error):
        return False
    return True
