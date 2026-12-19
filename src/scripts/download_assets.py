"""下载测试素材与端侧模型（不入库，见 .gitignore）。

用法:  python src/scripts/download_assets.py
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.face_demo.config import IMAGES_DIR, MODELS_DIR  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (vision_code demo)"}

# 测试人脸图：face_recognition 官方示例（同一人多张，便于 enroll/identify）
IMAGES = {
    "obama.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg",
    "obama2.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama2.jpg",
    "obama-240p.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama-240p.jpg",
    "obama-480p.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama-480p.jpg",
    "obama-720p.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama-720p.jpg",
    "obama-1080p.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama-1080p.jpg",
    "obama_small.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama_small.jpg",
    "biden.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg",
    "lin-manuel-miranda.png": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/lin-manuel-miranda.png",
    "alex-lacamoire.png": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/alex-lacamoire.png",
    "two_people.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/two_people.jpg",
}

# 检测模型：OpenCV Zoo YuNet
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_NAME = "face_detection_yunet_2023mar.onnx"

# 特征提取模型：InsightFace buffalo_s 里的 w600k_mbf.onnx（112×112 → 512 维）
BUFFALO_S_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
EMB_NAME = "mobilefacenet.onnx"  # w600k_mbf.onnx 重命名


def _download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"skip  {dst.name} (exists)")
        return
    print(f"fetch {dst.name}  <- {url}")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())
    print(f"  ok   {dst.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, url in IMAGES.items():
        _download(url, IMAGES_DIR / name)

    yunet = MODELS_DIR / YUNET_NAME
    _download(YUNET_URL, yunet)

    emb = MODELS_DIR / EMB_NAME
    if not emb.exists():
        zpath = MODELS_DIR / "buffalo_s.zip"
        _download(BUFFALO_S_URL, zpath)
        print("unzip buffalo_s.zip -> extract w600k_mbf.onnx")
        with zipfile.ZipFile(zpath) as z:
            z.extract("w600k_mbf.onnx", MODELS_DIR)
        (MODELS_DIR / "w600k_mbf.onnx").rename(emb)
        zpath.unlink()
        print(f"  ok   {emb.name} ready")
    else:
        print(f"skip  {emb.name} (exists)")


if __name__ == "__main__":
    main()
