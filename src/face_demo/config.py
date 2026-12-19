"""全局配置：路径、模型名、识别阈值。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
MODELS_DIR = ASSETS / "models"
IMAGES_DIR = ASSETS / "images"
OUTPUT_DIR = ROOT / "output"
REGISTRY_FILE = ROOT / "registry.json"
DB_PATH = ROOT / "face_db.sqlite3"
RELIABILITY_CALIBRATION = ROOT / "outputs" / "reliability" / "calibration.json"

# 模型文件名（由 src/scripts/download_assets.py 拉取）
DET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
EMB_MODEL = MODELS_DIR / "mobilefacenet.onnx"

# 对齐目标尺寸（ArcFace 约定）
ALIGN_SIZE = 112

# 识别阈值：cosine similarity >= 该值判为同一人（M6 实测标定）
MATCH_THRESHOLD = 0.4
