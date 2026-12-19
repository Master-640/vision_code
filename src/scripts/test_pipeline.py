"""M3-M5 联测：检测 → 对齐 → 512 维特征 → 相似度 sanity check。

用法: .venv/Scripts/python src/scripts/test_pipeline.py
输出: output/detect_*.jpg（画框）、output/aligned_*.jpg（对齐网格）、终端相似度矩阵
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import ALIGN_SIZE, IMAGES_DIR, OUTPUT_DIR  # noqa: E402
from face_demo.detector import FaceDetector, draw_faces  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.image_io import imread, imwrite  # noqa: E402


def largest_face(detector, img):
    faces = detector.detect(img)
    if not faces:
        return None
    return max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    det = FaceDetector()
    emb = FaceEmbedder()

    # --- 检测可视化 ---
    for name in ["obama.jpg", "two_people.jpg"]:
        img = imread(IMAGES_DIR / name)
        faces = det.detect(img)
        out = draw_faces(img, faces)
        imwrite(OUTPUT_DIR / f"detect_{name.replace('.', '_')}.jpg", out)
        print(f"[detect] {name}: {len(faces)} 张脸 -> output/detect_{name}")

    # --- 逐图取最大脸：对齐 + 特征 ---
    persons = ["obama.jpg", "obama2.jpg", "obama-240p.jpg", "biden.jpg",
               "lin-manuel-miranda.png", "alex-lacamoire.png"]
    feats: dict[str, np.ndarray] = {}
    for name in persons:
        img = imread(IMAGES_DIR / name)
        f = largest_face(det, img)
        if f is None:
            print(f"[skip] {name}: 未检测到人脸")
            continue
        aligned = align_face(img, f["landmarks"])
        vec = emb.embed(aligned)
        feats[name] = vec
        # 对齐结果存成网格一角
        imwrite(OUTPUT_DIR / f"aligned_{name.replace('.', '_')}.jpg", aligned)
        print(f"[embed] {name}: score={f['score']:.2f} vec_norm={np.linalg.norm(vec):.3f}")

    # --- 相似度矩阵 ---
    names = list(feats)
    print("\ncosine similarity:")
    print(f"{'':>22s}" + "".join(f"{n.split('.')[0][:8]:>12s}" for n in names))
    for i, a in enumerate(names):
        row = f"{a.split('.')[0][:20]:>22s}"
        for b in names:
            s = float(feats[a] @ feats[b])
            row += f"{s:>12.3f}"
        print(row)


if __name__ == "__main__":
    main()
