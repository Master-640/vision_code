"""端到端 demo：注册 3 人 → 用新照片识别 → 双人图标注输出。

流程对应答辩口径：
  输入照片 → 人脸检测(YuNet) → 5点对齐(112×112) → MobileFaceNet 512维特征
  → 余弦相似度比对注册库 → 输出"是谁 + 分数"（低于阈值判陌生人）

用法: .venv/Scripts/python src/scripts/demo.py
输出: output/demo_result.jpg（双人图标注）；终端打印每张测试图的识别结果
"""

import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import IMAGES_DIR, OUTPUT_DIR  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.image_io import imread, imwrite  # noqa: E402
from face_demo.matcher import FaceMatcher  # noqa: E402
from face_demo.registry import FaceRegistry  # noqa: E402


def pipeline(det, emb, matcher, img):
    """检测 → 对齐 → 特征 → 比对，返回 [(bbox, 名字|None, 分数)]。"""
    result = []
    for f in det.detect(img):
        aligned = align_face(img, f["landmarks"])
        vec = emb.embed(aligned)
        name, score = matcher.match(vec)
        result.append((f["bbox"], name, score))
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    det = FaceDetector()
    emb = FaceEmbedder()
    reg = FaceRegistry()
    matcher = FaceMatcher(reg)

    # --- 1) 注册：obama / biden / lin-manuel-miranda ---
    enroll_plan = [
        ("obama.jpg", "Barack Obama"),
        ("biden.jpg", "Joe Biden"),
        ("lin-manuel-miranda.png", "Lin-Manuel Miranda"),
    ]
    for img_name, person in enroll_plan:
        img = imread(IMAGES_DIR / img_name)
        faces = det.detect(img)
        if not faces:
            print(f"[enroll] {img_name}: 未检测到人脸，跳过")
            continue
        f = max(faces, key=lambda x: x["bbox"][2] * x["bbox"][3])
        vec = emb.embed(align_face(img, f["landmarks"]))
        reg.enroll(person, vec, source=img_name)
        print(f"[enroll] {person:20s} <- {img_name}")

    # --- 2) 识别测试 ---
    tests = [
        ("obama2.jpg", "期望 Obama"),
        ("obama-240p.jpg", "期望 Obama（低分辨率鲁棒性）"),
        ("obama-1080p.jpg", "期望 Obama（高分辨率）"),
        ("alex-lacamoire.png", "期望 Unknown（未注册）"),
    ]
    for img_name, expect in tests:
        img = imread(IMAGES_DIR / img_name)
        res = pipeline(det, emb, matcher, img)
        if not res:
            print(f"[test ] {img_name:20s} 未检测到人脸 ({expect})")
            continue
        _, name, score = max(res, key=lambda r: r[2])
        shown = name if name is not None else "UNKNOWN"
        print(f"[test ] {img_name:20s} -> {shown:20s} score={score:.3f}  ({expect})")

    # --- 3) 双人图标注 ---
    img = imread(IMAGES_DIR / "two_people.jpg")
    res = pipeline(det, emb, matcher, img)
    for (x, y, w, h), name, score in res:
        label = f"{name if name is not None else 'UNKNOWN'} {score:.2f}"
        color = (0, 200, 0) if name is not None else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, label, (x, max(12, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    imwrite(OUTPUT_DIR / "demo_result.jpg", img)
    print(f"[visual] output/demo_result.jpg 已保存（{len(res)} 张脸标注）")

    # --- 4) 注册库内容 ---
    print(f"[db    ] SQLite 注册库 {len(reg)} 人: {', '.join(reg.names())}"
          f"（样本 {reg.count_samples()} 条）-> face_db.sqlite3")
    reg.close()


if __name__ == "__main__":
    main()
