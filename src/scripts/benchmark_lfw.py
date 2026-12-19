"""大规模统计试验：LFW 200 人 × 3 张。

协议：
- 每人 3 张：第 1 张注册（enroll），第 2、3 张作为 genuine probe（共 400 张）
- 注册库 = 200 个 512 维向量（SQLite）
- 每个 probe 与全库比对（余弦，1:N 识别）
- 输出：同人/异人分数分布、top-1 识别率、阈值扫描（TP/FN/FP/TN、FAR/FRR）、
  错认样本明细；保存 output/benchmark_lfw_report.txt 与 per-probe CSV

用法: .venv/Scripts/python src/scripts/benchmark_lfw.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import OUTPUT_DIR  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.registry import FaceRegistry  # noqa: E402

PARQUET = PROJECT_ROOT / "data" / "lfw_full.parquet"
DB = PROJECT_ROOT / "data" / "bench_lfw.sqlite3"
N_PEOPLE = 200
IMGS_PER_PERSON = 3


def decode(img_dict) -> np.ndarray:
    buf = np.frombuffer(img_dict["bytes"], dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def report_stats(a: np.ndarray, name: str) -> None:
    if len(a) == 0:
        print(f"{name}: empty")
        return
    q = np.quantile(a, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print(f"{name}: n={len(a)} mean={a.mean():.4f} std={a.std():.4f} "
          f"min={a.min():.4f} max={a.max():.4f}")
    print(f"   quantiles p1/p5/p25/p50/p75/p95/p99 = {np.round(q, 4).tolist()}")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    if DB.exists():
        DB.unlink()

    print("load parquet...")
    tbl = pq.read_table(PARQUET)
    images = tbl.column("image").to_pylist()
    fnames = tbl.column("filename").to_pylist()
    cats = [fn.rsplit("_", 1)[0] for fn in fnames]
    print(f"rows={len(images)} persons={len(set(cats))}")

    cnt = Counter(cats)
    ok_people = sorted(p for p, c in cnt.items() if c >= IMGS_PER_PERSON)
    chosen = ok_people[:N_PEOPLE]
    chosen_set = set(chosen)
    print(f">=3 张的人 {len(ok_people)} 个，取前 {len(chosen)} 个")

    by_person: dict[str, list[int]] = {}
    for idx, c in enumerate(cats):
        if c in chosen_set:
            by_person.setdefault(c, []).append(idx)

    det = FaceDetector()
    emb = FaceEmbedder()
    reg = FaceRegistry(DB)

    # ---- enroll（每人第 1 张）----
    enroll_fail = 0
    for person in chosen:
        first = by_person[person][0]
        img = decode(images[first])
        faces = det.detect(img)
        if not faces:
            enroll_fail += 1
            print(f"[enroll fail] {person} <- {images[first]['path']}")
            continue
        f = max(faces, key=lambda x: x["bbox"][2] * x["bbox"][3])
        vec = emb.embed(align_face(img, f["landmarks"]))
        reg.enroll(person, vec, source=images[first]["path"])
    print(f"enroll 完成 {len(chosen) - enroll_fail}/{len(chosen)}")

    names_db = reg.names()
    mat = reg.all_embeddings()[1]
    print("注册库:", len(names_db), "人, 向量矩阵:", mat.shape)
    name_idx = {nm: i for i, nm in enumerate(names_db)}

    # ---- probes（每人第 2、3 张）----
    rows: list[dict] = []
    n_probe = n_no_face = 0
    for person in chosen:
        if person not in name_idx:
            continue  # 此人注册失败，无真值可比
        for k in (1, 2):
            img_idx = by_person[person][k]
            img = decode(images[img_idx])
            faces = det.detect(img)
            n_probe += 1
            if not faces:
                n_no_face += 1
                print(f"[probe fail] {person} <- {images[img_idx]['path']}")
                continue
            f = max(faces, key=lambda x: x["bbox"][2] * x["bbox"][3])
            vec = emb.embed(align_face(img, f["landmarks"]))
            scores = mat @ vec                       # (N,) 已 L2 归一化
            order = np.argsort(scores)[::-1]
            own = float(scores[name_idx[person]])
            top1 = names_db[order[0]]
            top2 = names_db[order[1]]
            rows.append({
                "person": person,
                "probe": images[img_idx]["path"],
                "top1": top1,
                "score_top1": float(scores[order[0]]),
                "top2": top2,
                "score_top2": float(scores[order[1]]),
                "score_own": own,
                "correct": top1 == person,
            })
    print(f"probe 总数 {n_probe}，检测无脸跳过 {n_no_face}，实际评测 {len(rows)}")

    # ---- 同人 / 异人分数分布 ----
    genuine = np.array([r["score_own"] for r in rows])
    impostor = np.array([
        r["score_top2"] if r["correct"] else r["score_top1"] for r in rows])
    report_stats(genuine, "Genuine(同人)")
    report_stats(impostor, "Impostor(异人最高分)")

    acc_top1 = float(np.mean([r["correct"] for r in rows]))
    print(f"\ntop-1 识别率（无阈值 argmax）: {acc_top1:.4f}  "
          f"({sum(r['correct'] for r in rows)}/{len(rows)})")

    # ---- 阈值扫描 ----
    print("\nthreshold sweep (probe-level):")
    print(f"{'t':>6} {'TP':>5} {'FN':>5} {'FP':>5} {'TN':>5} "
          f"{'FAR':>8} {'FRR':>8} {'Acc':>8}")
    sweep: list[tuple] = []
    for t in np.arange(0.20, 0.76, 0.05):
        tp = fn = fp = tn = 0
        for r in rows:
            if r["correct"] and r["score_top1"] >= t:
                tp += 1
            elif r["correct"]:
                fn += 1
            elif r["score_top1"] >= t:
                fp += 1
            else:
                tn += 1
        far = fp / (fp + tn) if (fp + tn) else float("nan")
        frr = fn / (fn + tp) if (fn + tp) else float("nan")
        acc = (tp + tn) / (tp + fn + fp + tn)
        print(f"{t:>6.2f} {tp:>5} {fn:>5} {fp:>5} {tn:>5} "
              f"{far:>8.4f} {frr:>8.4f} {acc:>8.4f}")
        sweep.append((t, tp, fn, fp, tn, far, frr, acc))

    errs = [r for r in rows if not r["correct"]]
    print(f"\n错认样本 {len(errs)} / {len(rows)}:")
    for r in errs[:25]:
        print(f"  {r['person']:28s} <- {r['probe']}  "
              f"-> {r['top1']} ({r['score_top1']:.3f}), "
              f"own={r['score_own']:.3f}, top2={r['top2']} ({r['score_top2']:.3f})")

    # ---- 保存 ----
    out_txt = OUTPUT_DIR / "benchmark_lfw_report.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"LFW benchmark: {len(chosen)} persons x {IMGS_PER_PERSON} imgs\n")
        f.write(f"enroll ok={len(chosen) - enroll_fail}, probes={len(rows)}, "
                f"no_face={n_no_face}, top1 acc={acc_top1:.4f}\n")
        f.write(f"genuine n={len(genuine)} mean={genuine.mean():.4f} "
                f"std={genuine.std():.4f}\n")
        f.write(f"impostor n={len(impostor)} mean={impostor.mean():.4f} "
                f"std={impostor.std():.4f}\n\n")
        f.write("t TP FN FP TN FAR FRR Acc\n")
        for row in sweep:
            f.write("%.2f %d %d %d %d %.4f %.4f %.4f\n" % row)
        f.write("\nerrors:\n")
        for r in errs:
            f.write(f"{r['person']} <- {r['probe']} -> {r['top1']} "
                    f"({r['score_top1']:.3f}) own={r['score_own']:.3f}\n")
    print("\nsaved:", out_txt)

    csv_path = OUTPUT_DIR / "benchmark_lfw_probes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved:", csv_path)
    reg.close()


if __name__ == "__main__":
    main()
