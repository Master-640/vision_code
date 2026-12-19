"""Evaluate decoded relay payloads with the frozen FP32 GlassID recognition chain."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.compression_relay import decode_payload, sha256_bytes  # noqa: E402
from face_demo.config import EMB_MODEL  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from imaging_p1_data import build_queries  # noqa: E402
from imaging_p1_eval import (  # noqa: E402
    BOOTSTRAPS, BOOTSTRAP_SEED, build_galleries, cluster_bootstrap_deltas, embed_batch, summarize,
)
from quantization_eval import prepare_plan  # noqa: E402
from study_reliability import normalize  # noqa: E402

OUT = ROOT / "outputs" / "compression_relay_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_compression_relay_20261219.md"
PREREG_SHA256 = "c4e5b081e76d6ce42b8135cf0479b195d7a3cb9cf42e8e3d08c0076d64142174"
TAU = 0.275
EXPECTED_CLEAN = {"top1": 305, "tar": 303, "far": 16, "detected_n": 610}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def distribution(values: list[float], prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError(f"empty distribution: {prefix}")
    return {
        f"{prefix}_min": float(arr.min()), f"{prefix}_p05": float(np.quantile(arr, 0.05)),
        f"{prefix}_median": float(np.median(arr)), f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_p95": float(np.quantile(arr, 0.95)), f"{prefix}_max": float(arr.max()),
        f"{prefix}_sum": float(arr.sum()),
    }


def evaluate_condition(images: list[np.ndarray], cid: str, queries: list[dict],
                       detector: FaceDetector, embedder: FaceEmbedder,
                       known_gallery: list[str], gallery: np.ndarray) -> list[dict]:
    metadata: list[dict | None] = []
    aligned_for_q: list[np.ndarray | None] = []
    for image in images:
        faces = []
        try:
            faces = detector.detect(image)
        except cv2.error:
            faces = []
        if faces:
            face = max(faces, key=lambda f: int(f["bbox"][2]) * int(f["bbox"][3]))
            aligned = align_face(image, face["landmarks"])
            bbox = face["bbox"]
            metadata.append({"detection_score": float(face["score"]), "bbox_h": int(bbox[3]), "bbox_w": int(bbox[2])})
            aligned_for_q.append(aligned)
        else:
            metadata.append(None)
            aligned_for_q.append(None)
    valid_index = [i for i, a in enumerate(aligned_for_q) if a is not None]
    embedded = embed_batch(embedder, [aligned_for_q[i] for i in valid_index])
    emb_lookup = {qi: embedded[j] for j, qi in enumerate(valid_index)}
    rows: list[dict] = []
    for qi, q in enumerate(queries):
        rec: dict = {"condition": cid, "query_index": qi, "identity": q["identity"], "role": q["role"],
                     "frame": q["frame"], "source": q["source"], "detected": metadata[qi] is not None,
                     "threshold": TAU}
        if metadata[qi] is None:
            rec.update({"detection_score": None, "bbox_h": None, "bbox_w": None, "top1": None,
                        "top1_correct": False, "score_top1": None, "score_top2": None, "margin": None,
                        "accepted": False, "tar_event": False, "far_event": False})
        else:
            vec = normalize(emb_lookup[qi])
            scores = gallery @ vec
            order = np.argsort(-scores, kind="stable")
            top1 = known_gallery[int(order[0])]
            correct = bool(q["role"] == "known" and top1 == q["identity"])
            score1 = float(scores[order[0]])
            accepted = bool(score1 >= TAU)
            rec.update({"detection_score": metadata[qi]["detection_score"], "bbox_h": metadata[qi]["bbox_h"],
                        "bbox_w": metadata[qi]["bbox_w"], "top1": top1, "top1_correct": correct,
                        "score_top1": score1, "score_top2": float(scores[order[1]]),
                        "margin": float(score1 - scores[order[1]]), "accepted": accepted,
                        "tar_event": bool(accepted and correct), "far_event": bool(accepted and q["role"] == "unknown")})
        rows.append(rec)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    data_dir = args.data_dir
    out = args.out_dir or data_dir
    if (out / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite: {out / 'results.json'}")
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not evaluate")
    data_audit = json.loads((data_dir / "data_audit.json").read_text(encoding="utf-8"))
    if data_audit.get("status") != "PASS":
        raise RuntimeError("independent data audit is not PASS; do not evaluate")
    ort.set_default_logger_severity(3)
    manifest = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    queries = manifest["queries"]
    conditions = manifest["conditions"]
    if len(queries) != 610 or len(conditions) != 9 or manifest["payload_rows"] != 610 * 9:
        raise RuntimeError("unexpected full joint-simulation dataset")
    if (sum(q["role"] == "known" for q in queries), sum(q["role"] == "unknown" for q in queries)) != (306, 304):
        raise RuntimeError("query role counts changed")
    plan, files_by_id, _needed, digest = prepare_plan(ROOT / "data" / "lfw_full.parquet")
    if manifest["source"]["parquet_sha256"] != digest:
        raise RuntimeError("parquet hash mismatch")
    fresh_queries = build_queries(plan, files_by_id)
    identity_fields = ("index", "identity", "role", "frame", "source")
    if [{k: q[k] for k in identity_fields} for q in queries] != [{k: q[k] for k in identity_fields} for q in fresh_queries]:
        raise RuntimeError("manifest query order or membership changed")
    table = pq.read_table(ROOT / "data" / "lfw_full.parquet", columns=["filename", "image"])
    source_rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    originals: list[np.ndarray] = []
    for q in queries:
        image = cv2.imdecode(np.frombuffer(source_rows[q["source"]]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (250, 250, 3) or image.dtype != np.uint8:
            raise RuntimeError(f"unexpected original image: {q['source']}")
        if sha256_bytes(np.ascontiguousarray(image).tobytes()) != q["original_pixel_sha256"]:
            raise RuntimeError(f"original pixel SHA mismatch: {q['source']}")
        originals.append(image)

    with (data_dir / "payloads.csv").open(newline="", encoding="utf-8") as handle:
        payload_meta = list(csv.DictReader(handle))
    if len(payload_meta) != 610 * 9:
        raise RuntimeError("payload CSV row count changed")
    payload_by_condition: dict[str, list[dict]] = {}
    for row in payload_meta:
        payload_by_condition.setdefault(row["condition"], []).append(row)
    for cond in conditions:
        rows = payload_by_condition.get(cond["id"], [])
        if ([int(r["query_index"]) for r in rows] != list(range(610))
                or any(r["payload_sha256"] != r["received_sha256"] for r in rows)):
            raise RuntimeError(f"payload order/hash mismatch: {cond['id']}")

    known_gallery, galleries = build_galleries(plan, files_by_id)
    gallery = galleries["fp32"]
    if len(known_gallery) != 153 or gallery.shape != (153, 512):
        raise RuntimeError("frozen gallery shape changed")
    detector = FaceDetector()
    embedder = FaceEmbedder(EMB_MODEL)
    started = time.perf_counter()
    all_rows: dict[str, list[dict]] = {}
    summary_rows: list[dict] = []

    print("running clean baseline", flush=True)
    clean_rows = evaluate_condition(originals, "clean", queries, detector, embedder, known_gallery, gallery)
    all_rows["clean"] = clean_rows
    clean_summary = {"id": "clean", "group": "baseline", "codec": None, "quality": None, "params": None,
                     **summarize(clean_rows, TAU)}
    clean_got = {"top1": clean_summary["closed_set_top1_correct"], "tar": clean_summary["tar_correct_accept"],
                 "far": clean_summary["unknown_accept"], "detected_n": clean_summary["detected_n"]}
    if clean_got != EXPECTED_CLEAN:
        raise AssertionError(f"clean baseline does not reproduce: {clean_got}")
    clean_summary["deltas_vs_clean"] = cluster_bootstrap_deltas(clean_rows, clean_rows)
    summary_rows.append(clean_summary)

    payload_rows_by_key = {(r["condition"], int(r["query_index"])): r for r in payload_meta}
    for ci, cond in enumerate(conditions, 1):
        cid = cond["id"]
        data = (data_dir / cond["file"]).read_bytes()
        if sha256_bytes(data) != cond["file_sha256"]:
            raise AssertionError(f"payload pack SHA mismatch: {cid}")
        decoded: list[np.ndarray] = []
        for qi in range(610):
            meta = payload_by_condition[cid][qi]
            offset, length = int(meta["offset"]), int(meta["payload_bytes"])
            payload = data[offset:offset + length]
            if len(payload) != length or sha256_bytes(payload) != meta["payload_sha256"]:
                raise AssertionError(f"payload slice mismatch: {cid}/{qi}")
            image = decode_payload(payload, cond["codec"])
            if image.shape != (250, 250, 3):
                raise AssertionError(f"decoded shape changed: {cid}/{qi}/{image.shape}")
            if cid == "png" and not np.array_equal(image, originals[qi]):
                raise AssertionError(f"lossless PNG did not reproduce original pixels: {qi}")
            decoded.append(image)
        rows = evaluate_condition(decoded, cid, queries, detector, embedder, known_gallery, gallery)
        for row in rows:
            meta = payload_rows_by_key[(cid, row["query_index"])]
            if row["source"] != meta["source"] or row["role"] != meta["role"]:
                raise AssertionError(f"payload/query alignment changed: {cid}/{row['query_index']}")
            row.update({
                "group": cond["group"], "codec": cond["codec"], "quality": cond["quality"],
                "payload_bytes": int(meta["payload_bytes"]), "payload_sha256": meta["payload_sha256"],
                "ble_duration_us": float(meta["ble_duration_us"]), "ble_duration_ms": float(meta["ble_duration_us"]) / 1000.0,
                "ble_packets": int(meta["ble_packets"]), "http_round_trip_ms": float(meta["http_round_trip_ms"]),
            })
        all_rows[cid] = rows
        summary = {"id": cid, "group": cond["group"], "codec": cond["codec"], "quality": cond["quality"],
                   "params": cond["params"]}
        summary.update(summarize(rows, TAU))
        summary.update(distribution([r["payload_bytes"] for r in rows], "payload_bytes"))
        summary.update(distribution([r["ble_duration_ms"] for r in rows], "ble_duration_ms"))
        summary.update(distribution([r["http_round_trip_ms"] for r in rows], "http_round_trip_ms"))
        summary["deltas_vs_clean"] = cluster_bootstrap_deltas(rows, clean_rows)
        summary_rows.append(summary)
        print(f"[{ci}/{len(conditions)}] {cid} detected={summary['detected_n']}/610 "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)

    if set(all_rows) != {"clean", *(c["id"] for c in conditions)}:
        raise AssertionError("condition coverage mismatch")
    png_summary = next(s for s in summary_rows if s["id"] == "png")
    png_counts = {"top1": png_summary["closed_set_top1_correct"], "tar": png_summary["tar_correct_accept"],
                  "far": png_summary["unknown_accept"], "detected_n": png_summary["detected_n"]}
    png_score_equal = True
    for clean_row, png_row in zip(clean_rows, all_rows["png"]):
        if clean_row["detected"] != png_row["detected"]:
            png_score_equal = False
            break
        if clean_row["detected"] and abs(clean_row["score_top1"] - png_row["score_top1"]) > 1e-7:
            png_score_equal = False
            break
    if png_counts != EXPECTED_CLEAN or not png_score_equal:
        raise AssertionError(f"PNG lossless anchor did not reproduce clean: {png_counts}, scores_equal={png_score_equal}")
    png_rows = payload_by_condition["png"]
    for summary in summary_rows:
        if summary["id"] == "clean":
            continue
        cid = summary["id"]
        ratios = [float(r["payload_bytes"]) / float(png_rows[i]["payload_bytes"]) for i, r in enumerate(payload_by_condition[cid])]
        summary["payload_ratio_to_png_median"] = float(np.median(ratios))

    per_query_fields = [
        "condition", "group", "codec", "quality", "query_index", "identity", "role", "frame", "source",
        "detected", "detection_score", "bbox_h", "bbox_w", "top1", "top1_correct", "score_top1",
        "score_top2", "margin", "threshold", "accepted", "tar_event", "far_event", "payload_bytes",
        "payload_sha256", "ble_duration_us", "ble_duration_ms", "ble_packets", "http_round_trip_ms",
    ]
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_query_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows["clean"])
        for cond in conditions:
            writer.writerows(all_rows[cond["id"]])

    flat_rows: list[dict] = []
    for s in summary_rows:
        flat = {k: v for k, v in s.items() if k not in {
            "params", "deltas_vs_clean", "closed_set_top1_wilson95", "tar_wilson95", "far_wilson95"}}
        flat["params_json"] = "" if s["params"] is None else json.dumps(s["params"], ensure_ascii=False, sort_keys=True)
        for metric in ("closed_set_top1", "tar", "far"):
            lo, hi = s[f"{metric}_wilson95"]
            flat[f"{metric}_ci_lo"], flat[f"{metric}_ci_hi"] = lo, hi
        for metric in ("top1", "tar", "far"):
            d = s["deltas_vs_clean"][metric]
            flat[f"delta_{metric}_pp"] = d["delta_pp"]
            flat[f"delta_{metric}_ci_lo_pp"], flat[f"delta_{metric}_ci_hi_pp"] = d["bootstrap95_pp"]
        flat_rows.append(flat)
    fieldnames: list[str] = []
    for flat in flat_rows:
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)

    elapsed = time.perf_counter() - started
    results = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": PREREG_SHA256, "dataset_manifest_sha256": sha256_file(data_dir / "dataset.json"),
        "runtime_seconds": round(elapsed, 1),
        "protocol": {
            "queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
            "conditions": 10, "payload_conditions": 9, "metric_order": ["closed_set_top1", "far", "tar"],
            "model": "fp32", "tau": TAU, "model_path": str(EMB_MODEL.relative_to(ROOT)).replace("\\", "/"),
            "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
            "descriptive_only": True, "performance_go_band": None, "recommended_quality": None,
            "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "identity cluster, paired with clean"},
            "ble_model": manifest["ble_model"], "relay": manifest["relay"],
        },
        "baseline_check": {
            "clean": {"expected": EXPECTED_CLEAN, "got": clean_got, "exact_match": True},
            "png": {"expected": EXPECTED_CLEAN, "got": png_counts, "exact_match": True,
                    "all_detected_and_score_fields_match_clean": png_score_equal},
        },
        "summary": summary_rows,
    }
    write_json(out / "results.json", results)
    print("wrote", out / "results.json", "rows", len(summary_rows), "elapsed", round(elapsed, 1), flush=True)


if __name__ == "__main__":
    main()
