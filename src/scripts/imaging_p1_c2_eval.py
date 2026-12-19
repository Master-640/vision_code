"""Evaluate the frozen C2 exposure/gain conditions with the real P1 recognition chain."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from imaging_p1_eval import (  # noqa: E402
    BOOTSTRAPS,
    BOOTSTRAP_SEED,
    MODELS,
    QUANT,
    build_galleries,
    cluster_bootstrap_deltas,
    embed_batch,
    summarize,
    write_json,
)
from quantization_eval import prepare_plan  # noqa: E402
from study_reliability import normalize  # noqa: E402

OUT = ROOT / "outputs" / "imaging_p1_c2_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_imaging_p1_c2_20261219.md"
PREREG_SHA256 = "559229709239847f53a921351a4e7804401f2bfd05d7eb15a08d50e40f1fb827"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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
    ort.set_default_logger_severity(3)
    manifest = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    if manifest["source"]["queries"] != 610 or len(manifest["queries"]) != 610:
        raise RuntimeError("full 610-query dataset required for evaluation")
    if len(manifest["conditions"]) != 32 or len(manifest["policies"]) != 54:
        raise RuntimeError("unexpected frozen C2 grid")
    plan, files_by_id, _needed, digest = prepare_plan(ROOT / "data" / "lfw_full.parquet")
    if manifest["source"]["parquet_sha256"] != digest:
        raise RuntimeError("parquet hash mismatch")
    expected_queries = manifest["queries"]
    known_gallery, galleries = build_galleries(plan, files_by_id)
    print("test identities", len([n for n, p in plan.items() if p["split"] == "test"]),
          "gallery", len(known_gallery), flush=True)
    detectors = FaceDetector()
    embedders = {m: FaceEmbedder(cfg["path"]) for m, cfg in MODELS.items()}
    all_rows: dict[str, dict[str, list[dict]]] = {m: {} for m in MODELS}
    summary_rows: list[dict] = []
    baseline_check: dict[str, dict] = {}
    old_results = json.loads((QUANT / "results.json").read_text(encoding="utf-8"))
    started = time.perf_counter()

    for ci, cond in enumerate(manifest["conditions"]):
        cid = cond["id"]
        array = np.load(data_dir / cond["path"], allow_pickle=False)
        images = array["images"]
        queries = array["queries"].tolist()
        if images.shape[0] != 610 or queries != [q["source"] for q in expected_queries]:
            raise AssertionError(f"bad data keys/shape in {cid}: {images.shape}")
        metadata: list[dict | None] = []
        aligned_for_q: list[np.ndarray | None] = []
        for qi, q in enumerate(expected_queries):
            image = images[qi]
            faces = []
            try:
                faces = detectors.detect(image)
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
        valid_aligned = [aligned_for_q[i] for i in valid_index]
        embedded = {m: embed_batch(embedders[m], valid_aligned) for m in MODELS}
        rows_by_model: dict[str, list[dict]] = {m: [] for m in MODELS}
        for model, cfg in MODELS.items():
            emb_lookup = {qi: embedded[model][j] for j, qi in enumerate(valid_index)}
            for qi, q in enumerate(expected_queries):
                rec = {
                    "model": model, "condition": cid, "group": cond["group"], "query_index": qi,
                    "identity": q["identity"], "role": q["role"], "frame": q["frame"], "source": q["source"],
                    "detected": bool(metadata[qi] is not None), "threshold": cfg["tau"],
                }
                if metadata[qi] is None:
                    rec.update({"detection_score": None, "bbox_h": None, "bbox_w": None, "top1": None,
                                "top1_correct": False, "score_top1": None, "score_top2": None,
                                "margin": None, "accepted": False, "tar_event": False, "far_event": False})
                else:
                    vec = normalize(emb_lookup[qi])
                    scores = galleries[model] @ vec
                    order = np.argsort(-scores, kind="stable")
                    top1 = known_gallery[int(order[0])]
                    correct = bool(q["role"] == "known" and top1 == q["identity"])
                    score1 = float(scores[order[0]])
                    accepted = bool(score1 >= cfg["tau"])
                    rec.update({
                        "detection_score": metadata[qi]["detection_score"], "bbox_h": metadata[qi]["bbox_h"],
                        "bbox_w": metadata[qi]["bbox_w"], "top1": top1, "top1_correct": correct,
                        "score_top1": score1, "score_top2": float(scores[order[1]]),
                        "margin": float(score1 - scores[order[1]]), "accepted": accepted,
                        "tar_event": bool(accepted and correct),
                        "far_event": bool(accepted and q["role"] == "unknown"),
                    })
                rows_by_model[model].append(rec)
        for model, cfg in MODELS.items():
            all_rows[model][cid] = rows_by_model[model]
            summary_rows.append({"model": model, **cond, **summarize(rows_by_model[model], cfg["tau"])})
            if cid == "clean":
                expected = cfg["expected"]
                got = {"top1": summary_rows[-1]["closed_set_top1_correct"],
                       "tar": summary_rows[-1]["tar_correct_accept"],
                       "far": summary_rows[-1]["unknown_accept"]}
                baseline_check[model] = {"expected": expected, "got": got,
                                         "exact_match": got == expected and summary_rows[-1]["detected_n"] == 610,
                                         "detected_n": summary_rows[-1]["detected_n"]}
                if not baseline_check[model]["exact_match"]:
                    raise AssertionError(f"clean baseline does not reproduce: {model} {baseline_check[model]}")
                old = old_results["metrics"][model]["test"]
                if (old["closed_set_top1_correct"] != expected["top1"] or
                        old["tar_correct_accept"] != expected["tar"] or
                        old["unknown_accept"] != expected["far"]):
                    raise AssertionError(f"quantization reference mismatch for {model}")
        print(f"[{ci+1}/{len(manifest['conditions'])}] {cid} detected={sum(bool(r['detected']) for r in all_rows['fp32'][cid])}/610 "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)

    clean_rows = {m: all_rows[m]["clean"] for m in MODELS}
    locked_for = {(p["deficit_stops"], p["nominal_blur_px"]): p["condition"]
                  for p in manifest["policies"] if p["policy"] == "locked"}
    for s in summary_rows:
        model = s["model"]
        rows = all_rows[model][s["id"]]
        s["deltas_vs_clean"] = cluster_bootstrap_deltas(rows, clean_rows[model])
        if s["id"] != "clean":
            q = s["params"]
            ref = all_rows[model][locked_for[(q["deficit_stops"], q["nominal_blur_px"])]]
            s["deltas_vs_locked"] = cluster_bootstrap_deltas(rows, ref)

    out.mkdir(parents=True, exist_ok=True)
    per_query_fields = [
        "model", "condition", "group", "query_index", "identity", "role", "frame", "source",
        "detected", "detection_score", "bbox_h", "bbox_w", "top1", "top1_correct", "score_top1",
        "score_top2", "margin", "threshold", "accepted", "tar_event", "far_event",
    ]
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_query_fields)
        w.writeheader()
        for model in MODELS:
            for cond in manifest["conditions"]:
                w.writerows(all_rows[model][cond["id"]])
    flat_rows = []
    for s in summary_rows:
        flat = {k: v for k, v in s.items() if k not in (
            "params", "deltas_vs_clean", "deltas_vs_locked", "closed_set_top1_wilson95", "tar_wilson95", "far_wilson95")}
        flat["params_json"] = json.dumps(s["params"], ensure_ascii=False, sort_keys=True)
        for metric in ("closed_set_top1", "tar", "far"):
            lo, hi = s[f"{metric}_wilson95"]
            flat[f"{metric}_ci_lo"], flat[f"{metric}_ci_hi"] = lo, hi
        for prefix, key in (("delta_", "deltas_vs_clean"), ("delta_locked_", "deltas_vs_locked")):
            if key not in s:
                continue
            for metric, d in s[key].items():
                flat[f"{prefix}{metric}_pp"] = d["delta_pp"]
                flat[f"{prefix}{metric}_ci_lo_pp"], flat[f"{prefix}{metric}_ci_hi_pp"] = d["bootstrap95_pp"]
        flat_rows.append(flat)
    fieldnames = []
    for flat in flat_rows:
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
    elapsed = time.perf_counter() - started
    results = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": PREREG_SHA256,
        "dataset_manifest_sha256": sha256_file(data_dir / "dataset.json"),
        "runtime_seconds": round(elapsed, 1),
        "protocol": {
            "queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
            "conditions": len(manifest["conditions"]), "policy_records": len(manifest["policies"]),
            "grid": manifest["grid"], "models": {
                m: {"tau": cfg["tau"], "model_path": str(cfg["path"].relative_to(ROOT)).replace("\\", "/")}
                for m, cfg in MODELS.items()},
            "metrics_order": ["closed_set_top1", "far", "tar"],
            "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
            "performance_go_band": None, "descriptive_only": True,
            "exposure_policy": "ideal target-brightness compensation x*g=2^e with optional shutter cap B; uses each frame's clean linear mean as oracle target",
            "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED,
                          "unit": "identity cluster, paired; automatic conditions vs clean and vs matched locked"},
        },
        "baseline_check": baseline_check,
        "summary": summary_rows,
    }
    write_json(out / "results.json", results)
    print("wrote", out / "results.json", "rows", len(summary_rows), "elapsed", round(elapsed, 1), flush=True)


if __name__ == "__main__":
    main()
