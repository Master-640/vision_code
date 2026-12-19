"""Finalize the GPU FP32 P1 run from its complete raw per-query table.

The initial writer stopped at summary.csv because a resolution-only field
(expected_side) was absent from the header. All 23,790 per-query rows had
already been written. This script rebuilds the derived summaries, paired
bootstrap and results.json from those raw rows; it does not rerun or alter them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
import imaging_p1_gpu_eval as g  # noqa: E402

OUT = ROOT / "outputs/imaging_p1_gpu_20261219"
DATA = ROOT / "outputs/imaging_p1_20261219"


def as_float(x):
    return None if x == "" else float(x)


def main() -> None:
    manifest = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    expected = manifest["queries"]
    raw = list(csv.DictReader((OUT / "per_query.csv").open(encoding="utf-8", newline="")))
    assert len(raw) == 39 * 610 and {r["model"] for r in raw} == {"fp32"}
    rows: dict[str, list[dict]] = {c["id"]: [] for c in manifest["conditions"]}
    for x in raw:
        rec = dict(x)
        rec["query_index"] = int(x["query_index"])
        rec["frame"] = int(x["frame"])
        for k in ("detected", "top1_correct", "accepted", "tar_event", "far_event"):
            rec[k] = x[k] == "True"
        rec["threshold"] = float(x["threshold"])
        for k in ("detection_score", "bbox_h", "bbox_w", "score_top1", "score_top2", "margin"):
            rec[k] = as_float(x[k]) if k in ("detection_score", "score_top1", "score_top2", "margin") else (None if x[k] == "" else int(x[k]))
        rows[rec["condition"]].append(rec)
    tau = g.MODELS["fp32"]["tau"]
    summary_rows = []
    for cond in manifest["conditions"]:
        s = {"model": "fp32", **cond, **g.summarize(rows[cond["id"]], tau)}
        if cond["group"] == "resolution":
            import numpy as np
            target_h = np.array([q["clean_bbox_h"] * cond["params"]["scale"] for q in expected])
            s.update({"nominal_target_face_h_median": float(np.median(target_h)),
                      "nominal_target_face_h_p05": float(np.quantile(target_h, 0.05)),
                      "nominal_target_face_h_p95": float(np.quantile(target_h, 0.95))})
        else:
            s.update({"nominal_target_face_h_median": None, "nominal_target_face_h_p05": None,
                      "nominal_target_face_h_p95": None})
        summary_rows.append(s)
    for s in summary_rows:
        s["deltas_vs_clean"] = g.cluster_bootstrap_deltas(rows[s["id"]], rows["clean"])
    clean = next(s for s in summary_rows if s["id"] == "clean")
    got = {"top1": clean["closed_set_top1_correct"], "tar": clean["tar_correct_accept"], "far": clean["unknown_accept"]}
    expected_counts = g.MODELS["fp32"]["expected"]
    baseline = {"fp32": {"expected": expected_counts, "got": got,
                         "exact_match": got == expected_counts and clean["detected_n"] == 610,
                         "detected_n": clean["detected_n"]}}
    assert baseline["fp32"]["exact_match"]
    flat_rows = []
    for s in summary_rows:
        flat = {k: v for k, v in s.items() if k not in ("params", "deltas_vs_clean", "closed_set_top1_wilson95", "tar_wilson95", "far_wilson95")}
        flat["params_json"] = json.dumps(s["params"], ensure_ascii=False, sort_keys=True)
        for metric in ("closed_set_top1", "tar", "far"):
            lo, hi = s[f"{metric}_wilson95"]
            flat[f"{metric}_ci_lo"], flat[f"{metric}_ci_hi"] = lo, hi
        for metric, d in s["deltas_vs_clean"].items():
            flat[f"delta_{metric}_pp"] = d["delta_pp"]
            flat[f"delta_{metric}_ci_lo_pp"], flat[f"delta_{metric}_ci_hi_pp"] = d["bootstrap95_pp"]
        flat_rows.append(flat)
    fieldnames = list(dict.fromkeys(k for row in flat_rows for k in row))
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
    results = {
        "status": "completed", "finished": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": g.PREREG_SHA256, "dataset_manifest_sha256": g.sha256_file(DATA / "dataset.json"),
        "execution": {"backend": "ONNX Runtime CUDAExecutionProvider batched FP32 embeddings; CPU YuNet detection/alignment",
                      "providers": {"fp32": ["CUDAExecutionProvider", "CPUExecutionProvider"]},
                      "batch_size": 256, "detection_workers": 1, "wall_seconds_compute": 309.8,
                      "summary_recovered_from_complete_per_query": True,
                      "note": "INT8 CUDA path rejected after parity failure; INT8 is not included in this GPU result table"},
        "protocol": {"queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
                     "models": {"fp32": {"tau": 0.275, "model_path": "assets/models/mobilefacenet.onnx"}},
                     "metrics_order": ["closed_set_top1", "far", "tar"],
                     "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
                     "performance_go_band": None, "descriptive_only": True,
                     "bootstrap": {"replicates": 2000, "seed": 20261219, "unit": "identity cluster, paired with clean"}},
        "baseline_check": baseline, "summary": summary_rows,
    }
    g.write_json(OUT / "results.json", results)
    print("wrote", OUT / "results.json", "rows", len(summary_rows))


if __name__ == "__main__":
    main()
