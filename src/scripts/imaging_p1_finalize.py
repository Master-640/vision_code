"""Finalize P1 summaries from the complete saved per-query table (no model rerun)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from imaging_p1_eval import (  # noqa: E402
    BOOTSTRAPS, BOOTSTRAP_SEED, MODELS, PREREG_SHA256, cluster_bootstrap_deltas,
    sha256_file, summarize, write_json,
)

OUT = ROOT / "outputs" / "imaging_p1_20261219"


def parse_row(row: dict[str, str]) -> dict:
    out: dict = dict(row)
    out["query_index"] = int(row["query_index"])
    out["frame"] = int(row["frame"])
    out["threshold"] = float(row["threshold"])
    for key in ("detected", "top1_correct", "accepted", "tar_event", "far_event"):
        out[key] = row[key] == "True"
    for key in ("score_top1", "score_top2", "margin", "detection_score"):
        out[key] = None if row[key] == "" else float(row[key])
    for key in ("bbox_h", "bbox_w"):
        out[key] = None if row[key] == "" else int(row[key])
    return out


def main() -> None:
    if sha256_file(ROOT / "docs/03_硬件与仿真/prereg_imaging_p1_20261219.md") != PREREG_SHA256:
        raise RuntimeError("prereg hash changed")
    manifest = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[str, list[dict]]] = {m: defaultdict(list) for m in MODELS}
    with (OUT / "per_query.csv").open(newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            r = parse_row(raw)
            rows[r["model"]][r["condition"]].append(r)
    if sum(len(v) for byc in rows.values() for v in byc.values()) != 2 * 39 * 610:
        raise AssertionError("per_query row count")
    if json.loads((OUT / "data_audit.json").read_text(encoding="utf-8"))["status"] != "PASS":
        raise RuntimeError("data audit is not PASS")
    old_results = json.loads((ROOT / "outputs/quantization/results.json").read_text(encoding="utf-8"))
    summary_rows = []
    baseline_check = {}
    for cond in manifest["conditions"]:
        for model, cfg in MODELS.items():
            rs = rows[model][cond["id"]]
            if len(rs) != 610 or len({r["query_index"] for r in rs}) != 610:
                raise AssertionError(f"incomplete {model}/{cond['id']}: {len(rs)}")
            if any(r["role"] != q["role"] or r["identity"] != q["identity"] or r["source"] != q["source"]
                   for r, q in zip(sorted(rs, key=lambda x: x["query_index"]), manifest["queries"])):
                raise AssertionError(f"metadata mismatch {model}/{cond['id']}")
            summ = {"model": model, **cond, **summarize(rs, cfg["tau"])}
            if cond["group"] == "resolution":
                target_h = np.array([q["clean_bbox_h"] * cond["params"]["scale"] for q in manifest["queries"]])
                summ.update({
                    "nominal_target_face_h_median": float(np.median(target_h)),
                    "nominal_target_face_h_p05": float(np.quantile(target_h, 0.05)),
                    "nominal_target_face_h_p95": float(np.quantile(target_h, 0.95)),
                })
            else:
                summ.update({"nominal_target_face_h_median": None, "nominal_target_face_h_p05": None,
                             "nominal_target_face_h_p95": None})
            summary_rows.append(summ)
            if cond["id"] == "clean":
                got = {"top1": summ["closed_set_top1_correct"], "tar": summ["tar_correct_accept"],
                       "far": summ["unknown_accept"]}
                baseline_check[model] = {"expected": cfg["expected"], "got": got,
                                         "exact_match": got == cfg["expected"] and summ["detected_n"] == 610,
                                         "detected_n": summ["detected_n"]}
                if not baseline_check[model]["exact_match"]:
                    raise AssertionError(f"baseline mismatch {model}: {baseline_check[model]}")
                old = old_results["metrics"][model]["test"]
                if old["closed_set_top1_correct"] != got["top1"] or old["tar_correct_accept"] != got["tar"] or old["unknown_accept"] != got["far"]:
                    raise AssertionError(f"quantization reference mismatch {model}")
    clean_rows = {m: rows[m]["clean"] for m in MODELS}
    for s in summary_rows:
        s["deltas_vs_clean"] = cluster_bootstrap_deltas(rows[s["model"]][s["id"]], clean_rows[s["model"]])
    flat_rows = []
    for s in summary_rows:
        flat = {k: v for k, v in s.items() if k not in ("params", "deltas_vs_clean", "closed_set_top1_wilson95",
                                                        "tar_wilson95", "far_wilson95")}
        flat["params_json"] = json.dumps(s["params"], ensure_ascii=False, sort_keys=True)
        for metric in ("closed_set_top1", "tar", "far"):
            lo, hi = s[f"{metric}_wilson95"]
            flat[f"{metric}_ci_lo"], flat[f"{metric}_ci_hi"] = lo, hi
        for metric, d in s["deltas_vs_clean"].items():
            flat[f"delta_{metric}_pp"] = d["delta_pp"]
            flat[f"delta_{metric}_ci_lo_pp"], flat[f"delta_{metric}_ci_hi_pp"] = d["bootstrap95_pp"]
        flat_rows.append(flat)
    fieldnames = []
    for flat in flat_rows:
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
    results = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": PREREG_SHA256,
        "dataset_manifest_sha256": sha256_file(OUT / "dataset.json"),
        "protocol": {
            "queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
            "models": {m: {"tau": cfg["tau"], "model_path": str(cfg["path"].relative_to(ROOT)).replace("\\", "/")}
                       for m, cfg in MODELS.items()},
            "metrics_order": ["closed_set_top1", "far", "tar"],
            "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
            "performance_go_band": None, "descriptive_only": True,
            "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED,
                          "unit": "identity cluster, paired with clean"},
        },
        "execution_note": "Full model pass wrote the complete per_query.csv (47,580 rows). A CSV-column union bug aborted only the first summary write; summaries were regenerated from the saved rows by imaging_p1_finalize.py with no model rerun.",
        "baseline_check": baseline_check, "summary": summary_rows,
    }
    write_json(OUT / "results.json", results)
    print("finalized", len(summary_rows), "summary rows; baseline", baseline_check, flush=True)


if __name__ == "__main__":
    main()
