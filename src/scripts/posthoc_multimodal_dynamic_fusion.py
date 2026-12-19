"""Clearly labelled post-hoc descriptions of the corrected CREMA-D fusion run.

These quantities were not part of the confirmatory preregistered criteria and
must not be substituted for its NOT_SUPPORTED verdict.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "multimodal_dynamic_fusion_20261218"
METHODS = ["face_only", "voice_only", "equal", "fixed_weight", "dynamic"]


def wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(center - half), float(center + half)]


def far_difference(rows: list[dict], a: str, b: str, n_bootstrap: int = 5000) -> dict:
    dataset = {m: [r for r in rows if r["method"] == m and r["role"] == "unknown"] for m in (a, b)}
    success_a = np.asarray([r["accepted"] == "True" for r in dataset[a]], dtype=float)
    success_b = np.asarray([r["accepted"] == "True" for r in dataset[b]], dtype=float)
    clusters = np.asarray([r["actor_id"] for r in dataset[a]])
    unique, inverse = np.unique(clusters, return_inverse=True)
    count = np.bincount(inverse)
    sum_a = np.bincount(inverse, weights=success_a)
    sum_b = np.bincount(inverse, weights=success_b)
    rng = np.random.default_rng(20261218)
    draws = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        selected = rng.integers(0, len(unique), size=len(unique))
        draws[i] = (sum_a[selected].sum() - sum_b[selected].sum()) / count[selected].sum()
    return {
        "difference_pp": float((success_a.mean() - success_b.mean()) * 100),
        "ci95_pp": [float(x * 100) for x in np.percentile(draws, [2.5, 97.5])],
        "draws": n_bootstrap,
    }


def main() -> None:
    with (OUT / "per_query_test.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output = {"status": "posthoc_descriptive_not_confirmatory", "methods": {}, "far_differences_pp": {}}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        known = [r for r in selected if r["role"] == "known"]
        unknown = [r for r in selected if r["role"] == "unknown"]
        tar_count = sum(r["correct_accept"] == "True" for r in known)
        far_count = sum(r["accepted"] == "True" for r in unknown)
        known_scores = np.asarray([float(r["score"]) for r in known])
        unknown_scores = np.asarray([float(r["score"]) for r in unknown])
        output["methods"][method] = {
            "tar_wilson95": wilson(tar_count, len(known)),
            "far_wilson95": wilson(far_count, len(unknown)),
            "min_known_top1_score": float(known_scores.min()),
            "max_unknown_top1_score": float(unknown_scores.max()),
            "test_oracle_separable": bool(known_scores.min() > unknown_scores.max()),
        }
    for other in ("face_only", "voice_only", "equal", "fixed_weight"):
        output["far_differences_pp"][f"dynamic_minus_{other}"] = far_difference(rows, "dynamic", other)
    (OUT / "posthoc_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
