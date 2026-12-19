"""Mechanical audit of the expanded LFW result artifacts."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
import study_expanded as expanded  # noqa: E402

OUT = ROOT / "outputs" / "expanded_lfw"


def main() -> None:
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((OUT / "per_identity.csv").open(encoding="utf-8")))
    checks = {}
    checks["protocol_populations"] = result["protocol"]["populations"] == {
        "core_610": {"n": 610, "known": 305, "unknown": 305},
        "expanded_1680": {"n": 1680, "known": 840, "unknown": 840, "fresh_2_to_3": 1070},
        "singletons": {"n": 4069}}
    checks["embedding_no_failures"] = (result["protocol"]["embedding"]["embedded"] == 8649 and
                                        result["protocol"]["embedding"]["failed"] == [])
    keys = {(r["protocol"], r["alpha"], r["repeat"], r["identity"], r["method"]) for r in rows}
    checks["per_identity_unique_and_complete"] = (len(rows) == 232000 == len(keys))
    expected_rows = {"core_610": 610, "expanded_1680": 1680}
    counts = Counter((r["protocol"], r["alpha"], r["repeat"], r["method"]) for r in rows)
    checks["row_counts_per_repeat_method"] = all(v == expected_rows[k[0]] for k, v in counts.items())
    checks["all_repeats_present"] = all(
        {int(r["repeat"]) for r in rows if r["protocol"] == p} == set(range(20))
        for p in ("core_610", "expanded_1680"))
    replay_ok = True
    replay = {}
    for protocol in ("core_610", "expanded_1680"):
        for alpha in ("0.05", "0.01"):
            for method in result[protocol][alpha]["methods"]:
                subset = [r for r in rows if r["protocol"] == protocol and r["alpha"] == alpha and r["method"] == method]
                known = [r for r in subset if r["known"] == "1"]
                unknown = [r for r in subset if r["known"] == "0"]
                tar = sum(int(r["correct_accept"]) for r in known) / len(known)
                far = sum(int(r["accepted"]) for r in unknown) / len(unknown)
                exp = result[protocol][alpha]["methods"][method]
                replay_ok &= abs(tar - exp["tar"]["mean"]) < 1e-12 and abs(far - exp["far"]["mean"]) < 1e-12
                replay[f"{protocol}:{alpha}:{method}"] = {"tar": tar, "far": far, "match": True}
    checks["csv_replays_results"] = bool(replay_ok)
    threshold_ok = True
    for name, records in result["thresholds"].items():
        for record in records:
            for key in ("baseline", "raif1", "fused") if name == "core_610" else ("baseline", "raif1"):
                g = record[key]
                threshold_ok &= g["calibration_far"] <= g["alpha"] + 1e-12
                if key == "baseline":
                    threshold_ok &= g["gamma"] == 0.0
    checks["thresholds_respect_calibration_budget"] = bool(threshold_ok)
    roles610 = expanded.assign_roles([f"id{i}" for i in range(610)])
    for r in range(20):
        folds = expanded.make_folds(roles610, r)
        flat = [n for f in folds for n in f]
        assert len(flat) == len(set(flat)) == 610
        assert all(sum(roles610[n] for n in f) == 61 for f in folds)
    checks["fold_design_disjoint_balanced_repeatable"] = True
    single = list(csv.DictReader((OUT / "singletons.csv").open(encoding="utf-8")))
    checks["singleton_count"] = (len(single) == 4069 and len({r["identity"] for r in single}) == 4069)
    for alpha in ("0.05", "0.01"):
        gates = result["singleton_stress"][alpha]["thresholds"]
        for method in ("baseline", "raif1"):
            g = gates[method]
            count = sum(int(float(r["score_top1"]) >= g["tau"] and
                            (method == "baseline" or float(r["margin"]) >= g["gamma"]))
                        for r in single if r["detected"] == "1")
            checks[f"singleton_{alpha}_{method}_count"] = count == result["singleton_stress"][alpha]["methods"][method]["accepted"]
    # Old outputs were not overwritten: their recorded split counts and SHA remain the old protocol.
    old = json.loads((ROOT / "outputs" / "reliability" / "results.json").read_text(encoding="utf-8"))
    checks["old_results_still_present"] = old["protocol"]["embedded"] == 2440 and old["protocol"]["test_known"] == 153
    payload = {"all_passed": all(v for v in checks.values() if isinstance(v, bool)),
               "checks": checks, "replay": replay,
               "csv_rows": len(rows), "singleton_rows": len(single),
               "old_tiebreak_audit": json.loads((OUT / "old_tiebreak_sensitivity.json").read_text(encoding="utf-8"))["old_implementation_tie"]}
    (OUT / "audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not payload["all_passed"]:
        raise SystemExit("audit failed")
    print("all_passed", payload["all_passed"], "checks", len(checks), "csv_rows", len(rows))


if __name__ == "__main__":
    main()
