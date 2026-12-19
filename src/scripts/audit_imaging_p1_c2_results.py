"""Independently recount C2 outcomes, intervals and paired deltas from raw rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "imaging_p1_c2_20261219"
PREREG_SHA256 = "559229709239847f53a921351a4e7804401f2bfd05d7eb15a08d50e40f1fb827"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [centre - half, centre + half]


def close(a: float, b: float, tol: float = 1e-10) -> bool:
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    issues: list[str] = []
    passed = 0
    if sha256_file(ROOT / "docs/03_硬件与仿真/prereg_imaging_p1_c2_20261219.md") != PREREG_SHA256:
        issues.append("prereg hash")
    if result["prereg_sha256"] != PREREG_SHA256:
        issues.append("results prereg hash")
    if result["dataset_manifest_sha256"] != sha256_file(out / "dataset.json"):
        issues.append("manifest hash in results")
    if result.get("status") != "completed":
        issues.append("results status")
    if (out / "data_audit.json").exists():
        da = json.loads((out / "data_audit.json").read_text(encoding="utf-8"))
        if da.get("status") != "PASS":
            issues.append("data audit is not PASS")
    conds = {c["id"]: c for c in manifest["conditions"]}
    if len(conds) != 32:
        issues.append("manifest condition count")
    nq = manifest["source"]["queries"]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (out / "per_query.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["model"], row["condition"])].append(row)
    expected_rows = 2 * len(conds) * nq
    total_rows = sum(len(v) for v in groups.values())
    if total_rows != expected_rows:
        issues.append(f"per-query rows {total_rows} != {expected_rows}")
    if len(groups) != 2 * len(conds):
        issues.append("per-query group count")

    summaries = {(s["model"], s["id"]): s for s in result["summary"]}
    if len(summaries) != 2 * len(conds):
        issues.append("duplicate/missing summary keys")
    expected_thresholds = {"fp32": 0.275, "int8": 0.305}
    for (model, cid), rows in groups.items():
        s = summaries.get((model, cid))
        if s is None:
            issues.append(f"missing summary {model}/{cid}")
            continue
        cond = conds.get(cid)
        if cond is None:
            issues.append(f"unknown condition {cid}")
            continue
        for key in ("group", "sha256", "path", "n", "shape", "dtype", "file_bytes"):
            passed += 1
            if s[key] != cond[key]:
                issues.append(f"manifest metadata mismatch {model}/{cid}/{key}")
        passed += 1
        if s["params"] != cond["params"]:
            issues.append(f"params mismatch {model}/{cid}")
        if len(rows) != nq or len({r["query_index"] for r in rows}) != nq:
            issues.append(f"row coverage {model}/{cid}")
        known = [r for r in rows if r["role"] == "known"]
        unknown = [r for r in rows if r["role"] == "unknown"]
        if len(known) != 306 or len(unknown) != 304:
            issues.append(f"role counts {model}/{cid}")
        det = [r for r in rows if r["detected"] == "True"]
        top1 = sum(r["top1_correct"] == "True" for r in known)
        accepted = [r for r in det if float(r["score_top1"]) >= float(r["threshold"])]
        tar = sum(r["role"] == "known" and r["top1_correct"] == "True" for r in accepted)
        far = sum(r["role"] == "unknown" for r in accepted)
        kv = {
            "closed_set_top1_correct": top1, "tar_correct_accept": tar,
            "unknown_accept": far,
            "known_wrong_accept": sum(r["role"] == "known" and r["top1_correct"] == "False" for r in accepted),
            "detected_n": len(det), "known_detected_n": sum(r["role"] == "known" for r in det),
            "unknown_detected_n": sum(r["role"] == "unknown" for r in det),
            "known_n": len(known), "unknown_n": len(unknown), "total_n": len(rows),
        }
        for key, value in kv.items():
            passed += 1
            if int(s[key]) != int(value):
                issues.append(f"{model}/{cid}/{key}: summary {s[key]} != recomputed {value}")
        for key, k, n in (
            ("closed_set_top1", top1, len(known)), ("tar", tar, len(known)), ("far", far, len(unknown)),
        ):
            passed += 1
            if not close(s[key], k / n):
                issues.append(f"{model}/{cid}/{key} rate")
            lo, hi = wilson(k, n)
            passed += 1
            if not (close(s[f"{key}_wilson95"][0], lo) and close(s[f"{key}_wilson95"][1], hi)):
                issues.append(f"{model}/{cid}/{key} Wilson")
        for r in rows:
            passed += 1
            if float(r["threshold"]) != expected_thresholds[model]:
                issues.append(f"threshold changed {model}/{cid}")
                break
            if r["detected"] == "False":
                if r["top1_correct"] != "False" or r["accepted"] != "False" or r["tar_event"] != "False" or r["far_event"] != "False":
                    issues.append(f"missing-face not counted as failure {model}/{cid}")
            else:
                acc = float(r["score_top1"]) >= float(r["threshold"])
                if (r["accepted"] == "True") != acc:
                    issues.append(f"accepted flag {model}/{cid}")
                if (r["tar_event"] == "True") != (acc and r["role"] == "known" and r["top1_correct"] == "True"):
                    issues.append(f"tar event {model}/{cid}")
                if (r["far_event"] == "True") != (acc and r["role"] == "unknown"):
                    issues.append(f"far event {model}/{cid}")
            if r["role"] == "known" and r["top1_correct"] not in ("True", "False"):
                issues.append(f"known top1 flag invalid {model}/{cid}")
    locked_for = {(p["deficit_stops"], p["nominal_blur_px"]): p["condition"]
                  for p in manifest["policies"] if p["policy"] == "locked"}
    for model in ("fp32", "int8"):
        clean = summaries[(model, "clean")]
        for s in [x for x in result["summary"] if x["model"] == model]:
            for metric in ("top1", "tar", "far"):
                key = {"top1": "closed_set_top1", "tar": "tar", "far": "far"}[metric]
                delta = (s[key] - clean[key]) * 100.0
                d = s["deltas_vs_clean"][metric]
                passed += 1
                if not close(d["delta_pp"], delta, 1e-8):
                    issues.append(f"clean delta mismatch {model}/{s['id']}/{metric}")
                if not d["bootstrap95_pp"][0] <= d["bootstrap95_pp"][1]:
                    issues.append(f"clean bootstrap interval order {model}/{s['id']}/{metric}")
                if s["id"] == "clean":
                    continue
                q = s["params"]
                locked = summaries[(model, locked_for[(q["deficit_stops"], q["nominal_blur_px"])])]
                dl = s["deltas_vs_locked"][metric]
                delta_l = (s[key] - locked[key]) * 100.0
                passed += 1
                if not close(dl["delta_pp"], delta_l, 1e-8):
                    issues.append(f"locked delta mismatch {model}/{s['id']}/{metric}")
                if not dl["bootstrap95_pp"][0] <= dl["bootstrap95_pp"][1]:
                    issues.append(f"locked bootstrap interval order {model}/{s['id']}/{metric}")
    for model, expected in (("fp32", {"top1": 305, "tar": 303, "far": 16}),
                            ("int8", {"top1": 305, "tar": 301, "far": 12})):
        got = result["baseline_check"][model]["got"]
        passed += 3
        if got != expected or not result["baseline_check"][model]["exact_match"] or result["baseline_check"][model]["detected_n"] != 610:
            issues.append(f"baseline {model}")
    audit = {
        "status": "PASS" if not issues else "FAIL", "checked_items": passed,
        "independent_issue_count": len(issues), "issues": issues[:50],
        "groups_checked": len(groups), "per_query_rows_checked": total_rows,
        "metrics_recomputed": ["closed_set_top1", "far", "tar", "detected_n", "TAR/FAR events", "Wilson",
                               "delta vs clean", "delta vs matched locked", "clean baseline", "manifest metadata"],
        "note": "bootstrap intervals checked for ordering and point delta; draws are not re-seeded in this audit",
    }
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
