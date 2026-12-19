"""Independently recount GPU P1 per-query outcomes and check the summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "imaging_p1_gpu_20261219"
DATA = ROOT / "outputs" / "imaging_p1_20261219"
PREREG_SHA256 = "5dbea214fe8176e8789d46d12f6392d975f337efc35432b465925000c965310b"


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
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    issues: list[str] = []
    passed = 0
    if sha256_file(ROOT / "docs/03_硬件与仿真/prereg_imaging_p1_20261219.md") != PREREG_SHA256:
        issues.append("prereg hash")
    if result["prereg_sha256"] != PREREG_SHA256:
        issues.append("results prereg hash")
    if result["dataset_manifest_sha256"] != sha256_file(DATA / "dataset.json"):
        issues.append("manifest hash in results")
    if (DATA / "data_audit.json").exists():
        da = json.loads((DATA / "data_audit.json").read_text(encoding="utf-8"))
        if da.get("status") != "PASS":
            issues.append("data audit is not PASS")
    run = json.loads((OUT / "gpu_run.json").read_text(encoding="utf-8"))
    if "CUDAExecutionProvider" not in run.get("available_providers", []):
        issues.append("CUDA provider not available")
    for m in ("fp32",):
        if (run["phase_timings"]["providers"].get(m) or [None])[0] != "CUDAExecutionProvider":
            issues.append(f"{m} not recorded on CUDA")
    if not all(v.get("exact_match") for v in result.get("baseline_check", {}).values()):
        issues.append("clean baseline not exact")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (OUT / "per_query.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["model"], row["condition"])].append(row)
    models_checked = sorted({k[0] for k in groups})
    if models_checked != ["fp32"]:
        issues.append(f"unexpected models in GPU result: {models_checked}")
    expected_rows = len(models_checked) * len(manifest["conditions"]) * 610
    total_rows = sum(len(v) for v in groups.values())
    if total_rows != expected_rows:
        issues.append(f"per-query rows {total_rows} != {expected_rows}")

    summaries = {(s["model"], s["id"]): s for s in result["summary"]}
    if len(summaries) != len(models_checked) * len(manifest["conditions"]):
        issues.append("duplicate/missing summary keys")
    for (model, cid), rows in groups.items():
        s = summaries.get((model, cid))
        if s is None:
            issues.append(f"missing summary {model}/{cid}")
            continue
        if len(rows) != 610 or len({r["query_index"] for r in rows}) != 610:
            issues.append(f"row coverage {model}/{cid}")
        known = [r for r in rows if r["role"] == "known"]
        unknown = [r for r in rows if r["role"] == "unknown"]
        det = [r for r in rows if r["detected"] == "True"]
        top1 = sum(r["top1_correct"] == "True" for r in known)
        accepted = [r for r in det if float(r["score_top1"]) >= float(r["threshold"])]
        tar = sum(r["role"] == "known" and r["top1_correct"] == "True" for r in accepted)
        far = sum(r["role"] == "unknown" for r in accepted)
        kv = {
            "closed_set_top1_correct": top1, "tar_correct_accept": tar,
            "unknown_accept": far, "known_wrong_accept": sum(r["role"] == "known" and r["top1_correct"] == "False" for r in accepted),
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
            if not (close(s[f"{key}_wilson95"][0], lo) and close(s[f"{key}_wilson95"][1], hi)):
                issues.append(f"{model}/{cid}/{key} Wilson")
        # Per-event flags and threshold consistency, checked from saved raw fields.
        for r in rows:
            if r["detected"] == "False":
                if r["top1_correct"] != "False" or r["accepted"] != "False":
                    issues.append(f"missing-face not counted as failure {model}/{cid}")
            else:
                acc = float(r["score_top1"]) >= float(r["threshold"])
                if (r["accepted"] == "True") != acc:
                    issues.append(f"accepted flag {model}/{cid}")
                if (r["tar_event"] == "True") != (acc and r["role"] == "known" and r["top1_correct"] == "True"):
                    issues.append(f"tar event {model}/{cid}")
                if (r["far_event"] == "True") != (acc and r["role"] == "unknown"):
                    issues.append(f"far event {model}/{cid}")
            passed += 1
    # Deltas must equal condition minus clean in percentage points.
    for model in models_checked:
        clean = summaries[(model, "clean")]
        for s in [x for x in result["summary"] if x["model"] == model]:
            for metric in ("top1", "tar", "far"):
                key = {"top1": "closed_set_top1", "tar": "tar", "far": "far"}[metric]
                delta = (s[key] - clean[key]) * 100.0
                d = s["deltas_vs_clean"][metric]
                passed += 1
                if not close(d["delta_pp"], delta, 1e-8):
                    issues.append(f"delta mismatch {model}/{s['id']}/{metric}")
                if not d["bootstrap95_pp"][0] <= d["bootstrap95_pp"][1]:
                    issues.append(f"bootstrap interval order {model}/{s['id']}/{metric}")
    for model, expected in (("fp32", {"top1": 305, "tar": 303, "far": 16}),):
        got = result["baseline_check"][model]["got"]
        passed += 3
        if got != expected or not result["baseline_check"][model]["exact_match"]:
            issues.append(f"baseline {model}")
    audit = {
        "status": "PASS" if not issues else "FAIL", "checked_items": passed,
        "independent_issue_count": len(issues), "issues": issues[:50],
        "groups_checked": len(groups), "per_query_rows_checked": total_rows,
        "metrics_recomputed": ["closed_set_top1", "far", "tar", "detected_n", "TAR/FAR events", "Wilson", "delta vs clean", "clean baseline"],
        "note": "bootstrap intervals checked for ordering and point delta; draws are not re-seeded in this audit; GPU provider and clean anchors checked",
    }
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
