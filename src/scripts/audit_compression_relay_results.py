"""Independently recount compression-relay recognition metrics, intervals and paired deltas."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "compression_relay_20261219"
PREREG_SHA256 = "c4e5b081e76d6ce42b8135cf0479b195d7a3cb9cf42e8e3d08c0076d64142174"
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261219


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def wilson(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [centre - half, centre + half]


def dist_summary(values: list[float], prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        f"{prefix}_min": float(arr.min()), f"{prefix}_p05": float(np.quantile(arr, 0.05)),
        f"{prefix}_median": float(np.median(arr)), f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_p95": float(np.quantile(arr, 0.95)), f"{prefix}_max": float(arr.max()),
        f"{prefix}_sum": float(arr.sum()),
    }


def bootstrap_delta(rows: list[dict], clean_rows: list[dict], role: str, field: str,
                    rng: np.random.Generator) -> tuple[float, list[float]]:
    ids = sorted({r["identity"] for r in rows if r["role"] == role})
    idx = {name: i for i, name in enumerate(ids)}
    cond = np.zeros(len(ids), dtype=float)
    clean = np.zeros(len(ids), dtype=float)
    denom = np.zeros(len(ids), dtype=float)
    def value(raw: str) -> float:
        return 1.0 if raw == "True" else 0.0 if raw == "False" else float(raw)

    for r in rows:
        if r["role"] == role:
            cond[idx[r["identity"]]] += value(r[field])
            denom[idx[r["identity"]]] += 1.0
    for r in clean_rows:
        if r["role"] == role:
            clean[idx[r["identity"]]] += value(r[field])
    delta = float((cond.sum() - clean.sum()) / denom.sum() * 100.0)
    draws = rng.integers(0, len(ids), size=(BOOTSTRAPS, len(ids)))
    boot = (cond[draws].sum(axis=1) - clean[draws].sum(axis=1)) / denom[draws].sum(axis=1) * 100.0
    return delta, [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir
    issues: list[str] = []
    passed = 0

    def check(ok: bool, message: str) -> None:
        nonlocal passed
        passed += 1
        if not ok:
            issues.append(message)

    check(sha256_file(ROOT / "docs/03_硬件与仿真/prereg_compression_relay_20261219.md") == PREREG_SHA256, "prereg hash")
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    check(result.get("status") == "completed", "results status")
    check(result["prereg_sha256"] == PREREG_SHA256, "results prereg hash")
    check(result["dataset_manifest_sha256"] == sha256_file(out / "dataset.json"), "dataset manifest hash in results")
    data_audit = json.loads((out / "data_audit.json").read_text(encoding="utf-8"))
    check(data_audit.get("status") == "PASS", "data audit not PASS")
    check(data_audit.get("dataset_manifest_sha256") == sha256_file(out / "dataset.json"), "data audit manifest binding")
    check(result["protocol"]["model"] == "fp32" and result["protocol"]["tau"] == 0.275, "model threshold")
    check(result["protocol"]["queries"] == 610 and result["protocol"]["conditions"] == 10, "protocol counts")
    queries = manifest["queries"]
    cond_ids = ["clean"] + [c["id"] for c in manifest["conditions"]]
    check(cond_ids == ["clean", "png", "jpeg_q95", "jpeg_q85", "jpeg_q70", "jpeg_q50", "jpeg_q35", "jpeg_q20", "jpeg_q10", "jpeg_q05"], "condition order")
    summaries = {s["id"]: s for s in result["summary"]}
    check(len(summaries) == 10 and set(summaries) == set(cond_ids), "summary coverage")

    groups: dict[str, list[dict]] = defaultdict(list)
    with (out / "per_query.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups[row["condition"]].append(row)
    total_rows = sum(len(v) for v in groups.values())
    check(total_rows == 6100 and len(groups) == 10, "per-query coverage")
    for cid in cond_ids:
        s = summaries[cid]
        rows = sorted(groups[cid], key=lambda r: int(r["query_index"]))
        check(len(rows) == 610 and [int(r["query_index"]) for r in rows] == list(range(610)), f"{cid}: query order")
        for qi, r in enumerate(rows):
            q = queries[qi]
            check(r["identity"] == q["identity"] and r["role"] == q["role"] and r["frame"] == str(q["frame"])
                  and r["source"] == q["source"], f"{cid}/{qi}: query identity")
            check(float(r["threshold"]) == 0.275, f"{cid}/{qi}: threshold")
            det = r["detected"] == "True"
            check(r["detected"] in ("True", "False"), f"{cid}/{qi}: detected flag")
            if not det:
                check(r["detection_score"] == "" and r["score_top1"] == "" and r["top1"] == "", f"{cid}/{qi}: missing fields on failed detection")
                check(r["accepted"] == "False" and r["top1_correct"] == "False"
                      and r["tar_event"] == "False" and r["far_event"] == "False", f"{cid}/{qi}: missing-face event")
                continue
            check(r["detection_score"] != "" and r["score_top1"] != "", f"{cid}/{qi}: detected without scores")
            correct = r["top1"] == q["identity"]
            check((r["top1_correct"] == "True") == (q["role"] == "known" and correct), f"{cid}/{qi}: top1 flag")
            accepted = float(r["score_top1"]) >= 0.275
            check((r["accepted"] == "True") == accepted, f"{cid}/{qi}: accepted flag")
            check((r["tar_event"] == "True") == (accepted and q["role"] == "known" and correct), f"{cid}/{qi}: TAR event")
            check((r["far_event"] == "True") == (accepted and q["role"] == "unknown"), f"{cid}/{qi}: FAR event")

        known = [r for r in rows if r["role"] == "known"]
        unknown = [r for r in rows if r["role"] == "unknown"]
        det = [r for r in rows if r["detected"] == "True"]
        accepted = [r for r in det if float(r["score_top1"]) >= 0.275]
        top1 = sum(r["top1_correct"] == "True" for r in known)
        tar = sum(r["role"] == "known" and r["top1_correct"] == "True" for r in accepted)
        far = sum(r["role"] == "unknown" for r in accepted)
        kv = {
            "known_n": len(known), "unknown_n": len(unknown), "total_n": len(rows),
            "detected_n": len(det), "known_detected_n": sum(r["role"] == "known" for r in det),
            "unknown_detected_n": sum(r["role"] == "unknown" for r in det),
            "closed_set_top1_correct": top1, "tar_correct_accept": tar, "unknown_accept": far,
            "known_wrong_accept": sum(r["role"] == "known" and r["top1_correct"] == "False" for r in accepted),
        }
        for key, value in kv.items():
            check(int(s[key]) == int(value), f"{cid}/{key}: summary != recomputed")
        for key, k, n in (("closed_set_top1", top1, len(known)), ("tar", tar, len(known)), ("far", far, len(unknown))):
            check(close(s[key], k / n), f"{cid}/{key}: rate")
            lo, hi = wilson(k, n)
            check(close(s[f"{key}_wilson95"][0], lo) and close(s[f"{key}_wilson95"][1], hi), f"{cid}/{key}: Wilson")
        scores_known = np.array([float(r["score_top1"]) for r in known if r["detected"] == "True"])
        scores_unknown = np.array([float(r["score_top1"]) for r in unknown if r["detected"] == "True"])
        check(close(s["known_score_median"], float(np.median(scores_known))), f"{cid}: known score median")
        check(close(s["known_score_p05"], float(np.quantile(scores_known, 0.05))), f"{cid}: known score P05")
        check(close(s["unknown_score_median"], float(np.median(scores_unknown))), f"{cid}: unknown score median")
        check(close(s["acceptance_coverage"], len(accepted) / len(rows)), f"{cid}: coverage")
        expected_precision = tar / len(accepted) if accepted else None
        check((s["precision"] is None and expected_precision is None)
              or (s["precision"] is not None and expected_precision is not None
                  and close(s["precision"], expected_precision)), f"{cid}: precision")

        clean = groups["clean"]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        for metric, (role, field) in {"top1": ("known", "top1_correct"), "tar": ("known", "tar_event"), "far": ("unknown", "far_event")}.items():
            d = s["deltas_vs_clean"][metric]
            delta, boot = bootstrap_delta(rows, clean, role, field, rng)
            check(close(d["delta_pp"], delta, 1e-8), f"{cid}/{metric}: delta point")
            check(close(d["bootstrap95_pp"][0], boot[0], 1e-6) and close(d["bootstrap95_pp"][1], boot[1], 1e-6), f"{cid}/{metric}: bootstrap")

    baseline = result["baseline_check"]
    expected = {"top1": 305, "tar": 303, "far": 16, "detected_n": 610}
    for cid in ("clean", "png"):
        s = summaries[cid]
        got = {"top1": s["closed_set_top1_correct"], "tar": s["tar_correct_accept"],
               "far": s["unknown_accept"], "detected_n": s["detected_n"]}
        check(got == expected and baseline[cid]["got"] == expected and baseline[cid]["exact_match"] is True, f"{cid}: baseline anchor")
    for clean_row, png_row in zip(sorted(groups["clean"], key=lambda r: int(r["query_index"])),
                                    sorted(groups["png"], key=lambda r: int(r["query_index"]))):
        same = clean_row["detected"] == png_row["detected"] and clean_row["top1"] == png_row["top1"]
        if clean_row["detected"] == "True":
            same = same and all(close(clean_row[k], png_row[k], 1e-7) for k in ("detection_score", "score_top1", "score_top2", "margin"))
            same = same and all(clean_row[k] == png_row[k] for k in ("accepted", "top1_correct", "tar_event", "far_event"))
        check(same, f"PNG not same outcome as clean at query {clean_row['query_index']}")

    with (out / "payloads.csv").open(newline="", encoding="utf-8") as handle:
        payload_rows = list(csv.DictReader(handle))
    payload_by_cond: dict[str, list[dict]] = defaultdict(list)
    for row in payload_rows:
        payload_by_cond[row["condition"]].append(row)
    png_bytes = [int(r["payload_bytes"]) for r in payload_by_cond["png"]]
    for cid in cond_ids[1:]:
        s = summaries[cid]
        rows = payload_by_cond[cid]
        values = [float(r["payload_bytes"]) for r in rows]
        for key, value in dist_summary(values, "payload_bytes").items():
            check(close(s[key], value, 1e-8), f"{cid}/{key}")
        ble_ms = [float(r["ble_duration_us"]) / 1000.0 for r in rows]
        for key, value in dist_summary(ble_ms, "ble_duration_ms").items():
            check(close(s[key], value, 1e-8), f"{cid}/{key}")
        rtts = [float(r["http_round_trip_ms"]) for r in rows]
        for key, value in dist_summary(rtts, "http_round_trip_ms").items():
            check(close(s[key], value, 1e-8), f"{cid}/{key}")
        ratio = float(np.median([float(r["payload_bytes"]) / png_bytes[i] for i, r in enumerate(rows)]))
        check(close(s["payload_ratio_to_png_median"], ratio, 1e-9), f"{cid}: ratio to PNG")

    audit = {
        "status": "PASS" if not issues else "FAIL", "checked_items": passed,
        "independent_issue_count": len(issues), "issues": issues[:50],
        "groups_checked": len(groups), "per_query_rows_checked": total_rows,
        "metrics_recomputed": ["closed_set_top1", "tar", "far", "detected_n", "TAR/FAR events", "Wilson",
                               "paired identity-cluster bootstrap deltas (redrawn)", "payload and BLE distribution statistics",
                               "clean and PNG baseline", "per-query flags and scores"],
        "note": "bootstrap replicates were independently re-seeded and redrawn from per-query rows",
    }
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("status", "checked_items", "independent_issue_count", "issues",
                                             "groups_checked", "per_query_rows_checked")}, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
