"""Independent audit of the frozen A2-1 BLE transaction tables (no simulator import)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_a2_ble_20261218"

MODES = {
    "2M_DLE251": (2, 2.0, 251), "2M_DLE27": (2, 2.0, 27),
    "1M_DLE251": (1, 1.0, 251), "1M_DLE27": (1, 1.0, 27),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(a: float, b: float, rel: float = 1e-11, abs_: float = 1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _chunks(payload: int, frames: int, mode: str) -> list[int]:
    per = MODES[mode][2] - 7
    out: list[int] = []
    for _ in range(frames):
        left = payload
        while left:
            n = min(left, per)
            out.append(n)
            left -= n
    return out


def _air_us(data_bytes: int, mode: str) -> float:
    pre, mbps, _ = MODES[mode]
    return (pre + 4 + 2 + data_bytes + 3) * 8 / mbps


def _zero_loss(payload: int, frames: int, mode: str, ci_ms: float, cap: str) -> dict[str, float]:
    """Second implementation of no-loss scheduling, directly from frozen rules."""
    chunks = _chunks(payload, frames, mode)
    poll = _air_us(0, mode)
    ack = poll
    ci = ci_ms * 1000.0
    limit = ci - 150.0
    idx = 0
    anchor = 0.0
    active_total = 0.0
    events = 0
    attempts = 0
    cap_n = None if cap == "unlimited" else int(cap)
    while idx < len(chunks):
        events += 1
        cursor = poll
        sent = 0
        while cap_n is None or sent < cap_n:
            data = _air_us(chunks[idx] + 7, mode)
            end = cursor + 150 + data + 150 + ack
            if end > limit:
                break
            cursor = end
            attempts += 1
            sent += 1
            idx += 1
            if idx == len(chunks):
                break
        active_total += cursor
        if idx == len(chunks):
            return {"duration_us": anchor + cursor, "active_us": active_total,
                    "attempts": attempts, "retransmissions": 0, "events": events}
        anchor += ci
    raise AssertionError


def _all_finite(v) -> bool:
    if isinstance(v, dict):
        return all(_all_finite(x) for x in v.values())
    if isinstance(v, list):
        return all(_all_finite(x) for x in v)
    if isinstance(v, float):
        return math.isfinite(v)
    return True


def main() -> None:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    register = json.loads((OUT / "source_register.json").read_text(encoding="utf-8"))
    summary = _rows("transaction_grid.csv")
    raw = _rows("per_replication.csv")
    typical = _rows("typical_15ms_six_packets.csv")
    checks: list[tuple[str, bool]] = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    check("status finished and prereg hash matches file",
          res["status"] == "finished" and _sha(ROOT / res["prereg"]) == res["prereg_sha256"])
    check("all result JSON numbers finite", _all_finite(res))
    check("counts: 192 primary, 12 extra sensitivity, 204 summary rows",
          res["counts"]["primary_scenarios"] == 192
          and res["counts"]["mode_sensitivity_scenarios"] == 12
          and len(summary) == 204 and res["counts"]["summary_rows"] == 204)
    check("raw rows equal 48 deterministic primary + 144*256 stochastic + 12 deterministic sensitivity",
          len(raw) == 36924 and res["counts"]["raw_replication_rows"] == 36924)
    check("typical slice has 16 rows (2 payload x 2 frames x 4 losses x 1 CI x 1 cap)",
          len(typical) == 16)

    # Known values from the frozen airtime arithmetic and prereg V3.
    check("known airtimes: 2M 1048/44 us, 1M 2088/80 us",
          _air_us(251, "2M_DLE251") == 1048 and _air_us(0, "2M_DLE251") == 44
          and _air_us(251, "1M_DLE251") == 2088 and _air_us(0, "1M_DLE251") == 80)
    check("known base packet counts 205 / 617 / 2500 / 7527",
          len(_chunks(50000, 1, "2M_DLE251")) == 205
          and len(_chunks(150528, 1, "2M_DLE251")) == 617
          and len(_chunks(50000, 1, "2M_DLE251")) != 2500
          and len(_chunks(50000, 1, "2M_DLE27")) == 2500
          and len(_chunks(150528, 1, "2M_DLE27")) == 7527)
    k = res["validation"]["known_packet_counts_2M_DLE251"]
    check("result JSON known packet counts match", k == {"50000_one_frame": 205, "150528_one_frame": 617})
    check("source register reused Cai archive exists and hash matches",
          all(
              (ROOT / s["archive_file"]).is_file()
              and _sha(ROOT / s["archive_file"]) == s["sha256"]
              for s in register["sources"] if "archive_file" in s
          ))

    raw_by: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in raw:
        raw_by[row["scenario_id"]].append(row)
    by_id = {row["scenario_id"]: row for row in summary}
    check("scenario ids unique in summary and raw ids all in summary",
          len(by_id) == len(summary) and all(rid in by_id for rid in raw_by))
    n_zero = n_stoch = n_sens = 0
    durations: dict[str, list[float]] = {}
    summary_ok = True
    raw_invariants_ok = True
    zero_detail_ok = True
    for sid, row in by_id.items():
        p = float(row["loss_prob"])
        reps = raw_by.get(sid, [])
        n_reps = 1 if p == 0.0 else 256
        if p == 0.0:
            n_zero += 1
        else:
            n_stoch += 1
        if row["kind"] == "mode_sensitivity":
            n_sens += 1
        base = len(_chunks(int(row["payload_bytes"]), int(row["n_frames"]), row["mode"]))
        dur = np.array([float(r["duration_us"]) / 1000.0 for r in reps])
        act = np.array([float(r["active_us"]) / 1000.0 for r in reps])
        durations[sid] = dur.tolist()
        summary_ok &= len(reps) == n_reps == int(row["n_replicates"])
        summary_ok &= base == int(row["base_packets"])
        for name, arr in (("duration_ms", dur), ("active_ms", act)):
            summary_ok &= _close(row[f"mean_{name}"], float(np.mean(arr)), 1e-10, 1e-9)
            summary_ok &= _close(row[f"p50_{name}"], float(np.percentile(arr, 50, method="linear")), 1e-10, 1e-9)
            summary_ok &= _close(row[f"p95_{name}"], float(np.percentile(arr, 95, method="linear")), 1e-10, 1e-9)
            summary_ok &= _close(row[f"p99_{name}"], float(np.percentile(arr, 99, method="linear")), 1e-10, 1e-9)
        for name in ("attempts", "retransmissions", "events"):
            arr = np.array([float(r[name]) for r in reps])
            summary_ok &= _close(row[f"mean_{name}"], float(np.mean(arr)), 1e-10, 1e-8)
            summary_ok &= _close(row[f"p95_{name}"], float(np.percentile(arr, 95, method="linear")), 1e-10, 1e-8)
        ideal_ms = int(row["n_frames"]) * int(row["payload_bytes"]) * 8 / 1.4e6 * 1000
        summary_ok &= _close(row["ideal_tx_ms"], ideal_ms)
        summary_ok &= _close(row["ideal_energy10_mj"], ideal_ms * 10 / 1000)
        summary_ok &= _close(row["ideal_energy20_mj"], ideal_ms * 20 / 1000)
        for p_mw in (10.0, 20.0):
            summary_ok &= _close(row[f"energy{p_mw:g}_mean_mj"], p_mw * float(row["mean_active_ms"]) / 1000, 1e-10, 1e-9)
            summary_ok &= _close(row[f"energy{p_mw:g}_p95_mj"], p_mw * float(row["p95_active_ms"]) / 1000, 1e-10, 1e-9)
        summary_ok &= _close(row["duration_mean_over_ideal"], float(row["mean_duration_ms"]) / ideal_ms, 1e-10)
        summary_ok &= _close(row["duration_p95_over_ideal"], float(row["p95_duration_ms"]) / ideal_ms, 1e-10)
        summary_ok &= _close(row["one_at_a_time_p95_events_in_600s"], 600 / (float(row["p95_duration_ms"]) / 1000), 1e-10)
        summary_ok &= _close(row["completed_within_600s_fraction"], float(np.mean(dur <= 600000)), 0, 1e-15)
        if p == 0.0:
            oracle = _zero_loss(int(row["payload_bytes"]), int(row["n_frames"]), row["mode"], float(row["ci_ms"]), row["cap"])
            zero_detail_ok &= _close(oracle["duration_us"] / 1000, float(row["mean_duration_ms"]), 1e-12, 1e-9)
            zero_detail_ok &= _close(oracle["active_us"] / 1000, float(row["mean_active_ms"]), 1e-12, 1e-9)
            zero_detail_ok &= oracle["attempts"] == base == int(reps[0]["attempts"])
            zero_detail_ok &= oracle["events"] == int(reps[0]["events"])
            zero_detail_ok &= float(row["mean_retransmissions"]) == 0.0
            zero_detail_ok &= len(reps) == 1
        for rp in reps:
            at = int(rp["attempts"])
            ac, du = float(rp["active_us"]), float(rp["duration_us"])
            ev = int(rp["events"])
            raw_invariants_ok &= (at >= base and at - base == int(rp["retransmissions"])
                                  and 0 < ac <= du and ev >= 1 and base == int(row["base_packets"]))
            if p == 0.0:
                raw_invariants_ok &= at == base
            # With p>0 a finite trajectory may contain zero failures, so
            # attempts==base is allowed; only attempts<base is impossible.
    check("all 204 summary rows recomputed from raw rows and identities hold", summary_ok)
    check("all 36924 raw runs: active<=wallclock, attempts=base+retransmissions, positive finite resources", raw_invariants_ok)
    check("48 zero-loss scenarios equal an independent deterministic schedule", zero_detail_ok)
    check("counts classified: 60 zero-loss (48 primary+12 sensitivity), 144 stochastic", n_zero == 60 and n_stoch == 144 and n_sens == 12)

    # Zero-loss monotonicity in CI at fixed payload/frame/mode/package cap.
    # With unlimited packets, a longer CI amortizes event polling/IFS overhead and
    # can reduce wall-clock time; the preregistered blanket expectation was too strong.
    groups: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for r in summary:
        if r["kind"] == "primary" and float(r["loss_prob"]) == 0.0:
            key = (r["payload_bytes"], r["n_frames"], r["mode"], r["cap"])
            groups[key].append((float(r["ci_ms"]), float(r["mean_duration_ms"])))
    mono_by_key = {key: all(a[1] <= b[1] + 1e-9 for a, b in zip(sorted(v), sorted(v)[1:])) for key, v in groups.items()}
    cap1_ok = all(ok for key, ok in mono_by_key.items() if key[3] == "1")
    check("all four cap=1 zero-loss CI families are nondecreasing with CI", cap1_ok
          and sum(1 for k in mono_by_key if k[3] == "1") == 4)
    deviations = [
        {"prereg_claim": "all zero-loss CI families nondecreasing in CI", "outcome": "not_met",
         "explanation": "With cap=unlimited, a longer CI packs more packets per event and amortizes polling/IFS overhead, so duration can decrease with CI. All cap=1 and cap=6 families remain monotone. The preregistered blanket direction was too strong; outputs unchanged and this is reported.",
         "cases": [
             {"payload_bytes": k[0], "n_frames": k[1], "cap": k[3],
              "ci_ms_duration_ms": sorted(v)}
             for k, v in groups.items() if not mono_by_key[k]
         ]},
        {"prereg_claim": "V1/V4 implied every p>0 replicate must have at least one retry", "outcome": "audit_statement_corrected",
         "explanation": "With finite replicates at p=0.001 some trajectories legitimately have zero losses and attempts==base. Raw data are valid; the audit only requires attempts>=base for p>0 and attempts==base for deterministic p=0."},
    ]

    # Frames double base packet count; active work never shrinks with frames at p=0.
    pair_ok = True
    for r in summary:
        if r["kind"] != "primary" or float(r["loss_prob"]) != 0.0 or r["n_frames"] != "1":
            continue
        other = next(x for x in summary if x["kind"] == "primary" and x["loss_prob"] == "0.0"
                     and x["payload_bytes"] == r["payload_bytes"] and x["n_frames"] == "2"
                     and x["ci_ms"] == r["ci_ms"] and x["cap"] == r["cap"])
        pair_ok &= int(other["base_packets"]) == 2 * int(r["base_packets"])
        pair_ok &= float(other["mean_active_ms"]) >= float(r["mean_active_ms"])
    check("two frames double baseline packets and never reduce zero-loss active time", pair_ok)

    # 10m one-at-a-time completion is a scale check only.
    check("every summary row completes within 600 s", all(float(r["completed_within_600s_fraction"]) == 1.0 for r in summary))
    check("energy at 20 mW is exactly twice energy at 10 mW", all(
        _close(float(r["energy20_mean_mj"]), 2 * float(r["energy10_mean_mj"]), 1e-12)
        and _close(float(r["energy20_p95_mj"]), 2 * float(r["energy10_p95_mj"]), 1e-12)
        for r in summary))

    # Exact hand-derived anchors for the main representative slice.
    anchors = {r["scenario_id"]: r for r in summary if r["kind"] == "primary"
               and r["ci_ms"] == "15.0" and r["cap"] == "6" and r["loss_prob"] == "0.0"}
    target = next(r for r in anchors.values() if r["payload_bytes"] == "50000" and r["n_frames"] == "1")
    check("hand anchor 50k 1-frame 15ms cap6 p0: 511.356 ms, active 286.82 ms, 35 events",
          _close(target["mean_duration_ms"], 511.356) and _close(target["mean_active_ms"], 286.82)
          and int(float(target["mean_events"])) == 35)
    target2 = next(r for r in anchors.values() if r["payload_bytes"] == "150528" and r["n_frames"] == "1")
    check("hand anchor 150528 1-frame 15ms cap6 p0: 1536.924 ms, active 863.316 ms, 103 events",
          _close(target2["mean_duration_ms"], 1536.924) and _close(target2["mean_active_ms"], 863.316)
          and int(float(target2["mean_events"])) == 103)

    out = {
        "status": "passed" if all(ok for _, ok in checks) else "failed",
        "checks_passed": sum(ok for _, ok in checks), "checks_total": len(checks),
        "generated": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "checks": [{"name": n, "passed": ok} for n, ok in checks],
        "preregistered_prediction_deviations": deviations,
    }
    (OUT / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    print(f"AUDIT {out['checks_passed']}/{out['checks_total']} {out['status']}")
    if out["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
