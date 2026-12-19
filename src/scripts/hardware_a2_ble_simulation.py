"""A2-1: preregistered BLE LE transaction latency/energy constraint model.

This is a transparent link-layer abstraction over public specification timing,
not a phone RF measurement, a BLE conformance test, or a controller simulator.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_a2_ble_20261218"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_hardware_a2_ble_20261218.md"

SEED = 20261218
REPLICATES = 256
PAYLOADS = (50_000, 150_528)
FRAME_COUNTS = (1, 2)
CI_MS = (7.5, 15.0, 30.0, 60.0)
CAPS: tuple[int | str, ...] = (1, 6, "unlimited")
CAPPED = {1: 1, 6: 6}
LOSS_PROBS = (0.0, 0.001, 0.01, 0.05)
ACTIVE_MW = (10.0, 20.0)
T_IFS_US = 150.0
EVENT_GUARD_US = 150.0
IDEAL_BIT_RATE = 1.4e6

# preamble bytes, PHY Mbit/s, maximum LL payload octets. All data are unencrypted.
MODES = {
    "2M_DLE251": {"preamble": 2, "mbps": 2.0, "max_ll": 251},
    "2M_DLE27": {"preamble": 2, "mbps": 2.0, "max_ll": 27},
    "1M_DLE251": {"preamble": 1, "mbps": 1.0, "max_ll": 251},
    "1M_DLE27": {"preamble": 1, "mbps": 1.0, "max_ll": 27},
}
PRIMARY_MODE = "2M_DLE251"
ATT_L2CAP_OVERHEAD = 4 + 3  # L2CAP basic header + ATT notification opcode/handle


def app_per_packet(mode: str) -> int:
    return MODES[mode]["max_ll"] - ATT_L2CAP_OVERHEAD


def airtime_us(n_payload_bytes: int, mode: str) -> float:
    """LE uncoded PDU air time; includes preamble, AA, LL header and CRC."""
    spec = MODES[mode]
    total_bytes = spec["preamble"] + 4 + 2 + n_payload_bytes + 3
    return total_bytes * 8 / spec["mbps"]


def empty_airtime_us(mode: str) -> float:
    return airtime_us(0, mode)


def frame_chunks(payload_bytes: int, n_frames: int, mode: str) -> list[int]:
    """Application bytes per LL data PDU, with each frame framed separately."""
    chunk = app_per_packet(mode)
    out: list[int] = []
    for _ in range(n_frames):
        remaining = payload_bytes
        while remaining > 0:
            take = min(chunk, remaining)
            out.append(take)
            remaining -= take
    return out


def data_airtimes_us(chunks: list[int], mode: str) -> list[float]:
    return [airtime_us(n + ATT_L2CAP_OVERHEAD, mode) for n in chunks]


def simulate_transaction(
    chunks: list[int],
    mode: str,
    ci_ms: float,
    cap: int | str,
    p_loss: float,
    rng: np.random.Generator | None,
) -> dict[str, float | int]:
    """One connected transaction starting at a connection-event anchor.

    The Central sends an empty poll first. Each attempt is a Peripheral data PDU
    followed by T_IFS and one empty ACK/response PDU from the Central. A failed
    attempt is repeated; attempts, including retries, consume the cap/time budget.
    """
    ci_us = ci_ms * 1000.0
    poll_us = empty_airtime_us(mode)
    ack_us = poll_us
    times = data_airtimes_us(chunks, mode)
    packet_total = len(chunks)
    packet_idx = 0
    anchor_us = 0.0
    active_us = 0.0
    attempts = 0
    events = 0
    event_cap = None if cap == "unlimited" else int(cap)

    while packet_idx < packet_total:
        events += 1
        cursor = poll_us
        sent_this_event = 0
        while event_cap is None or sent_this_event < event_cap:
            candidate_end = cursor + T_IFS_US + times[packet_idx] + T_IFS_US + ack_us
            if candidate_end > ci_us - EVENT_GUARD_US:
                break
            cursor = candidate_end
            attempts += 1
            sent_this_event += 1
            success = True if p_loss == 0.0 else bool(rng is not None and rng.random() >= p_loss)
            if success:
                packet_idx += 1
                if packet_idx == packet_total:
                    break
        active_us += cursor
        if packet_idx == packet_total:
            return {
                "duration_us": anchor_us + cursor,
                "active_us": active_us,
                "attempts": attempts,
                "retransmissions": attempts - packet_total,
                "events": events,
            }
        anchor_us += ci_us
    raise AssertionError("transaction loop ended without completion")


def summary(values: list[float] | np.ndarray, name: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        f"mean_{name}": float(np.mean(arr)),
        f"p50_{name}": float(np.percentile(arr, 50, method="linear")),
        f"p95_{name}": float(np.percentile(arr, 95, method="linear")),
        f"p99_{name}": float(np.percentile(arr, 99, method="linear")),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _iso_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def primary_scenarios() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for payload in PAYLOADS:
        for n_frames in FRAME_COUNTS:
            for ci_ms in CI_MS:
                for cap in CAPS:
                    for loss in LOSS_PROBS:
                        out.append({
                            "scenario_index": len(out),
                            "scenario_id": f"ble_p{len(out):03d}",
                            "kind": "primary",
                            "payload_bytes": payload,
                            "n_frames": n_frames,
                            "mode": PRIMARY_MODE,
                            "ci_ms": ci_ms,
                            "cap": str(cap),
                            "loss_prob": loss,
                        })
    return out


def mode_sensitivity_scenarios(start_index: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for mode in MODES:
        if mode == PRIMARY_MODE:
            continue
        for payload in PAYLOADS:
            for n_frames in FRAME_COUNTS:
                out.append({
                    "scenario_index": start_index + len(out),
                    "scenario_id": f"ble_s{len(out):03d}",
                    "kind": "mode_sensitivity",
                    "payload_bytes": payload,
                    "n_frames": n_frames,
                    "mode": mode,
                    "ci_ms": 15.0,
                    "cap": "6",
                    "loss_prob": 0.0,
                })
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sources").mkdir(exist_ok=True)
    primary = primary_scenarios()
    sensitivity = mode_sensitivity_scenarios(len(primary))
    all_scenarios = primary + sensitivity
    summary_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []

    for sc in all_scenarios:
        chunks = frame_chunks(sc["payload_bytes"], sc["n_frames"], sc["mode"])
        base_packets = len(chunks)
        is_zero = sc["loss_prob"] == 0.0
        n_reps = 1 if is_zero else REPLICATES
        durations: list[float] = []
        actives: list[float] = []
        attempts_list: list[int] = []
        retrans_list: list[int] = []
        events_list: list[int] = []
        rng = np.random.default_rng([SEED, sc["scenario_index"]])
        for rep in range(n_reps):
            got = simulate_transaction(
                chunks, sc["mode"], sc["ci_ms"], sc["cap"], sc["loss_prob"],
                None if is_zero else rng,
            )
            durations.append(got["duration_us"])
            actives.append(got["active_us"])
            attempts_list.append(int(got["attempts"]))
            retrans_list.append(int(got["retransmissions"]))
            events_list.append(int(got["events"]))
            raw_rows.append({
                **{k: sc[k] for k in (
                    "scenario_id", "kind", "payload_bytes", "n_frames", "mode",
                    "ci_ms", "cap", "loss_prob", "scenario_index",
                )},
                "replicate": rep,
                "duration_us": got["duration_us"],
                "active_us": got["active_us"],
                "attempts": got["attempts"],
                "retransmissions": got["retransmissions"],
                "events": got["events"],
            })
        ideal_s = sc["n_frames"] * sc["payload_bytes"] * 8.0 / IDEAL_BIT_RATE
        row: dict[str, Any] = {
            **{k: sc[k] for k in (
                "scenario_id", "kind", "payload_bytes", "n_frames", "mode",
                "ci_ms", "cap", "loss_prob", "scenario_index",
            )},
            "n_replicates": n_reps,
            "base_packets": base_packets,
            "ideal_tx_ms": ideal_s * 1000.0,
            "ideal_energy10_mj": ideal_s * 10.0,
            "ideal_energy20_mj": ideal_s * 20.0,
            "completed_within_600s_fraction": float(np.mean(np.asarray(durations) <= 600e6)),
        }
        for name, values in (
            ("duration_ms", [v / 1000.0 for v in durations]),
            ("active_ms", [v / 1000.0 for v in actives]),
            ("attempts", attempts_list),
            ("retransmissions", retrans_list),
            ("events", events_list),
        ):
            row.update(summary(values, name))
        for p_mw in ACTIVE_MW:
            row[f"energy{p_mw:g}_mean_mj"] = p_mw * row["mean_active_ms"] / 1000.0
            row[f"energy{p_mw:g}_p95_mj"] = p_mw * row["p95_active_ms"] / 1000.0
        row["duration_mean_over_ideal"] = row["mean_duration_ms"] / row["ideal_tx_ms"]
        row["duration_p95_over_ideal"] = row["p95_duration_ms"] / row["ideal_tx_ms"]
        row["energy10_mean_over_ideal"] = row["energy10_mean_mj"] / row["ideal_energy10_mj"]
        row["one_at_a_time_p95_events_in_600s"] = 600.0 / (row["p95_duration_ms"] / 1000.0)
        summary_rows.append(row)
        print(
            sc["scenario_id"], sc["mode"], sc["payload_bytes"], sc["n_frames"],
            f"ci={sc['ci_ms']} cap={sc['cap']} p={sc['loss_prob']}",
            f"dur_mean={row['mean_duration_ms']:.3f}ms active_mean={row['mean_active_ms']:.3f}ms",
        )

    _write_csv(OUT / "transaction_grid.csv", summary_rows)
    _write_csv(OUT / "per_replication.csv", raw_rows)

    # A compact table for the conventional 15 ms / six-packet primary slice.
    typical = [
        r for r in summary_rows
        if r["kind"] == "primary" and r["ci_ms"] == 15.0 and r["cap"] == "6"
    ]
    _write_csv(OUT / "typical_15ms_six_packets.csv", typical)

    primary_rows = [r for r in summary_rows if r["kind"] == "primary"]
    zero_rows = [r for r in primary_rows if r["loss_prob"] == 0.0]
    p95_dur_max = max(zero_rows, key=lambda r: r["p95_duration_ms"])
    p95_dur_min = min(zero_rows, key=lambda r: r["p95_duration_ms"])
    # The optimistic no-overhead lower reference from the A-track, for scale only.
    ideal_rows = sorted(
        {r["ideal_tx_ms"] for r in primary_rows}
    )
    source_register = {
        "accessed": "2026-12-18",
        "note": "模型是公开规范与论文参数的约束抽象，不是手机或本项目蓝牙实测。",
        "sources": [
            {
                "id": "bluetooth_core_6_1_ll",
                "title": "Bluetooth Core Specification v6.1, Vol 6 Part B Link Layer Specification",
                "publisher": "Bluetooth SIG",
                "url": "https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-61/out/en/low-energy-controller/link-layer-specification.html",
                "tier": "b",
                "confidence": "高（规范条款）；模型实现属于本脚本的透明抽象",
                "facts": [
                    "LE uncoded 1M/2M PHYs, connection events, inter-frame spacing default 150 us",
                    "Data physical channel payload up to 251 octets; PDU header, preamble and CRC framing",
                    "connection interval range 7.5 ms to 4000 ms",
                ],
            },
            {
                "id": "bluetooth_core_6_1_att",
                "title": "Bluetooth Core Specification v6.1, Vol 3 Part F Attribute Protocol",
                "publisher": "Bluetooth SIG",
                "url": "https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-61/out/en/host/attribute-protocol--att-.html",
                "tier": "b",
                "confidence": "高（ATT notification opcode与handle）",
                "facts": ["ATT notification carries attribute opcode 1 octet and handle 2 octets; ATT value max is ATT_MTU-3"],
            },
            {
                "id": "cai_2026_supplement",
                "title": "Color When It Counts: Grayscale-Guided Online Triggering for Always-On Streaming Video Sensing (Supplementary Material)",
                "publisher": "Cai et al., CVPR 2026",
                "url": "https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cai_Color_When_It_CVPR_2026_supplemental.pdf",
                "reused_archive_from": "hardware_power_simulation_20261218",
                "archive_file": "outputs/hardware_power_simulation_20261218/sources/cai_2026_color_when_it_counts_supplement.pdf",
                "sha256": "093f6ef27a489b133f4837420ca8dd06316d17de638d76f4b69eac8be1d87779",
                "tier": "b",
                "confidence": "高（只限论文如此报告的本项目外参照，不是本项目实测）",
                "facts": [
                    "~50 KB grayscale frame, 224x224x3=150528-byte RGB frame as payload references",
                    "BLE-class radio active power ~10-20 mW; ideal ~1.4 Mbit/s LE 2M reference",
                ],
            },
        ],
    }
    (OUT / "source_register.json").write_text(json.dumps(source_register, ensure_ascii=False, indent=2), encoding="utf-8")

    res = {
        "status": "finished",
        "created": _iso_now(),
        "prereg": str(PREREG.relative_to(ROOT)).replace("\\", "/"),
        "prereg_sha256": _sha256(PREREG),
        "scope": "10 min usage window; per-transaction connected BLE abstraction; not hardware measurement",
        "constants": {
            "seed": SEED, "replicates_stochastic": REPLICATES,
            "payload_bytes": list(PAYLOADS), "frame_counts": list(FRAME_COUNTS),
            "ci_ms": list(CI_MS), "caps": [str(c) for c in CAPS],
            "loss_probs": list(LOSS_PROBS), "active_mw": list(ACTIVE_MW),
            "t_ifs_us": T_IFS_US, "event_guard_us": EVENT_GUARD_US,
            "ideal_bit_rate": IDEAL_BIT_RATE, "modes": MODES,
            "att_l2cap_overhead_bytes": ATT_L2CAP_OVERHEAD,
        },
        "counts": {
            "primary_scenarios": len(primary), "mode_sensitivity_scenarios": len(sensitivity),
            "summary_rows": len(summary_rows), "raw_replication_rows": len(raw_rows),
        },
        "headline": {
            "ideal_tx_ms_for_primary_payload_frames": ideal_rows,
            "primary_zero_loss_p95_duration_ms_min": p95_dur_min["p95_duration_ms"],
            "primary_zero_loss_p95_duration_ms_min_case": p95_dur_min["scenario_id"],
            "primary_zero_loss_p95_duration_ms_max": p95_dur_max["p95_duration_ms"],
            "primary_zero_loss_p95_duration_ms_max_case": p95_dur_max["scenario_id"],
            "all_primary_and_sensitivity_runs_completed_within_600s": all(
                r["completed_within_600s_fraction"] == 1.0 for r in summary_rows
            ),
        },
        "validation": {
            "schema": "checks are recomputed independently by audit_hardware_a2_ble_results.py",
            "known_packet_counts_2M_DLE251": {
                "50000_one_frame": len(frame_chunks(50_000, 1, "2M_DLE251")),
                "150528_one_frame": len(frame_chunks(150_528, 1, "2M_DLE251")),
            },
            "known_airtimes_us": {
                "2M_251_data": airtime_us(251, "2M_DLE251"),
                "2M_empty": empty_airtime_us("2M_DLE251"),
                "1M_251_data": airtime_us(251, "1M_DLE251"),
                "1M_empty": empty_airtime_us("1M_DLE251"),
            },
        },
        "files": [
            "transaction_grid.csv", "per_replication.csv", "typical_15ms_six_packets.csv",
            "source_register.json",
        ],
    }
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log = [
        f"created={res['created']}",
        f"prereg_sha256={res['prereg_sha256']}",
        f"primary_scenarios={len(primary)} sensitivity={len(sensitivity)} raw_rows={len(raw_rows)}",
        "status=finished",
        "NOTE: conditional model; not a phone/RF/hardware measurement",
    ]
    (OUT / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("WROTE", OUT, "rows", len(summary_rows), "raw", len(raw_rows))


if __name__ == "__main__":
    main()
