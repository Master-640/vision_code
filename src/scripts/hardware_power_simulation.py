"""A-track preregistered power/endurance constraint model for coin-cell glasses.

This is an arithmetic energy-budget and fresh-cell pulse-screen model, not a
measurement of GlassID hardware or a circuit/electrochemical simulation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_power_simulation_20261218"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_hardware_power_simulation_20261218.md"
SOURCES = OUT / "sources"

BATTERIES = {
    "CR2032": {"nominal_v": 3.0, "capacity_mah": 235.0},
    "CR2450": {"nominal_v": 3.0, "capacity_mah": 620.0},
}
TARGET_HOURS = (24, 1000)
DERATING = (1.0, 0.8, 0.6)
IDLE_MW = (0.0, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00)

FRAME_COUNTS = (1, 2)
CAMERA_MW = (46.0, 182.0)
BLE_MW = (10.0, 20.0)
PAYLOAD_BYTES = (50_000, 150_528)
BLE_BIT_RATE = 1.4e6
FRAME_RATE = 30.0

WAKE_REFERENCE_MW = 2.0
PEAK_VOC = 3.0
PEAK_VOC_LATE = 2.9
PEAK_R_OHM = 10.0
V_MIN = 2.0
PEAK_LOADS = (
    ("BLE_low", 10.0),
    ("BLE_high", 20.0),
    ("camera_FHD", 46.0),
    ("camera_12MP", 182.0),
    ("AR1_class_stress", 1000.0),
)
BREAK_EVEN_N = (1, 10, 100, 1000)
HEADROOM_N = (10, 100, 1000)


def battery_energy_j(capacity_mah: float, nominal_v: float) -> float:
    """mAh * V * 3600 s/h / 1000 mA/A."""
    return capacity_mah * nominal_v * 3.6


def average_power_budget_mw(energy_j: float, target_hours: float, phi: float = 1.0) -> float:
    return phi * energy_j / (3600.0 * target_hours) * 1000.0


def max_events_per_day(budget_mw: float, idle_mw: float, event_j: float) -> int:
    residual_w = (budget_mw - idle_mw) / 1000.0
    if residual_w <= 0.0:
        return 0
    return int(math.floor(residual_w * 86400.0 / event_j))


def break_even_event_energy_mj(
    budget_mw: float, events_per_day: float, idle_mw: float = 0.0
) -> float:
    """Largest energy per event that fits the daily budget for N events/day."""
    residual_mw = budget_mw - idle_mw
    if residual_mw <= 0.0:
        return 0.0
    return residual_mw * 86400.0 / events_per_day


def event_energy_j(
    n_frames: int, camera_mw: float, ble_mw: float, payload_bytes: int
) -> tuple[float, float, float]:
    camera_j = n_frames * (camera_mw / 1000.0) / FRAME_RATE
    tx_s = n_frames * payload_bytes * 8.0 / BLE_BIT_RATE
    ble_j = (ble_mw / 1000.0) * tx_s
    return camera_j + ble_j, camera_j, ble_j


def terminal_voltage_for_constant_power_mw(
    p_mw: float, voc_v: float = PEAK_VOC, r_ohm: float = PEAK_R_OHM
) -> float | None:
    discriminant = voc_v**2 - 4.0 * (p_mw / 1000.0) * r_ohm
    if discriminant < 0.0:
        return None
    return (voc_v + math.sqrt(discriminant)) / 2.0


def pmax_at_cutoff_mw(voc_v: float = PEAK_VOC, r_ohm: float = PEAK_R_OHM) -> float:
    return V_MIN * (voc_v - V_MIN) / r_ohm * 1000.0


def rmax_for_power_ohm(p_mw: float, voc_v: float = PEAK_VOC) -> float:
    return V_MIN * (voc_v - V_MIN) / (p_mw / 1000.0)


def predicted_periodic_runtime_s(
    energy_j: float, idle_mw: float, event_j: float, events_per_day: int
) -> float:
    """Exact time-to-stop for an event at each period boundary, then idle."""
    if events_per_day <= 0:
        return math.inf if idle_mw == 0 else energy_j / (idle_mw / 1000.0)
    period_s = 86400.0 / events_per_day
    idle_j = (idle_mw / 1000.0) * period_s
    cycle_j = event_j + idle_j
    if cycle_j <= 0:
        return math.inf
    q = int(math.floor(energy_j / cycle_j))
    rem = energy_j - q * cycle_j
    t = q * period_s
    if rem + 1e-12 < event_j:
        return t
    rem -= event_j
    if rem <= 0.0 or idle_mw <= 0.0:
        return t
    return t + rem / (idle_mw / 1000.0)


def simulate_periodic_runtime_s(
    energy_j: float, idle_mw: float, event_j: float, events_per_day: int
) -> float:
    """Event-driven check: consume event first, then idle; never allow negative energy."""
    if events_per_day <= 0:
        return math.inf if idle_mw == 0 else energy_j / (idle_mw / 1000.0)
    period_s = 86400.0 / events_per_day
    idle_per_period_j = (idle_mw / 1000.0) * period_s
    remaining = energy_j
    t = 0.0
    while remaining + 1e-12 >= event_j:
        remaining -= event_j
        if remaining <= 0.0:
            return t
        if idle_mw > 0.0:
            if remaining < idle_per_period_j:
                return t + remaining / (idle_mw / 1000.0)
            remaining -= idle_per_period_j
        t += period_s
    return t


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _iso_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def build_results(created: str) -> dict:
    energies = {
        name: battery_energy_j(spec["capacity_mah"], spec["nominal_v"])
        for name, spec in BATTERIES.items()
    }

    budget_rows: list[dict] = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget_rows.append({
                    "battery": name,
                    "target_hours": target,
                    "phi": phi,
                    "energy_j": energy,
                    "budget_mw": average_power_budget_mw(energy, target, phi),
                })

    event_rows: list[dict] = []
    for n_frames in FRAME_COUNTS:
        for camera in CAMERA_MW:
            for ble in BLE_MW:
                for payload in PAYLOAD_BYTES:
                    total, camera_j, ble_j = event_energy_j(n_frames, camera, ble, payload)
                    tx_s = n_frames * payload * 8.0 / BLE_BIT_RATE
                    event_rows.append({
                        "n_frames": n_frames,
                        "camera_mw": camera,
                        "ble_mw": ble,
                        "payload_bytes": payload,
                        "camera_energy_mj": camera_j * 1000.0,
                        "ble_time_s": tx_s,
                        "ble_energy_mj": ble_j * 1000.0,
                        "event_energy_mj": total * 1000.0,
                    })
    event_rows.sort(key=lambda row: (
        row["event_energy_mj"], row["n_frames"], row["camera_mw"],
        row["ble_mw"], row["payload_bytes"],
    ))
    event_min_row, event_max_row = event_rows[0], event_rows[-1]
    e_min = event_min_row["event_energy_mj"] / 1000.0
    e_max = event_max_row["event_energy_mj"] / 1000.0

    envelope_rows: list[dict] = []
    for name in BATTERIES:
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energies[name], target, phi)
                for idle in IDLE_MW:
                    for case, event in (("offload_min", e_min), ("offload_max", e_max)):
                        residual = max(0.0, budget - idle)
                        envelope_rows.append({
                            "battery": name,
                            "target_hours": target,
                            "phi": phi,
                            "idle_mw": idle,
                            "event_case": case,
                            "event_energy_mj": event * 1000.0,
                            "budget_mw": budget,
                            "available_for_events_mw": residual,
                            "max_events_per_day": max_events_per_day(budget, idle, event),
                        })

    break_even_rows: list[dict] = []
    for name in BATTERIES:
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energies[name], target, phi)
                for n_events in BREAK_EVEN_N:
                    break_even_rows.append({
                        "battery": name,
                        "target_hours": target,
                        "phi": phi,
                        "budget_mw": budget,
                        "events_per_day": n_events,
                        "allowed_event_energy_mj": break_even_event_energy_mj(
                            budget, float(n_events)
                        ),
                    })

    headroom_rows: list[dict] = []
    for name in BATTERIES:
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energies[name], target, phi)
                for case, event in (("offload_min", e_min), ("offload_max", e_max)):
                    for n_events in HEADROOM_N:
                        spare_mw = budget - n_events * event / 86400.0 * 1000.0
                        headroom_rows.append({
                            "battery": name,
                            "target_hours": target,
                            "phi": phi,
                            "event_case": case,
                            "events_per_day": n_events,
                            "event_energy_mj": event * 1000.0,
                            "budget_mw": budget,
                            "idle_headroom_mw": spare_mw,
                            "feasible_at_zero_idle": spare_mw >= 0.0,
                        })

    wake_rows: list[dict] = []
    for name in BATTERIES:
        for target in TARGET_HOURS:
            budget = average_power_budget_mw(energies[name], target, 1.0)
            wake_rows.append({
                "battery": name,
                "target_hours": target,
                "budget_mw_at_phi1": budget,
                "reference_wake_mw": WAKE_REFERENCE_MW,
                "wake_over_budget_ratio": WAKE_REFERENCE_MW / budget,
                "reference_exceeds_total_budget": WAKE_REFERENCE_MW > budget,
            })

    peak_rows: list[dict] = []
    for voc in (PEAK_VOC, PEAK_VOC_LATE):
        for load_name, p_mw in PEAK_LOADS:
            voltage = terminal_voltage_for_constant_power_mw(p_mw, voc, PEAK_R_OHM)
            within = voltage is not None and voltage >= V_MIN
            peak_rows.append({
                "battery": "CR2032",
                "voc_v": voc,
                "series_r_ohm": PEAK_R_OHM,
                "vmin_v": V_MIN,
                "load_name": load_name,
                "p_mw": p_mw,
                "discriminant_v2": voc**2 - 4.0 * (p_mw / 1000.0) * PEAK_R_OHM,
                "terminal_voltage_v": voltage,
                "within_vmin": within,
                "direct_supply_feasible": bool(within),
                "max_series_r_ohm": rmax_for_power_ohm(p_mw, voc),
                "pmax_at_cutoff_mw": pmax_at_cutoff_mw(voc, PEAK_R_OHM),
            })

    validation_cases = [
        {"battery": "CR2032", "idle_mw": 0.20, "event_j": 0.020, "events_per_day": 100},
        {"battery": "CR2450", "idle_mw": 0.50, "event_j": 0.010, "events_per_day": 20},
    ]
    simulations = []
    for case in validation_cases:
        energy = energies[case["battery"]]
        pred_s = predicted_periodic_runtime_s(
            energy, case["idle_mw"], case["event_j"], case["events_per_day"]
        )
        sim_s = simulate_periodic_runtime_s(
            energy, case["idle_mw"], case["event_j"], case["events_per_day"]
        )
        simulations.append({
            **case,
            "predicted_runtime_days": pred_s / 86400.0,
            "simulated_runtime_days": sim_s / 86400.0,
            "relative_error": abs(sim_s - pred_s) / pred_s,
        })

    def budget_lookup(name: str, target: int, phi: float) -> float:
        return average_power_budget_mw(energies[name], target, phi)

    def n_lookup(name: str, target: int, phi: float, idle: float, case: str) -> int:
        event = e_min if case == "offload_min" else e_max
        return max_events_per_day(budget_lookup(name, target, phi), idle, event)

    headline = {
        "battery_energy_j": energies,
        "average_power_budget_mw": {
            name: {str(target): budget_lookup(name, target, 1.0) for target in TARGET_HOURS}
            for name in BATTERIES
        },
        "phi1_budget_mw": {
            str(phi): {
                name: {str(target): budget_lookup(name, target, phi) for target in TARGET_HOURS}
                for name in BATTERIES
            }
            for phi in DERATING
        },
        "offload_event_energy_mj": {
            "min": event_min_row["event_energy_mj"],
            "max": event_max_row["event_energy_mj"],
            "min_case": event_min_row,
            "max_case": event_max_row,
        },
        "max_events_per_day_zero_idle_phi1": {
            name: {
                str(target): {
                    "offload_min": n_lookup(name, target, 1.0, 0.0, "offload_min"),
                    "offload_max": n_lookup(name, target, 1.0, 0.0, "offload_max"),
                }
                for target in TARGET_HOURS
            }
            for name in BATTERIES
        },
        "break_even_event_energy_mj_zero_idle_phi1": {
            name: {
                str(target): {
                    str(n): break_even_event_energy_mj(budget_lookup(name, target, 1.0), n)
                    for n in BREAK_EVEN_N
                }
                for target in TARGET_HOURS
            }
            for name in BATTERIES
        },
        "peak_screen_fresh_CR2032": {
            "pmax_at_cutoff_mw_voc3": pmax_at_cutoff_mw(PEAK_VOC, PEAK_R_OHM),
            "pmax_at_cutoff_mw_voc2p9": pmax_at_cutoff_mw(PEAK_VOC_LATE, PEAK_R_OHM),
            "loads": [
                {
                    "load_name": row["load_name"],
                    "p_mw": row["p_mw"],
                    "voc_v": row["voc_v"],
                    "terminal_voltage_v": row["terminal_voltage_v"],
                    "direct_supply_feasible": row["direct_supply_feasible"],
                    "max_series_r_ohm": row["max_series_r_ohm"],
                }
                for row in peak_rows if row["voc_v"] == PEAK_VOC
            ],
        },
        "always_on_reference_2mw": {
            name: {
                str(target): {
                    "budget_mw": budget_lookup(name, target, 1.0),
                    "ratio": WAKE_REFERENCE_MW / budget_lookup(name, target, 1.0),
                    "exceeds_budget": WAKE_REFERENCE_MW > budget_lookup(name, target, 1.0),
                }
                for target in TARGET_HOURS
            }
            for name in BATTERIES
        },
    }

    return {
        "status": "finished",
        "created": created,
        "finished": _iso_now(),
        "prereg": "docs/03_硬件与仿真/prereg_hardware_power_simulation_20261218.md",
        "prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy_used": False,
        },
        "inputs": {
            "batteries": BATTERIES,
            "target_hours": list(TARGET_HOURS),
            "derating_phi": list(DERATING),
            "idle_mw_grid": list(IDLE_MW),
            "frame_counts": list(FRAME_COUNTS),
            "camera_mw": list(CAMERA_MW),
            "ble_mw": list(BLE_MW),
            "payload_bytes": list(PAYLOAD_BYTES),
            "ble_bit_rate": BLE_BIT_RATE,
            "frame_rate": FRAME_RATE,
            "wake_reference_mw": WAKE_REFERENCE_MW,
            "peak_voc": [PEAK_VOC, PEAK_VOC_LATE],
            "peak_series_r_ohm": PEAK_R_OHM,
            "vmin_v": V_MIN,
            "break_even_n": list(BREAK_EVEN_N),
            "headroom_n": list(HEADROOM_N),
        },
        "headline": headline,
        "validation": {"periodic_runtime_cases": simulations},
        "limitations": [
            "不是实物测量；不是电化学、电路级、热或成像仿真。",
            "典型容量是21°C、指定低负载下的典型值，不是保证值；phi<1只是折减压力场景。",
            "峰值筛查只用CR2032新鲜起始IR约10Ω；IR随放电上升，模型未给出全寿命轨迹。",
            "BLE只计有效载荷的理想传输，忽略连接、重传、唤醒、主控和手机/云端能耗。",
            "AR1 Gen 1无公开实测推理功耗；1W只作平台级压力参照，不是AR1负载实测。",
            "屏幕、音频、镜头执行器、传感器、MCU、PMIC与转换损耗不在该能量账本内。",
        ],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not PREREG.exists():
        raise FileNotFoundError(PREREG)
    created = _iso_now()
    results = build_results(created)
    (OUT / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Rebuild table rows through the same pure functions used for results.json.
    energies = results["headline"]["battery_energy_j"]
    e_min = results["headline"]["offload_event_energy_mj"]["min"] / 1000.0
    e_max = results["headline"]["offload_event_energy_mj"]["max"] / 1000.0
    budget_rows = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget_rows.append({"battery": name, "target_hours": target, "phi": phi,
                                    "energy_j": energy,
                                    "budget_mw": average_power_budget_mw(energy, target, phi)})
    _write_csv(OUT / "budget_grid.csv", budget_rows)

    event_rows = []
    for n_frames in FRAME_COUNTS:
        for camera in CAMERA_MW:
            for ble in BLE_MW:
                for payload in PAYLOAD_BYTES:
                    total, camera_j, ble_j = event_energy_j(n_frames, camera, ble, payload)
                    event_rows.append({
                        "n_frames": n_frames, "camera_mw": camera, "ble_mw": ble,
                        "payload_bytes": payload, "camera_energy_mj": camera_j * 1000.0,
                        "ble_time_s": n_frames * payload * 8.0 / BLE_BIT_RATE,
                        "ble_energy_mj": ble_j * 1000.0, "event_energy_mj": total * 1000.0,
                    })
    _write_csv(OUT / "event_energy_combinations.csv", event_rows)

    envelope_rows = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energy, target, phi)
                for idle in IDLE_MW:
                    for case, event in (("offload_min", e_min), ("offload_max", e_max)):
                        envelope_rows.append({
                            "battery": name, "target_hours": target, "phi": phi, "idle_mw": idle,
                            "event_case": case, "event_energy_mj": event * 1000.0,
                            "budget_mw": budget,
                            "available_for_events_mw": max(0.0, budget - idle),
                            "max_events_per_day": max_events_per_day(budget, idle, event),
                        })
    _write_csv(OUT / "events_envelope.csv", envelope_rows)

    break_even_rows = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energy, target, phi)
                for n_events in BREAK_EVEN_N:
                    break_even_rows.append({
                        "battery": name, "target_hours": target, "phi": phi,
                        "budget_mw": budget,
                        "events_per_day": n_events,
                        "allowed_event_energy_mj": break_even_event_energy_mj(budget, n_events),
                    })
    _write_csv(OUT / "break_even_energy.csv", break_even_rows)

    headroom_rows = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            for phi in DERATING:
                budget = average_power_budget_mw(energy, target, phi)
                for case, event in (("offload_min", e_min), ("offload_max", e_max)):
                    for n_events in HEADROOM_N:
                        spare_mw = budget - n_events * event / 86400.0 * 1000.0
                        headroom_rows.append({
                            "battery": name, "target_hours": target, "phi": phi,
                            "event_case": case, "events_per_day": n_events,
                            "event_energy_mj": event * 1000.0, "budget_mw": budget,
                            "idle_headroom_mw": spare_mw,
                            "feasible_at_zero_idle": spare_mw >= 0.0,
                        })
    _write_csv(OUT / "idle_headroom.csv", headroom_rows)

    wake_rows = []
    for name, energy in energies.items():
        for target in TARGET_HOURS:
            budget = average_power_budget_mw(energy, target, 1.0)
            wake_rows.append({
                "battery": name, "target_hours": target, "budget_mw_at_phi1": budget,
                "reference_wake_mw": WAKE_REFERENCE_MW,
                "wake_over_budget_ratio": WAKE_REFERENCE_MW / budget,
                "reference_exceeds_total_budget": WAKE_REFERENCE_MW > budget,
            })
    _write_csv(OUT / "wake_thresholds.csv", wake_rows)

    peak_rows = []
    for voc in (PEAK_VOC, PEAK_VOC_LATE):
        for load_name, p_mw in PEAK_LOADS:
            v = terminal_voltage_for_constant_power_mw(p_mw, voc, PEAK_R_OHM)
            peak_rows.append({
                "battery": "CR2032", "voc_v": voc, "series_r_ohm": PEAK_R_OHM,
                "vmin_v": V_MIN, "load_name": load_name, "p_mw": p_mw,
                "terminal_voltage_v": "" if v is None else v,
                "within_vmin": v is not None and v >= V_MIN,
                "direct_supply_feasible": v is not None and v >= V_MIN,
                "max_series_r_ohm": rmax_for_power_ohm(p_mw, voc),
                "pmax_at_cutoff_mw": pmax_at_cutoff_mw(voc, PEAK_R_OHM),
            })
    _write_csv(OUT / "peak_checks.csv", peak_rows)

    print(json.dumps({
        "status": results["status"],
        "average_power_budget_mw": results["headline"]["average_power_budget_mw"],
        "offload_event_energy_mj": {
            key: results["headline"]["offload_event_energy_mj"][key] for key in ("min", "max")
        },
        "max_events_per_day_zero_idle_phi1":
            results["headline"]["max_events_per_day_zero_idle_phi1"],
        "simulation_validation":
            results["validation"]["periodic_runtime_cases"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
