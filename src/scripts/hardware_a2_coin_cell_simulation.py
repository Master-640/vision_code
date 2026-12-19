"""A2-2: CR2032 handbook-curve pulse/buffer feasibility model for a 600 s window.

The cell model is a preregistered quasi-static series-resistance interpolation of
Energizer's typical handbook pulse curves. It is not an electrochemical model,
a device measurement, or a validated 1 W coin-cell power-supply design.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_a2_coin_cell_20261218"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_hardware_a2_coin_cell_20261218.md"
RENDER = OUT / "sources" / "energizer_handbook_p4_180dpi.png"
RENDER_SHA256 = "e1310969f24aa696791e2242bbd7c806a557b864a57c24f6b7fb1b2f13e0c217"
BLE_OUT = ROOT / "outputs" / "hardware_a2_ble_20261218"

Q_GRID = np.arange(0, 206, dtype=float)
Q_MAX = 205.0
V_CUTOFF = 2.0
DT_S = 0.1
WINDOW_S = 600.0
DELTA_V = 1.6 / (1710.0 - 1167.5)
DELTA_R = 80.0 / (1710.0 - 1167.5)
BANDS = ("lower", "nominal", "upper")
DIRECT_LOADS_MW = (10.0, 20.0, 46.0, 182.0, 1000.0)
ETAS = (1.0, 0.8, 0.6)
EVENT_RATES_PER_MIN = (1, 6, 30, 60)
WORKLOADS = ("mean", "p95")
RAIL_WINDOWS = (("3v3_to_3v0", 3.3, 3.0), ("3v3_to_2v8", 3.3, 2.8), ("5v0_to_4v5", 5.0, 4.5))
PULSE_CASES = (
    ("camera_FHD_1frame", 46.0, 1000.0 / 30.0),
    ("camera_12MP_1frame", 182.0, 1000.0 / 30.0),
    ("AR1class_stress_10ms", 1000.0, 10.0),
    ("AR1class_stress_100ms", 1000.0, 100.0),
    ("AR1class_stress_1s", 1000.0, 1000.0),
)
OFFLOAD_CASES = {
    "low": {"payload_bytes": 50_000, "n_frames": 1, "camera_mw": 46.0, "ble_mw": 10.0},
    "high": {"payload_bytes": 150_528, "n_frames": 2, "camera_mw": 182.0, "ble_mw": 20.0},
}


def _iso_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cal_x(capacity_mah: float) -> float:
    return 142.6 + capacity_mah * (739.5 - 142.6) / 250.0


def _cal_cap(x: float) -> float:
    return (x - 142.6) * 250.0 / (739.5 - 142.6)


def _cal_voltage(y: float) -> float:
    return 3.2 - (y - 1167.5) * 1.6 / (1710.0 - 1167.5)


def _cal_ir(y: float) -> float:
    return (1710.0 - y) * 80.0 / (1710.0 - 1167.5)


def extract_curves(image_path: Path) -> tuple[dict[int, dict[str, float | None]], dict[str, np.ndarray]]:
    """Read the pure-colour curve centres from the frozen handbook raster."""
    arr = np.asarray(Image.open(image_path).convert("RGB"))
    if arr.shape[:2] != (1980, 1530):
        raise ValueError(f"unexpected render shape {arr.shape}")
    xs = np.arange(144, 645)
    black = np.all(arr == np.array([0, 0, 0]), axis=2)
    cyan = np.all(arr == np.array([0, 176, 240]), axis=2)
    blue = np.all(arr == np.array([0, 0, 255]), axis=2)
    grid_cols = {262, 381, 501, 620}

    raw: dict[int, dict[str, float | None]] = {}
    for x in xs:
        row: dict[str, float | None] = {"capacity_mah": _cal_cap(float(x))}
        if all(abs(int(x) - g) > 2 for g in grid_cols):
            ys = np.where(black[:, x])[0]
            ys = ys[(ys > 1160) & (ys < 1715)]
            row["ocv_v"] = _cal_voltage(float(np.median(ys))) if len(ys) else None
        else:
            row["ocv_v"] = None
        for name, mask, conv in (
            ("ir_ohm", cyan, _cal_ir),
            ("ccv_v", blue, _cal_voltage),
        ):
            ys = np.where(mask[:, x])[0]
            ys = ys[(ys > 1160) & (ys < 1715)]
            row[name] = conv(float(np.median(ys))) if len(ys) else None
        raw[int(x)] = row

    filled: dict[str, np.ndarray] = {}
    for name in ("ocv_v", "ir_ohm", "ccv_v"):
        vals = np.array([
            np.nan if raw[int(x)][name] is None else float(raw[int(x)][name])
            for x in xs
        ])
        ok = np.isfinite(vals)
        filled[name] = np.interp(xs, xs[ok], vals[ok])
    return raw, filled


def resample_curves(raw: dict[int, dict[str, float | None]], filled: dict[str, np.ndarray]) -> tuple[list[dict[str, float]], list[dict[str, Any]]]:
    xs = np.arange(144, 645, dtype=float)
    caps_x = _cal_cap(xs)
    ocv = np.interp(Q_GRID, caps_x, filled["ocv_v"])
    ir = np.interp(Q_GRID, caps_x, filled["ir_ohm"])
    ccv = np.interp(Q_GRID, caps_x, filled["ccv_v"])
    pred = ocv * 75.0 / (75.0 + ir)
    residual = pred - ccv
    rows: list[dict[str, float]] = []
    for i, q in enumerate(Q_GRID):
        rows.append({
            "q_mah": float(q),
            "ocv_v": float(ocv[i]),
            "ir_ohm": float(ir[i]),
            "ocv_lower_v": float(ocv[i] - DELTA_V),
            "ocv_upper_v": float(ocv[i] + DELTA_V),
            "ir_lower_ohm": float(max(ir[i] - DELTA_R, 1e-9)),
            "ir_upper_ohm": float(ir[i] + DELTA_R),
            "ccv_reported_v": float(ccv[i]),
            "ccv_predicted_75ohm_v": float(pred[i]),
            "ccv_residual_v": float(residual[i]),
        })
    raw_rows: list[dict[str, Any]] = []
    for x in sorted(raw):
        r = raw[x]
        raw_rows.append({
            "pixel_x": x,
            "capacity_mah": r["capacity_mah"],
            "ocv_v_raw": "" if r["ocv_v"] is None else r["ocv_v"],
            "ir_ohm_raw": "" if r["ir_ohm"] is None else r["ir_ohm"],
            "ccv_v_raw": "" if r["ccv_v"] is None else r["ccv_v"],
        })
    return rows, raw_rows


def make_curve_getter(rows: list[dict[str, float]]):
    q = np.array([r["q_mah"] for r in rows])
    ocv = np.array([r["ocv_v"] for r in rows])
    ir = np.array([r["ir_ohm"] for r in rows])

    def get(q_mah: float, band: str = "nominal") -> tuple[float, float]:
        v = float(np.interp(q_mah, q, ocv))
        r = float(np.interp(q_mah, q, ir))
        if band == "lower":
            v -= DELTA_V
            r += DELTA_R
        elif band == "upper":
            v += DELTA_V
            r -= DELTA_R
        elif band != "nominal":
            raise ValueError(band)
        return v, r

    return get


def terminal_voltage(p_mw: float, ocv: float, ir: float) -> float | None:
    p_w = p_mw / 1000.0
    disc = ocv * ocv - 4.0 * p_w * ir
    if disc < 0.0:
        return None
    return (ocv + math.sqrt(disc)) / 2.0


def pmax_mw(ocv: float, ir: float, v_min: float = V_CUTOFF) -> float:
    return max(0.0, v_min * (ocv - v_min) / ir * 1000.0)


def simulate_constant_600(
    p_mw: float, getter, band: str = "nominal", want_trace: bool = False
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Time-domain constant-power discharge for at most 600 s."""
    q = 0.0
    trace: list[dict[str, float]] = []
    steps = round(WINDOW_S / DT_S)
    for step in range(steps):
        ocv, ir = getter(q, band)
        v = terminal_voltage(p_mw, ocv, ir)
        if v is None or v < V_CUTOFF:
            reason = "discriminant_negative" if v is None else "below_2v"
            return {
                "survived_600s": False, "stop_reason": reason,
                "time_to_stop_s": step * DT_S, "q_end_mah": q,
                "v_end_v": None if v is None else v,
                "load_energy_j": p_mw / 1000.0 * step * DT_S,
            }, trace
        q_new = q + 1000.0 * (p_mw / 1000.0) / v * DT_S / 3600.0
        if want_trace:
            trace.append({
                "time_s": step * DT_S, "q_mah": q, "v_terminal_v": v,
                "cell_power_mw": p_mw, "load_energy_j": p_mw / 1000.0 * step * DT_S,
            })
        if q_new > Q_MAX:
            return {
                "survived_600s": False, "stop_reason": "model_support_exhausted",
                "time_to_stop_s": (step + 1) * DT_S, "q_end_mah": q_new,
                "v_end_v": v, "load_energy_j": p_mw / 1000.0 * (step + 1) * DT_S,
            }, trace
        q = q_new
        ocv2, ir2 = getter(q, band)
        v2 = terminal_voltage(p_mw, ocv2, ir2)
        if v2 is None or v2 < V_CUTOFF:
            return {
                "survived_600s": False,
                "stop_reason": "discriminant_negative" if v2 is None else "below_2v",
                "time_to_stop_s": (step + 1) * DT_S, "q_end_mah": q,
                "v_end_v": v2,
                "load_energy_j": p_mw / 1000.0 * (step + 1) * DT_S,
            }, trace
    ocv, ir = getter(q, band)
    v_end = terminal_voltage(p_mw, ocv, ir)
    return {
        "survived_600s": True, "stop_reason": "survived_600s",
        "time_to_stop_s": WINDOW_S, "q_end_mah": q, "v_end_v": v_end,
        "load_energy_j": p_mw / 1000.0 * WINDOW_S,
    }, trace


def ble_reference_rows() -> dict[tuple[str, str], dict[str, float]]:
    path = BLE_OUT / "transaction_grid.csv"
    if not path.is_file():
        raise FileNotFoundError(f"run BLE simulation first: {path}")
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    wanted: dict[tuple[str, str], dict[str, float]] = {}
    for case_name, spec in OFFLOAD_CASES.items():
        matches = [
            r for r in rows
            if r["kind"] == "primary" and r["mode"] == "2M_DLE251"
            and int(r["payload_bytes"]) == spec["payload_bytes"]
            and int(r["n_frames"]) == spec["n_frames"]
            and float(r["ci_ms"]) == 15.0 and r["cap"] == "6"
            and float(r["loss_prob"]) == 0.01
        ]
        if len(matches) != 1:
            raise ValueError(f"BLE reference row not unique for {case_name}: {len(matches)}")
        row = matches[0]
        for key in ("mean_active_ms", "p95_active_ms"):
            val = float(row[key])
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"invalid BLE reference {case_name}.{key}={val}")
        wanted[(case_name, "mean")] = {
            "active_ms": float(row["mean_active_ms"]),
            "scenario_id": row["scenario_id"],
        }
        wanted[(case_name, "p95")] = {
            "active_ms": float(row["p95_active_ms"]),
            "scenario_id": row["scenario_id"],
        }
    return wanted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not RENDER.is_file():
        raise FileNotFoundError(RENDER)
    if _sha256(RENDER) != RENDER_SHA256:
        raise ValueError("rendered handbook raster hash differs from frozen hash")
    raw_cols, filled = extract_curves(RENDER)
    curve_rows, raw_rows = resample_curves(raw_cols, filled)
    _write_csv(OUT / "digitized_cr2032_columns.csv", raw_rows)
    _write_csv(OUT / "digitized_cr2032_curves.csv", curve_rows)
    getter = make_curve_getter(curve_rows)

    # 1) Direct-supply envelope over the digitized discharge coordinate.
    envelope: list[dict[str, Any]] = []
    for q in range(0, 206, 5):
        ocv, ir = getter(float(q), "nominal")
        row: dict[str, Any] = {
            "q_mah": q, "ocv_v": ocv, "ir_ohm": ir,
            "pmax_nominal_mw": pmax_mw(ocv, ir),
            "pmax_lower_band_mw": pmax_mw(ocv - DELTA_V, ir + DELTA_R),
            "pmax_upper_band_mw": pmax_mw(ocv + DELTA_V, max(1e-9, ir - DELTA_R)),
        }
        for p in DIRECT_LOADS_MW:
            v = terminal_voltage(p, ocv, ir)
            row[f"v_{p:g}mw"] = "" if v is None else v
            row[f"feasible_{p:g}mw"] = bool(v is not None and v >= V_CUTOFF)
        envelope.append(row)
    _write_csv(OUT / "direct_envelope.csv", envelope)

    limits: list[dict[str, Any]] = []
    for band in BANDS:
        for p in DIRECT_LOADS_MW:
            first: int | None = None
            for q in range(1, 206):
                ocv, ir = getter(float(q), band)
                v = terminal_voltage(p, ocv, ir)
                if v is None or v < V_CUTOFF:
                    first = q
                    break
            limits.append({
                "load_mw": p, "band": band,
                "first_infeasible_q_mAh": "" if first is None else first,
                "supported_through_q_mAh": 205,
            })
    _write_csv(OUT / "direct_limits.csv", limits)

    direct600: list[dict[str, Any]] = []
    nominal_direct: dict[float, dict[str, Any]] = {}
    for p in DIRECT_LOADS_MW:
        for band in BANDS:
            got, _ = simulate_constant_600(p, getter, band)
            row = {"load_mw": p, "band": band, **got}
            direct600.append(row)
            if band == "nominal":
                nominal_direct[p] = got
    _write_csv(OUT / "direct_600s.csv", direct600)

    # 2) Single-pulse load energy, illustrative capacitor and ESR scale.
    pulse_rows: list[dict[str, Any]] = []
    for name, p_mw, dur_ms in PULSE_CASES:
        e_mj = p_mw * dur_ms / 1000.0
        row = {"pulse_case": name, "power_mw": p_mw, "duration_ms": dur_ms, "load_energy_mj": e_mj}
        for eta in ETAS:
            row[f"battery_draw_eta{eta:g}_mj"] = e_mj / eta
        for wname, vhi, vlo in RAIL_WINDOWS:
            c_mf = 1000.0 * 2.0 * (e_mj / 1000.0) / (vhi * vhi - vlo * vlo)
            row[f"capacitance_mF_{wname}"] = c_mf
            row[f"esr_ref_ohm_{wname}_5pct"] = 0.05 * vhi * vhi / (p_mw / 1000.0)
        pulse_rows.append(row)
    _write_csv(OUT / "pulse_buffer_requirements.csv", pulse_rows)

    # 3) 600 s off-load phone-relay sessions using the BLE transaction results.
    ble = ble_reference_rows()
    sessions: list[dict[str, Any]] = []
    chosen_trace: list[dict[str, float]] | None = None
    for case_name, spec in OFFLOAD_CASES.items():
        for workload in WORKLOADS:
            active_ms = ble[(case_name, workload)]["active_ms"]
            camera_mj = spec["n_frames"] * spec["camera_mw"] / 30.0
            ble_mj = spec["ble_mw"] * active_ms / 1000.0
            event_mj = camera_mj + ble_mj
            for rate in EVENT_RATES_PER_MIN:
                for eta in ETAS:
                    battery_mw = rate * event_mj / (60.0 * eta)
                    got, _ = simulate_constant_600(battery_mw, getter, "nominal")
                    period_s = 60.0 / rate
                    n_events = rate * 10
                    capacity_mj = event_mj
                    buf = capacity_mj
                    min_buf = buf
                    min_q = 0.0
                    q = 0.0
                    ok_buffer = True
                    trace: list[dict[str, float]] = []
                    if chosen_trace is None and case_name == "high" and workload == "p95" and rate == 30 and eta == 0.8:
                        chosen_trace = trace
                    steps = round(WINDOW_S / DT_S)
                    for step in range(steps):
                        t = step * DT_S
                        # Events at k*T, k=0..n_events-1; compare with a tiny tolerance.
                        nearest = round(t / period_s)
                        if abs(t - nearest * period_s) < 1e-9 and nearest < n_events:
                            buf -= capacity_mj
                            min_buf = min(min_buf, buf)
                        if buf < -1e-8:
                            ok_buffer = False
                        buf = min(capacity_mj, buf + eta * battery_mw * DT_S)
                        # q bookkeeping follows the same battery power and voltage model.
                        ocv, ir = getter(q)
                        v = terminal_voltage(battery_mw, ocv, ir)
                        if v is not None and v >= V_CUTOFF:
                            q += 1000.0 * (battery_mw / 1000.0) / v * DT_S / 3600.0
                        else:
                            # got already fails; keep q finite for the trace/table
                            pass
                        min_q = q
                        if trace is not None and step < 6000:
                            trace.append({
                                "time_s": t, "buffer_energy_mJ": buf,
                                "battery_power_mW": battery_mw,
                                "q_mah": q, "v_cell_v": float(v) if v is not None else float("nan"),
                                "event": bool(abs(t - nearest * period_s) < 1e-9 and nearest < n_events),
                                "event_case": case_name, "workload": workload,
                                "rate_per_min": rate, "eta": eta,
                            })
                    row = {
                        "event_case": case_name, "workload": workload,
                        "events_per_min": rate, "events_in_600s": n_events,
                        "eta": eta, "ble_active_ms": active_ms,
                        "ble_scenario_id": ble[(case_name, workload)]["scenario_id"],
                        "camera_energy_mj": camera_mj, "ble_energy_mj": ble_mj,
                        "event_energy_mj": event_mj,
                        "battery_power_mw": battery_mw,
                        "survived_600s": got["survived_600s"],
                        "battery_time_to_stop_s": got["time_to_stop_s"],
                        "battery_q_end_mah": got["q_end_mah"],
                        "battery_v_end_v": "" if got["v_end_v"] is None else got["v_end_v"],
                        "buffer_capacity_mj": capacity_mj,
                        "min_buffer_energy_mj": min_buf,
                        "buffer_nonnegative": ok_buffer,
                        "session_conditional_pass": bool(got["survived_600s"] and ok_buffer),
                    }
                    sessions.append(row)
    _write_csv(OUT / "offload_session_grid.csv", sessions)
    if chosen_trace is not None:
        _write_csv(OUT / "buffer_trace_high_p95_30permin_eta08.csv", chosen_trace)

    residuals = [r["ccv_residual_v"] for r in curve_rows]
    fresh = curve_rows[0]
    source_register = {
        "accessed": "2026-12-18",
        "note": "Energizer典型参考曲线，非本项目电芯实测；数字化图带1像素误差带。",
        "sources": [
            {
                "id": "energizer_lithium_coin_handbook_2026",
                "title": "Primary Lithium Coin Handbook and Application Manual",
                "publisher": "Energizer",
                "url": "https://data.energizer.com/wp-content/uploads/2026/05/Lithium-Coin-app-manual-0526.pdf",
                "reused_archive_from": "hardware_power_simulation_20261218",
                "archive_file": "outputs/hardware_power_simulation_20261218/sources/energizer_lithium_coin_handbook_2026.pdf",
                "sha256": "970a1761c74d9fd347f48bd6113db42e0a4cbe8a797a9d216047e08e7aa55757",
                "tier": "b", "confidence": "高（原手册如此绘制）；不表示本项目电芯实测",
                "facts": [
                    "Page 4: 2032 Battery 75 Ohm Pulse (~30mA), 0.1 Sec ON / 4.9 Sec OFF; OCV/CCV/IR vs capacity plots",
                    "Fresh CR2032 starting IR near 10 ohms; 50 ms 25 ohm pulse example computes about 9 ohms",
                    "Battery IR typically increases during discharge; drain rate and duty cycle affect IR",
                ],
            },
            {
                "id": "energizer_cr2032_datasheet",
                "title": "Energizer CR2032 Product Datasheet",
                "publisher": "Energizer",
                "url": "https://energizer.com/canada/wp-content/uploads/sites/4/2024/09/cr2032.pdf",
                "reused_archive_from": "hardware_power_simulation_20261218",
                "archive_file": "outputs/hardware_power_simulation_20261218/sources/energizer_cr2032_datasheet.pdf",
                "sha256": "ff05548e1efc6164fc779836976b0de4859ddcfa0c4f058dd55147bdc239d41f",
                "tier": "b", "confidence": "高（背景容量，非脉冲模型标定）",
                "facts": ["Typical capacity 235 mAh to 2.0 V at 15 kOhm and 21 C; pulse drain 2 s x 12/day at 400 Ohm"],
            },
            {
                "id": "derived_handbook_page4_render",
                "title": "Derived 180 dpi render of handbook page 4 used for curve digitization",
                "publisher": "local pdftoppm render of Energizer handbook",
                "path": "outputs/hardware_a2_coin_cell_20261218/sources/energizer_handbook_p4_180dpi.png",
                "sha256": RENDER_SHA256,
                "tier": "a", "confidence": "高（本地渲染产物，逐字节哈希固定）",
                "facts": ["1530 x 1980 RGB raster; axes calibrated per prereg; digitization uncertainty one source pixel"],
            },
        ],
    }
    (OUT / "source_register.json").write_text(json.dumps(source_register, ensure_ascii=False, indent=2), encoding="utf-8")

    nominal_survive = {str(k): v["survived_600s"] for k, v in nominal_direct.items()}
    failed_sessions = sum(not r["session_conditional_pass"] for r in sessions)
    res = {
        "status": "finished",
        "created": _iso_now(),
        "prereg": str(PREREG.relative_to(ROOT)).replace("\\", "/"),
        "prereg_sha256": _sha256(PREREG),
        "render_sha256": RENDER_SHA256,
        "scope": "10 min window; Energizer handbook typical CR2032 quasi-static pulse/buffer model; not hardware measurement",
        "constants": {
            "q_mah_min": 0.0, "q_mah_max": Q_MAX, "v_cutoff": V_CUTOFF,
            "dt_s": DT_S, "window_s": WINDOW_S, "delta_v": DELTA_V, "delta_r_ohm": DELTA_R,
            "direct_loads_mw": list(DIRECT_LOADS_MW), "etas": list(ETAS),
            "event_rates_per_min": list(EVENT_RATES_PER_MIN), "workloads": list(WORKLOADS),
            "rail_windows_v": {n: [a, b] for n, a, b in RAIL_WINDOWS},
            "ble_reference": {"mode": "2M_DLE251", "ci_ms": 15.0, "cap": 6, "loss_prob": 0.01},
        },
        "counts": {
            "curve_rows": len(curve_rows), "raw_pixel_columns": len(raw_rows),
            "envelope_rows": len(envelope), "direct_limits_rows": len(limits),
            "direct_600s_rows": len(direct600), "pulse_rows": len(pulse_rows),
            "session_rows": len(sessions), "trace_rows": len(chosen_trace or []),
        },
        "headline": {
            "fresh_ocv_v": fresh["ocv_v"], "fresh_ir_ohm": fresh["ir_ohm"],
            "fresh_pmax_nominal_mw": pmax_mw(fresh["ocv_v"], fresh["ir_ohm"]),
            "ccv_residual_vs_digitized_plot": {
                "max_abs_v": max(abs(x) for x in residuals),
                "mean_abs_v": float(np.mean(np.abs(residuals))),
            },
            "direct600_nominal_survived_by_load_mw": nominal_survive,
            "session_rows": len(sessions),
            "session_rows_conditional_pass": sum(r["session_conditional_pass"] for r in sessions),
            "session_rows_failed": failed_sessions,
            "all_buffer_nonnegative": all(r["buffer_nonnegative"] for r in sessions),
        },
        "files": [
            "digitized_cr2032_columns.csv", "digitized_cr2032_curves.csv",
            "direct_envelope.csv", "direct_limits.csv", "direct_600s.csv",
            "pulse_buffer_requirements.csv", "offload_session_grid.csv",
            "buffer_trace_high_p95_30permin_eta08.csv", "source_register.json",
        ],
    }
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log = [
        f"created={res['created']}", f"prereg_sha256={res['prereg_sha256']}",
        f"render_sha256={RENDER_SHA256}",
        f"curve_rows={len(curve_rows)} sessions={len(sessions)} failed_sessions={failed_sessions}",
        f"fresh ocv={fresh['ocv_v']:.6f} V ir={fresh['ir_ohm']:.6f} ohm pmax={res['headline']['fresh_pmax_nominal_mw']:.6f} mW",
        "status=finished",
        "NOTE: handbook-curve quasi-static model, not cell measurement or validated 1W supply",
    ]
    (OUT / "run.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("WROTE", OUT, "fresh", fresh["ocv_v"], fresh["ir_ohm"], res["headline"])


if __name__ == "__main__":
    main()
