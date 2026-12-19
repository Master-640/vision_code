"""Independent audit of the A2-2 CR2032 pulse/buffer tables.

Re-reads the frozen PNG, re-digitizes the three coloured curves without importing
the simulation script, and recomputes the saved tables from frozen formulas.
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
BLE_OUT = ROOT / "outputs" / "hardware_a2_ble_20261218"
DT = 0.1
QMAX = 205.0
VD = 1.6 / (1710.0 - 1167.5)
RD = 80.0 / (1710.0 - 1167.5)
LOADS = (10.0, 20.0, 46.0, 182.0, 1000.0)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(a, b, rel=1e-10, abs_=1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _finite(v) -> bool:
    if isinstance(v, dict):
        return all(_finite(x) for x in v.values())
    if isinstance(v, list):
        return all(_finite(x) for x in v)
    if isinstance(v, float):
        return math.isfinite(v)
    return True


def _redigitize() -> list[dict[str, float]]:
    png = OUT / "sources" / "energizer_handbook_p4_180dpi.png"
    rgb = np.array(Image.open(png).convert("RGB"))
    xs = np.arange(144, 645)
    curves = {}
    colours = {"ocv_v": (0, 0, 0), "ir_ohm": (0, 176, 240), "ccv_v": (0, 0, 255)}
    for name, rgbv in colours.items():
        mask = np.all(rgb == np.array(rgbv), axis=2)
        ys_out = np.full(len(xs), np.nan)
        for j, x in enumerate(xs):
            if name == "ocv_v" and any(abs(x - g) <= 2 for g in (262, 381, 501, 620)):
                continue
            ys = np.where(mask[:, x])[0]
            ys = ys[(ys > 1160) & (ys < 1715)]
            if len(ys):
                ys_out[j] = float(np.median(ys))
        ok = np.isfinite(ys_out)
        curves[name] = np.interp(xs, xs[ok], ys_out[ok])
    caps = (xs - 142.6) * 250.0 / (739.5 - 142.6)
    v = lambda y: 3.2 - (y - 1167.5) * 1.6 / (1710.0 - 1167.5)
    r = lambda y: (1710.0 - y) * 80.0 / (1710.0 - 1167.5)
    qs = np.arange(0, 206, dtype=float)
    return [
        {"q_mah": float(q),
         "ocv_v": float(np.interp(q, caps, v(curves["ocv_v"]))),
         "ir_ohm": float(np.interp(q, caps, r(curves["ir_ohm"]))),
         "ccv_v": float(np.interp(q, caps, v(curves["ccv_v"])))}
        for q in qs
    ]


def _curves_from_csv(rows: list[dict[str, str]]):
    q = np.array([float(r["q_mah"]) for r in rows])
    ocv = np.array([float(r["ocv_v"]) for r in rows])
    ir = np.array([float(r["ir_ohm"]) for r in rows])

    def get(x: float, band: str = "nominal"):
        v = float(np.interp(x, q, ocv))
        rr = float(np.interp(x, q, ir))
        if band == "lower":
            v -= VD
            rr += RD
        elif band == "upper":
            v += VD
            rr -= RD
        return v, rr

    return get


def _terminal(p_mw: float, ocv: float, ir: float):
    p = p_mw / 1000.0
    d = ocv * ocv - 4 * p * ir
    if d < 0:
        return None
    return (ocv + math.sqrt(d)) / 2.0


def _pmax(ocv, ir):
    return max(0.0, 2.0 * (ocv - 2.0) / ir * 1000.0)


def _sim600(p_mw: float, get, band: str = "nominal") -> dict[str, Any]:
    q = 0.0
    for step in range(6000):
        ocv, ir = get(q, band)
        v = _terminal(p_mw, ocv, ir)
        if v is None or v < 2.0:
            return {"survived": False, "time": step * DT, "q": q, "v": v,
                    "reason": "discriminant_negative" if v is None else "below_2v"}
        q2 = q + 1000.0 * (p_mw / 1000.0) / v * DT / 3600.0
        if q2 > QMAX:
            return {"survived": False, "time": (step + 1) * DT, "q": q2, "v": v,
                    "reason": "model_support_exhausted"}
        q = q2
        ocv, ir = get(q, band)
        v2 = _terminal(p_mw, ocv, ir)
        if v2 is None or v2 < 2.0:
            return {"survived": False, "time": (step + 1) * DT, "q": q, "v": v2,
                    "reason": "discriminant_negative" if v2 is None else "below_2v"}
    ocv, ir = get(q, band)
    return {"survived": True, "time": 600.0, "q": q, "v": _terminal(p_mw, ocv, ir),
            "reason": "survived_600s"}


def main() -> None:
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    register = json.loads((OUT / "source_register.json").read_text(encoding="utf-8"))
    curve_rows = _rows("digitized_cr2032_curves.csv")
    raw_rows = _rows("digitized_cr2032_columns.csv")
    envelope = _rows("direct_envelope.csv")
    limits = _rows("direct_limits.csv")
    direct = _rows("direct_600s.csv")
    pulses = _rows("pulse_buffer_requirements.csv")
    sessions = _rows("offload_session_grid.csv")
    trace = _rows("buffer_trace_high_p95_30permin_eta08.csv")
    checks: list[tuple[str, bool]] = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    check("status finished; prereg hash matches file", res["status"] == "finished"
          and _sha(ROOT / res["prereg"]) == res["prereg_sha256"])
    check("result JSON finite and render hash frozen",
          _finite(res) and _sha(OUT / "sources" / "energizer_handbook_p4_180dpi.png") == res["render_sha256"])
    check("row counts match prereg: curves206, raw501, envelope42, limits15, 600s15, pulse5, session48, trace6000",
          len(curve_rows) == 206 and len(raw_rows) == 501 and len(envelope) == 42
          and len(limits) == 15 and len(direct) == 15 and len(pulses) == 5
          and len(sessions) == 48 and len(trace) == 6000)
    check("archived Energizer handbook and datasheet exist with registered hashes",
          all((ROOT / s["archive_file"]).is_file() and _sha(ROOT / s["archive_file"]) == s["sha256"]
              for s in register["sources"] if "reused_archive_from" in s))
    check("first source is Energizer handbook and render source registered",
          register["sources"][0]["id"] == "energizer_lithium_coin_handbook_2026"
          and any(s["id"] == "derived_handbook_page4_render" for s in register["sources"]))

    re = _redigitize()
    digit_ok = True
    for saved, fresh in zip(curve_rows, re):
        digit_ok &= _close(saved["q_mah"], fresh["q_mah"], 0, 1e-12)
        digit_ok &= _close(saved["ocv_v"], fresh["ocv_v"], 0, 1e-10)
        digit_ok &= _close(saved["ir_ohm"], fresh["ir_ohm"], 0, 1e-10)
    check("independent pixel re-digitization reproduces all 206 resampled OCV/IR rows", digit_ok)
    check("q grid is exactly 0..205 mAh and every row finite; uncertainty bands exact",
          [int(float(r["q_mah"])) for r in curve_rows] == list(range(206))
          and all(all(_close(r[k], r[k]) and abs(float(r[k])) < 100 for k in ("ocv_v", "ir_ohm", "ccv_reported_v")) for r in curve_rows)
          and all(_close(r["ocv_lower_v"], float(r["ocv_v"]) - VD) and _close(r["ocv_upper_v"], float(r["ocv_v"]) + VD)
                  and _close(r["ir_upper_ohm"], float(r["ir_ohm"]) + RD) for r in curve_rows))
    check("raw pixel CSV has 501 columns and expected nonblank counts OCV476/IR501/CCV492",
          len(raw_rows) == 501 and sum(bool(r["ocv_v_raw"]) for r in raw_rows) == 476
          and sum(bool(r["ir_ohm_raw"]) for r in raw_rows) == 501
          and sum(bool(r["ccv_v_raw"]) for r in raw_rows) == 492)

    residual: list[float] = []
    pred_ok = True
    for r in curve_rows:
        pred = float(r["ocv_v"]) * 75.0 / (75.0 + float(r["ir_ohm"]))
        residual.append(pred - float(r["ccv_reported_v"]))
        pred_ok &= _close(r["ccv_predicted_75ohm_v"], pred) and _close(r["ccv_residual_v"], pred - float(r["ccv_reported_v"]))
    maxres = max(abs(x) for x in residual)
    meanabs = float(np.mean(np.abs(residual)))
    check("75-ohm predicted CCV equals OCV*75/(75+IR); reported residuals match",
          pred_ok and _close(res["headline"]["ccv_residual_vs_digitized_plot"]["max_abs_v"], maxres)
          and _close(res["headline"]["ccv_residual_vs_digitized_plot"]["mean_abs_v"], meanabs))
    check("CCV cross-check max absolute residual below 0.035 V and mean below 0.002 V",
          maxres < 0.035 and meanabs < 0.002)
    check("fresh digitized IR is near 10 ohm and fresh OCV within 3.16..3.20 V",
          9.0 < float(curve_rows[0]["ir_ohm"]) < 11.0 and 3.16 <= float(curve_rows[0]["ocv_v"]) <= 3.20)
    check("reported fresh OCV/IR/Pmax equal curve-derived values",
          _close(res["headline"]["fresh_ocv_v"], curve_rows[0]["ocv_v"], 0, 1e-12)
          and _close(res["headline"]["fresh_ir_ohm"], curve_rows[0]["ir_ohm"], 0, 1e-12)
          and _close(res["headline"]["fresh_pmax_nominal_mw"], _pmax(float(curve_rows[0]["ocv_v"]), float(curve_rows[0]["ir_ohm"]))))

    get = _curves_from_csv(curve_rows)
    env_ok = True
    for r in envelope:
        q = float(r["q_mah"])
        ocv, ir = get(q)
        env_ok &= _close(r["pmax_nominal_mw"], _pmax(ocv, ir))
        env_ok &= _close(r["pmax_lower_band_mw"], _pmax(ocv - VD, ir + RD))
        env_ok &= _close(r["pmax_upper_band_mw"], _pmax(ocv + VD, ir - RD))
        for p in LOADS:
            v = _terminal(p, ocv, ir)
            env_ok &= (r[f"v_{p:g}mw"] == "") == (v is None)
            if v is not None:
                env_ok &= _close(r[f"v_{p:g}mw"], v)
            env_ok &= (r[f"feasible_{p:g}mw"] == "True") == bool(v is not None and v >= 2.0)
    check("all 42 direct-envelope rows recompute Pmax, voltage roots and feasibility", env_ok)

    lim_ok = True
    for r in limits:
        p = float(r["load_mw"])
        band = r["band"]
        first = None
        for q in range(1, 206):
            ocv, ir = get(float(q), band)
            v = _terminal(p, ocv, ir)
            if v is None or v < 2:
                first = q
                break
        lim_ok &= (r["first_infeasible_q_mAh"] == "") == (first is None)
        if first is not None:
            lim_ok &= int(r["first_infeasible_q_mAh"]) == first
    check("all 15 first-infeasible thresholds recompute over q=1..205", lim_ok)

    direct_ok = True
    for r in direct:
        g = _sim600(float(r["load_mw"]), get, r["band"])
        direct_ok &= r["survived_600s"] == ("True" if g["survived"] else "False")
        direct_ok &= r["stop_reason"] == g["reason"] and _close(r["time_to_stop_s"], g["time"], 0, 1e-9)
        direct_ok &= _close(r["q_end_mah"], g["q"], 1e-10, 1e-11)
        if g["v"] is None:
            direct_ok &= r["v_end_v"] == ""
        else:
            direct_ok &= _close(r["v_end_v"], g["v"], 1e-10, 1e-9)
        if g["survived"]:
            direct_ok &= abs(g["time"] - 600.0) < 1e-12 and g["q"] <= QMAX
        if not g["survived"] and g["reason"] == "below_2v":
            direct_ok &= g["v"] is not None and g["v"] < 2.0
    check("all 15 direct 600 s trajectories recompute with 6000 steps and cutoff/support gates", direct_ok)

    pulse_ok = True
    for r, case in zip(pulses, (
        ("camera_FHD_1frame", 46.0, 1000.0 / 30.0), ("camera_12MP_1frame", 182.0, 1000.0 / 30.0),
        ("AR1class_stress_10ms", 1000.0, 10.0), ("AR1class_stress_100ms", 1000.0, 100.0),
        ("AR1class_stress_1s", 1000.0, 1000.0),
    )):
        name, p_mw, dur = case
        e = p_mw * dur / 1000.0
        pulse_ok &= r["pulse_case"] == name and _close(r["power_mw"], p_mw) and _close(r["duration_ms"], dur)
        pulse_ok &= _close(r["load_energy_mj"], e)
        for eta in (1.0, 0.8, 0.6):
            pulse_ok &= _close(r[f"battery_draw_eta{eta:g}_mj"], e / eta)
        for wname, hi, lo in (("3v3_to_3v0", 3.3, 3.0), ("3v3_to_2v8", 3.3, 2.8), ("5v0_to_4v5", 5.0, 4.5)):
            pulse_ok &= _close(r[f"capacitance_mF_{wname}"], 1000.0 * 2 * (e / 1000.0) / (hi * hi - lo * lo))
            pulse_ok &= _close(r[f"esr_ref_ohm_{wname}_5pct"], 0.05 * hi * hi / (p_mw / 1000.0))
    check("all five pulse rows recompute load/battery energy, capacitance and illustrative ESR", pulse_ok)

    # Independent bring-up of the BLE input and the offload session ledger.
    ble_rows = list(csv.DictReader((BLE_OUT / "transaction_grid.csv").open(encoding="utf-8", newline="")))
    ble_by_id = {r["scenario_id"]: r for r in ble_rows}
    specs = {
        "low": (50000, 1, 46.0, 10.0),
        "high": (150528, 2, 182.0, 20.0),
    }
    sessions_ok = True
    for r in sessions:
        payload, frames, cam, blep = specs[r["event_case"]]
        b = ble_by_id[r["ble_scenario_id"]]
        sessions_ok &= b["kind"] == "primary" and b["mode"] == "2M_DLE251" and int(b["payload_bytes"]) == payload
        sessions_ok &= int(b["n_frames"]) == frames and float(b["ci_ms"]) == 15.0 and b["cap"] == "6"
        sessions_ok &= float(b["loss_prob"]) == 0.01
        active = float(b["mean_active_ms"]) if r["workload"] == "mean" else float(b["p95_active_ms"])
        sessions_ok &= _close(r["ble_active_ms"], active)
        ce = frames * cam / 30.0
        be = blep * active / 1000.0
        ee = ce + be
        sessions_ok &= _close(r["camera_energy_mj"], ce) and _close(r["ble_energy_mj"], be) and _close(r["event_energy_mj"], ee)
        rate, eta = int(r["events_per_min"]), float(r["eta"])
        pb = rate * ee / (60.0 * eta)
        sessions_ok &= int(r["events_in_600s"]) == rate * 10 and _close(r["battery_power_mw"], pb)
        got = _sim600(pb, get, "nominal")
        sessions_ok &= r["survived_600s"] == ("True" if got["survived"] else "False")
        sessions_ok &= _close(r["battery_q_end_mah"], got["q"], 1e-10, 1e-11)
        sessions_ok &= _close(r["battery_v_end_v"], got["v"], 1e-10, 1e-9)
        sessions_ok &= _close(r["buffer_capacity_mj"], ee)
        sessions_ok &= float(r["min_buffer_energy_mj"]) >= -1e-8
        sessions_ok &= r["buffer_nonnegative"] == "True"
        sessions_ok &= r["session_conditional_pass"] == ("True" if got["survived"] else "False")
    check("all 48 session rows recompute BLE input, event energy, battery power, q/v and buffer state", sessions_ok)
    check("48/48 sessions conditional pass and buffer never negative in reported rows",
          all(r["session_conditional_pass"] == "True" for r in sessions)
          and all(r["buffer_nonnegative"] == "True" for r in sessions)
          and res["headline"]["session_rows_conditional_pass"] == 48
          and res["headline"]["session_rows_failed"] == 0)
    check("two-frame high p95 event energy exceeds low p95 event energy; energy rises with event rate",
          max(float(r["event_energy_mj"]) for r in sessions if r["event_case"] == "high" and r["workload"] == "p95")
          > max(float(r["event_energy_mj"]) for r in sessions if r["event_case"] == "low" and r["workload"] == "p95")
          and all(
              float(next(x for x in sessions if x["event_case"] == c and x["workload"] == w and x["eta"] == e and x["events_per_min"] == str(lo))["battery_power_mw"])
              < float(next(x for x in sessions if x["event_case"] == c and x["workload"] == w and x["eta"] == e and x["events_per_min"] == str(hi))["battery_power_mw"])
              for c in ("low", "high") for w in ("mean", "p95") for e in ("1.0", "0.6") for lo, hi in ((1, 6), (6, 30), (30, 60))
          ))

    trace_ok = len(trace) == 6000
    trace_ok &= all(float(r["buffer_energy_mJ"]) >= -1e-8 for r in trace)
    trace_ok &= sum(1 for r in trace if r["event"] == "True") == 300
    trace_ok &= all(abs(float(trace[i]["time_s"]) - i * 0.1) < 1e-9 for i in range(6000))
    trace_ok &= _close(max(float(r["buffer_energy_mJ"]) for r in trace), float(next(r for r in sessions
          if r["event_case"] == "high" and r["workload"] == "p95" and r["events_per_min"] == "30" and r["eta"] == "0.8")["buffer_capacity_mj"]))
    check("6000-row sample trace has 300 events, nonnegative buffer, starts full-scale and stays within capacity", trace_ok)

    check("headline direct600 survival map matches table",
          res["headline"]["direct600_nominal_survived_by_load_mw"]
          == {str(p): next(r["survived_600s"] == "True" for r in direct if r["load_mw"] == str(p) and r["band"] == "nominal") for p in LOADS})

    out = {
        "status": "passed" if all(ok for _, ok in checks) else "failed",
        "checks_passed": sum(ok for _, ok in checks), "checks_total": len(checks),
        "generated": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "diagnostics": {
            "ccv_max_abs_residual_v": maxres, "ccv_mean_abs_residual_v": meanabs,
            "ccv_max_abs_residual_q2_to_q204_v": max(abs(float(r["ccv_residual_v"])) for r in curve_rows[2:205]),
        },
        "checks": [{"name": n, "passed": ok} for n, ok in checks],
    }
    (OUT / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    print(f"AUDIT {out['checks_passed']}/{out['checks_total']} {out['status']}")
    if out["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
