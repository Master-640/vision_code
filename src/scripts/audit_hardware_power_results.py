"""Independently audit the A-track hardware power/endurance result tables."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_power_simulation_20261218"


def _rows(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(a: float, b: float, rel: float = 1e-11, abs_: float = 1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _all_finite(value) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_all_finite(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    register = json.loads((OUT / "source_register.json").read_text(encoding="utf-8"))
    budgets = _rows("budget_grid.csv")
    events = _rows("event_energy_combinations.csv")
    envelope = _rows("events_envelope.csv")
    break_even = _rows("break_even_energy.csv")
    headroom = _rows("idle_headroom.csv")
    wake = _rows("wake_thresholds.csv")
    peak = _rows("peak_checks.csv")
    checks: list[tuple[str, bool]] = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    prereg = ROOT / results["prereg"]
    check("prereg exists", prereg.is_file())
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    check("prereg sha256 matches result", digest == results["prereg_sha256"])
    check("status finished", results["status"] == "finished")
    check("all result numbers finite", _all_finite(results))
    check("all table row counts", (
        len(budgets), len(events), len(envelope), len(break_even), len(headroom),
        len(wake), len(peak)
    ) == (12, 16, 192, 48, 72, 4, 10))

    archived_sources_ok = True
    for source in register["sources"]:
        name = source.get("archive_file")
        if not name:
            continue
        path = OUT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            archived_sources_ok = False
    check("archived source hashes match register", archived_sources_ok)
    check("source register has eight entries", len(register["sources"]) == 8)

    e2032 = 235.0 * 3.0 * 3.6
    e2450 = 620.0 * 3.0 * 3.6
    check("known energies 2538 J / 6696 J",
          _close(e2032, 2538.0) and _close(e2450, 6696.0))
    expected_budget = {
        ("CR2032", "24"): 29.375, ("CR2032", "1000"): 0.705,
        ("CR2450", "24"): 77.5, ("CR2450", "1000"): 1.86,
    }
    headline_budget_ok = True
    for (battery, target), expected in expected_budget.items():
        got = results["headline"]["average_power_budget_mw"][battery][target]
        headline_budget_ok &= _close(got, expected)
    check("headline power ceilings match", headline_budget_ok)

    budget_rows_ok = True
    for row in budgets:
        energy = e2032 if row["battery"] == "CR2032" else e2450
        phi = float(row["phi"])
        target = float(row["target_hours"])
        expected = 1000.0 * phi * energy / (3600.0 * target)
        budget_rows_ok &= _close(row["budget_mw"], expected) and _close(row["energy_j"], energy)
    check("all 12 budget rows recompute", budget_rows_ok)

    ev = [float(row["event_energy_mj"]) for row in events]
    independent_min = (1 * 0.046 / 30.0 + 0.010 * (1 * 50_000 * 8.0 / 1.4e6)) * 1000.0
    independent_max = (2 * 0.182 / 30.0 + 0.020 * (2 * 150_528 * 8.0 / 1.4e6)) * 1000.0
    check("offload event extrema independent formula",
          _close(min(ev), independent_min) and _close(max(ev), independent_max))
    head_evt = results["headline"]["offload_event_energy_mj"]
    check("offload event extrema equal headline",
          _close(min(ev), head_evt["min"]) and _close(max(ev), head_evt["max"]))
    check("event extrema each occur once", ev.count(min(ev)) == 1 and ev.count(max(ev)) == 1)
    event_rows_ok = True
    for row in events:
        n, cam, ble, payload = (float(row[k]) for k in
                                ("n_frames", "camera_mw", "ble_mw", "payload_bytes"))
        expected = (n * cam / 30.0 + ble * (n * payload * 8.0 / 1.4e6)) * 1e-3 * 1000.0
        event_rows_ok &= _close(row["event_energy_mj"], expected)
    check("all 16 event rows recompute", event_rows_ok)

    envelope_ok = True
    for row in envelope:
        budget = float(row["budget_mw"])
        idle = float(row["idle_mw"])
        event_j = float(row["event_energy_mj"]) / 1000.0
        expected_n = 0 if budget <= idle else math.floor((budget - idle) * 86400.0 / 1000.0 / event_j)
        expected_residual = max(0.0, budget - idle)
        envelope_ok &= int(row["max_events_per_day"]) == expected_n
        envelope_ok &= _close(row["available_for_events_mw"], expected_residual)
    check("all 192 envelope rows recompute", envelope_ok)
    zero_idle = [row for row in envelope if row["target_hours"] == "1000"
                 and row["phi"] == "1.0" and row["idle_mw"] == "0.0"]
    lookup = {(r["battery"], r["event_case"]): int(r["max_events_per_day"]) for r in zero_idle}
    check("known zero-idle event ceilings", (
        lookup[("CR2032", "offload_min")] == 13873
        and lookup[("CR2032", "offload_max")] == 1308
        and lookup[("CR2450", "offload_min")] == 36602
        and lookup[("CR2450", "offload_max")] == 3453
    ))
    check("any idle >= budget gives zero events", all(
        int(r["max_events_per_day"]) == 0
        for r in envelope if float(r["budget_mw"]) <= float(r["idle_mw"])
    ))
    monotone_idle = True
    monotone_case = True
    for battery in ("CR2032", "CR2450"):
        for target in ("24", "1000"):
            for phi in ("1.0", "0.8", "0.6"):
                for case in ("offload_min", "offload_max"):
                    selected = sorted(
                        (r for r in envelope if r["battery"] == battery
                         and r["target_hours"] == target and r["phi"] == phi
                         and r["event_case"] == case),
                        key=lambda r: float(r["idle_mw"]),
                    )
                    ns = [int(r["max_events_per_day"]) for r in selected]
                    monotone_idle &= all(a >= b for a, b in zip(ns, ns[1:]))
    for battery in ("CR2032", "CR2450"):
        for target in ("24", "1000"):
            for phi in ("1.0", "0.8", "0.6"):
                for idle in ("0.0", "0.25", "0.5"):
                    low = next(int(r["max_events_per_day"]) for r in envelope
                               if r["battery"] == battery and r["target_hours"] == target
                               and r["phi"] == phi and r["idle_mw"] == idle
                               and r["event_case"] == "offload_min")
                    high = next(int(r["max_events_per_day"]) for r in envelope
                                if r["battery"] == battery and r["target_hours"] == target
                                and r["phi"] == phi and r["idle_mw"] == idle
                                and r["event_case"] == "offload_max")
                    monotone_case &= low >= high
    check("envelope nonincreasing with idle", monotone_idle)
    check("low event-energy case has >= event ceiling", monotone_case)

    break_ok = True
    for row in break_even:
        expected = float(row["budget_mw"]) * 86400.0 / float(row["events_per_day"])
        break_ok &= _close(row["allowed_event_energy_mj"], expected)
    check("all 48 break-even rows recompute", break_ok)
    check("CR2032 1000h 100/day allows 609.12 mJ", any(
        r["battery"] == "CR2032" and r["target_hours"] == "1000"
        and r["phi"] == "1.0" and r["events_per_day"] == "100"
        and _close(r["allowed_event_energy_mj"], 609.12)
        for r in break_even
    ))

    headroom_ok = True
    for row in headroom:
        budget = float(row["budget_mw"])
        event_j = float(row["event_energy_mj"]) / 1000.0
        n_events = int(row["events_per_day"])
        expected = budget - n_events * event_j / 86400.0 * 1000.0
        headroom_ok &= _close(row["idle_headroom_mw"], expected)
        headroom_ok &= (row["feasible_at_zero_idle"] == "True") == (expected >= 0.0)
    check("all 72 idle-headroom rows recompute", headroom_ok)
    check("CR2032 1000h 100/day offload idle headroom", any(
        r["battery"] == "CR2032" and r["target_hours"] == "1000"
        and r["phi"] == "1.0" and r["events_per_day"] == "100"
        and r["event_case"] == "offload_max"
        and _close(r["idle_headroom_mw"], 0.6511345679012346, abs_=1e-12)
        for r in headroom
    ))

    wake_ok = True
    for row in wake:
        ratio = 2.0 / float(row["budget_mw_at_phi1"])
        wake_ok &= _close(row["wake_over_budget_ratio"], ratio)
        wake_ok &= (row["reference_exceeds_total_budget"] == "True") == (ratio > 1.0)
    check("wake thresholds recompute", wake_ok)
    check("2 mW exceeds both 1000h budgets", all(
        r["reference_exceeds_total_budget"] == "True"
        for r in wake if r["target_hours"] == "1000"
    ))
    check("2 mW fits both 24h budgets", all(
        r["reference_exceeds_total_budget"] == "False"
        for r in wake if r["target_hours"] == "24"
    ))

    peak_ok = True
    for row in peak:
        voc = float(row["voc_v"])
        p_w = float(row["p_mw"]) / 1000.0
        r = float(row["series_r_ohm"])
        discriminant = voc * voc - 4.0 * p_w * r
        if discriminant < 0:
            peak_ok &= row["terminal_voltage_v"] == "" and row["direct_supply_feasible"] == "False"
        else:
            v = (voc + math.sqrt(discriminant)) / 2.0
            peak_ok &= _close(row["terminal_voltage_v"], v)
            feasible = v >= float(row["vmin_v"])
            peak_ok &= (row["direct_supply_feasible"] == "True") == feasible
        peak_ok &= _close(row["max_series_r_ohm"],
                          2.0 * (voc - 2.0) / p_w)
    check("all 10 peak rows recompute", peak_ok)
    check("fresh 2032 Pmax at 2V is 200 mW", _close(
        next(r["pmax_at_cutoff_mw"] for r in peak if r["voc_v"] == "3.0"), 200.0
    ))
    check("1 W direct supply infeasible at both OCV", all(
        r["direct_supply_feasible"] == "False" for r in peak if r["load_name"] == "AR1_class_stress"
    ))
    check("182 mW feasible fresh but not at OCV 2.9 V", (
        next(r["direct_supply_feasible"] for r in peak
             if r["voc_v"] == "3.0" and r["load_name"] == "camera_12MP") == "True"
        and next(r["direct_supply_feasible"] for r in peak
                 if r["voc_v"] == "2.9" and r["load_name"] == "camera_12MP") == "False"
    ))

    sim = results["validation"]["periodic_runtime_cases"]
    check("two periodic validation cases", len(sim) == 2)
    check("simulation relative errors <1e-9", all(
        case["relative_error"] < 1e-9 for case in sim
    ))
    check("validation uses both cells", {case["battery"] for case in sim} == {"CR2032", "CR2450"})

    failed = [name for name, ok in checks if not ok]
    audit = {
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "failed": failed,
        "all_pass": not failed,
        "checks": [{"name": name, "pass": ok} for name, ok in checks],
    }
    (OUT / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
