from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))

import hardware_power_simulation as hw  # noqa: E402


class HardwarePowerSimulationTests(unittest.TestCase):
    def test_known_battery_energies_and_power_ceilings(self) -> None:
        e2032 = hw.battery_energy_j(235.0, 3.0)
        e2450 = hw.battery_energy_j(620.0, 3.0)
        self.assertAlmostEqual(e2032, 2538.0, places=10)
        self.assertAlmostEqual(e2450, 6696.0, places=10)
        self.assertAlmostEqual(hw.average_power_budget_mw(e2032, 24), 29.375)
        self.assertAlmostEqual(hw.average_power_budget_mw(e2032, 1000), 0.705)
        self.assertAlmostEqual(hw.average_power_budget_mw(e2450, 24), 77.5)
        self.assertAlmostEqual(hw.average_power_budget_mw(e2450, 1000), 1.86)
        self.assertAlmostEqual(hw.average_power_budget_mw(e2032, 1000, 0.6), 0.423)

    def test_offload_event_extrema(self) -> None:
        values = [
            hw.event_energy_j(n, cam, ble, payload)[0] * 1000.0
            for n in hw.FRAME_COUNTS
            for cam in hw.CAMERA_MW
            for ble in hw.BLE_MW
            for payload in hw.PAYLOAD_BYTES
        ]
        self.assertEqual(len(values), 16)
        self.assertAlmostEqual(min(values), 4.39047619047619, places=12)
        self.assertAlmostEqual(max(values), 46.53973333333333, places=11)
        self.assertEqual(values.count(max(values)), 1)
        self.assertEqual(values.count(min(values)), 1)

    def test_event_envelope_known_boundaries_and_clamp(self) -> None:
        e_min = 4.39047619047619e-3
        e_max = 46.53973333333333e-3
        self.assertEqual(hw.max_events_per_day(0.705, 0.0, e_min), 13873)
        self.assertEqual(hw.max_events_per_day(0.705, 0.0, e_max), 1308)
        self.assertEqual(hw.max_events_per_day(1.86, 0.0, e_max), 3453)
        self.assertEqual(hw.max_events_per_day(0.705, 0.705, e_max), 0)
        self.assertEqual(hw.max_events_per_day(0.705, 1.0, e_max), 0)
        self.assertLess(
            hw.max_events_per_day(0.705, 0.25, e_max),
            hw.max_events_per_day(0.705, 0.0, e_max),
        )
        self.assertLess(
            hw.max_events_per_day(0.705, 0.0, e_max),
            hw.max_events_per_day(0.705, 0.0, e_min),
        )

    def test_break_even_energy(self) -> None:
        self.assertAlmostEqual(hw.break_even_event_energy_mj(0.705, 100), 609.12)
        self.assertAlmostEqual(hw.break_even_event_energy_mj(0.705, 1000), 60.912)
        self.assertAlmostEqual(hw.break_even_event_energy_mj(1.86, 100), 1607.04)
        self.assertEqual(hw.break_even_event_energy_mj(0.705, 100, idle_mw=1.0), 0.0)
        # At break-even, N * event energy equals the residual daily energy.
        allowed_mj = hw.break_even_event_energy_mj(0.705, 100, idle_mw=0.1)
        self.assertAlmostEqual(100 * allowed_mj / 1000.0, (0.705 - 0.1) * 86400.0 / 1000.0)

    def test_fresh_cell_peak_screen(self) -> None:
        self.assertAlmostEqual(hw.pmax_at_cutoff_mw(3.0), 200.0)
        self.assertAlmostEqual(hw.pmax_at_cutoff_mw(2.9), 180.0)
        self.assertAlmostEqual(hw.rmax_for_power_ohm(1000.0), 2.0)
        for p_mw in (10.0, 20.0, 46.0, 182.0):
            v = hw.terminal_voltage_for_constant_power_mw(p_mw)
            self.assertIsNotNone(v)
            self.assertAlmostEqual(v * v - 3.0 * v + (p_mw / 1000.0) * 10.0, 0.0, places=12)
            self.assertGreaterEqual(v, 2.0)
        self.assertAlmostEqual(hw.terminal_voltage_for_constant_power_mw(182.0), 2.1557438524302004)
        self.assertLess(hw.terminal_voltage_for_constant_power_mw(182.0, 2.9), 2.0)
        self.assertIsNone(hw.terminal_voltage_for_constant_power_mw(1000.0))

    def test_event_driven_simulation_matches_closed_form(self) -> None:
        for energy, idle, event, rate in [
            (2538.0, 0.20, 0.020, 100),
            (6696.0, 0.50, 0.010, 20),
        ]:
            predicted = hw.predicted_periodic_runtime_s(energy, idle, event, rate)
            simulated = hw.simulate_periodic_runtime_s(energy, idle, event, rate)
            self.assertTrue(math.isfinite(predicted))
            self.assertLess(abs(simulated - predicted) / predicted, 1e-9)


if __name__ == "__main__":
    unittest.main()
