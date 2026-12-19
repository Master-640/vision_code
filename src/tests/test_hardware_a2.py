from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))

import hardware_a2_ble_simulation as ble  # noqa: E402
import hardware_a2_coin_cell_simulation as coin  # noqa: E402


class HardwareA2BleTests(unittest.TestCase):
    def test_airtimes_and_known_packet_counts(self) -> None:
        self.assertEqual(ble.airtime_us(251, "2M_DLE251"), 1048.0)
        self.assertEqual(ble.empty_airtime_us("2M_DLE251"), 44.0)
        self.assertEqual(ble.airtime_us(251, "1M_DLE251"), 2088.0)
        self.assertEqual(ble.empty_airtime_us("1M_DLE251"), 80.0)
        self.assertEqual(len(ble.frame_chunks(50_000, 1, "2M_DLE251")), 205)
        self.assertEqual(len(ble.frame_chunks(150_528, 1, "2M_DLE251")), 617)
        self.assertEqual(len(ble.frame_chunks(50_000, 1, "2M_DLE27")), 2500)
        self.assertEqual(len(ble.frame_chunks(150_528, 1, "2M_DLE27")), 7527)
        self.assertEqual(sum(ble.frame_chunks(50_000, 1, "2M_DLE251")), 50_000)
        self.assertEqual(len(ble.frame_chunks(50_000, 2, "2M_DLE251")), 410)

    def test_zero_loss_anchor(self) -> None:
        chunks = ble.frame_chunks(50_000, 1, "2M_DLE251")
        got = ble.simulate_transaction(chunks, "2M_DLE251", 15.0, 6, 0.0, None)
        self.assertAlmostEqual(got["duration_us"], 511_356.0)
        self.assertAlmostEqual(got["active_us"], 286_820.0)
        self.assertEqual(got["attempts"], 205)
        self.assertEqual(got["events"], 35)
        self.assertEqual(got["retransmissions"], 0)
        big = ble.simulate_transaction(ble.frame_chunks(150_528, 1, "2M_DLE251"), "2M_DLE251", 15.0, 6, 0.0, None)
        self.assertAlmostEqual(big["duration_us"], 1_536_924.0)
        self.assertAlmostEqual(big["active_us"], 863_316.0)

    def test_loss_repeats_same_payload_and_power_scales(self) -> None:
        chunks = ble.frame_chunks(50_000, 1, "2M_DLE251")
        rng = np.random.default_rng([ble.SEED, 1])
        hit = ble.simulate_transaction(chunks, "2M_DLE251", 15.0, 6, 0.05, rng)
        self.assertGreater(hit["attempts"], len(chunks))
        self.assertEqual(hit["retransmissions"], hit["attempts"] - len(chunks))
        self.assertGreaterEqual(hit["duration_us"], hit["active_us"])
        self.assertAlmostEqual(10.0 * hit["active_us"] * 1e-6,
                               20.0 * hit["active_us"] * 1e-6 / 2.0)

    def test_packet_cap_and_frames(self) -> None:
        chunks = ble.frame_chunks(50_000, 1, "2M_DLE251")
        one = ble.simulate_transaction(chunks, "2M_DLE251", 15.0, 1, 0.0, None)
        six = ble.simulate_transaction(chunks, "2M_DLE251", 15.0, 6, 0.0, None)
        self.assertGreater(one["duration_us"], six["duration_us"])
        self.assertEqual(one["attempts"], 205)
        unlimited = ble.simulate_transaction(chunks, "2M_DLE251", 15.0, "unlimited", 0.0, None)
        self.assertEqual(unlimited["events"], 21)


class HardwareA2CoinCellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw, filled = coin.extract_curves(coin.RENDER)
        cls.raw = raw
        cls.curve_rows, cls.raw_rows = coin.resample_curves(raw, filled)
        cls.getter = staticmethod(coin.make_curve_getter(cls.curve_rows))

    def test_digitized_fresh_points(self) -> None:
        self.assertEqual(len(self.curve_rows), 206)
        self.assertEqual(len(self.raw_rows), 501)
        self.assertAlmostEqual(self.curve_rows[0]["ocv_v"], 3.1705069124423964, places=10)
        self.assertAlmostEqual(self.curve_rows[0]["ir_ohm"], 10.396313364055299, places=10)
        self.assertGreater(self.curve_rows[20]["ocv_v"], self.curve_rows[10]["ocv_v"])
        self.assertGreater(self.curve_rows[200]["ir_ohm"], self.curve_rows[100]["ir_ohm"])
        self.assertTrue(all(math.isfinite(v) for v in self.curve_rows[100].values()))

    def test_ccv_crosscheck(self) -> None:
        residuals = [r["ccv_residual_v"] for r in self.curve_rows]
        self.assertLess(max(abs(x) for x in residuals), 0.035)
        self.assertLess(sum(abs(x) for x in residuals) / len(residuals), 0.002)
        r = self.curve_rows[100]
        predicted = r["ocv_v"] * 75.0 / (75.0 + r["ir_ohm"])
        self.assertAlmostEqual(predicted, r["ccv_predicted_75ohm_v"], places=12)

    def test_constant_power_roots_and_cutoff(self) -> None:
        ocv, ir = self.getter(0.0)
        self.assertIsNone(coin.terminal_voltage(1000.0, ocv, ir))
        v = coin.terminal_voltage(182.0, ocv, ir)
        self.assertIsNotNone(v)
        self.assertGreater(v, 2.0)
        self.assertAlmostEqual(v * v - ocv * v + 0.182 * ir, 0.0, places=12)
        self.assertGreater(coin.pmax_mw(ocv, ir), 200.0)
        self.assertAlmostEqual(coin.pmax_mw(3.0, 10.0), 200.0)

    def test_direct_600s_boundary(self) -> None:
        light, _ = coin.simulate_constant_600(46.0, self.getter)
        heavy, _ = coin.simulate_constant_600(182.0, self.getter)
        stress, _ = coin.simulate_constant_600(1000.0, self.getter)
        self.assertTrue(light["survived_600s"])
        self.assertFalse(heavy["survived_600s"])
        self.assertEqual(heavy["stop_reason"], "below_2v")
        self.assertTrue(150.0 < heavy["time_to_stop_s"] < 200.0)
        self.assertEqual(stress["stop_reason"], "discriminant_negative")
        self.assertEqual(stress["time_to_stop_s"], 0.0)
        self.assertTrue(math.isfinite(light["q_end_mah"]))
        self.assertTrue(0.0 < light["q_end_mah"] < 5.0)

    def test_capacitance_and_energy_identity(self) -> None:
        e_j = 0.182 * (1.0 / 30.0)
        c_f = 2.0 * e_j / (3.3**2 - 3.0**2)
        self.assertAlmostEqual(c_f * 1000.0, 6.419753086419758, places=10)
        self.assertAlmostEqual(c_f * 0.5 * (3.3**2 - 3.0**2), e_j, places=15)
        self.assertAlmostEqual(e_j * 1000.0 / 0.8, 7.583333333333334, places=10)


if __name__ == "__main__":
    unittest.main()
