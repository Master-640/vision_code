from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo import imaging_p1_c2 as c2  # noqa: E402


def sample_image(size: int = 48) -> np.ndarray:
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:size, 0:size]
    bgr = np.stack([
        (0.25 + 0.5 * xx / (size - 1)) * 255,
        (0.2 + 0.5 * yy / (size - 1)) * 255,
        (0.2 + 0.4 * (xx + yy) / (2 * size - 2)) * 255,
    ], axis=-1) + rng.normal(0, 1.5, (size, size, 3))
    return np.clip(np.round(bgr), 0, 255).astype(np.uint8)


class ImagingP1C2Tests(unittest.TestCase):
    def test_condition_inventory_unique_and_expected_counts(self) -> None:
        specs = c2.build_condition_specs()
        self.assertEqual(len(specs), 32)
        self.assertEqual(len({s["id"] for s in specs}), 32)
        self.assertEqual(Counter(s["group"] for s in specs), {"clean": 1, "auto": 25, "locked": 6})
        policies = c2.build_policy_map()
        self.assertEqual(len(policies), 54)
        self.assertEqual(Counter(p["policy"] for p in policies)["locked"], 9)
        self.assertEqual(len({p["condition"] for p in policies}), 31)
        self.assertTrue(set(p["condition"] for p in policies) <= {s["id"] for s in specs})

    def test_auto_equations_caps_and_locked_control(self) -> None:
        specs = {s["id"]: s for s in c2.build_condition_specs()}
        for p in c2.build_policy_map():
            s = specs[p["condition"]]
            q = s["params"]
            self.assertEqual(p["deficit_stops"], q["deficit_stops"])
            self.assertEqual(p["nominal_blur_px"], q["nominal_blur_px"])
            if p["role"] == "auto":
                target = 2.0 ** q["deficit_stops"]
                self.assertAlmostEqual(q["exposure_multiplier"] * q["digital_gain"], target, places=12)
                self.assertAlmostEqual(q["blur_length_px"], q["nominal_blur_px"] * q["exposure_multiplier"], places=12)
                if p["cap_px"] is not None:
                    self.assertLessEqual(q["blur_length_px"], p["cap_px"] + 1e-12)
                self.assertGreaterEqual(q["digital_gain"], 1.0)
                self.assertGreater(q["exposure_multiplier"], 0.0)
            else:
                self.assertEqual((q["exposure_multiplier"], q["digital_gain"]), (1.0, 1.0))
                self.assertEqual(q["blur_length_px"], float(q["nominal_blur_px"]))
        q4 = specs["auto_e04_b08_L004"]["params"]
        self.assertEqual((q4["exposure_multiplier"], q4["digital_gain"], q4["blur_length_px"]), (0.5, 32.0, 4.0))
        qu = specs["auto_e04_b08_L128"]["params"]
        self.assertEqual((qu["exposure_multiplier"], qu["digital_gain"], qu["blur_length_px"]), (16.0, 1.0, 128.0))
        self.assertEqual(specs[c2.build_policy_map()[5]["condition"]]["params"]["exposure_multiplier"], 1.0)

    def test_clean_identity_determinism_and_shape(self) -> None:
        img = sample_image()
        clean = c2.build_condition_specs()[0]
        self.assertEqual(clean["group"], "clean")
        self.assertTrue(np.array_equal(c2.transform_image(img, clean, "a.jpg"), img))
        spec = next(s for s in c2.build_condition_specs() if s["id"] == "auto_e02_b08_L012")
        a = c2.transform_image(img, spec, "a.jpg")
        b = c2.transform_image(img, spec, "a.jpg")
        c = c2.transform_image(img, spec, "b.jpg")
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.shape, img.shape)
        self.assertEqual(a.dtype, np.uint8)

    def test_gain_brightens_dark_frame_and_long_blur_reduces_gradient(self) -> None:
        img = sample_image(64)
        auto = {"deficit_stops": 4, "blur_length_px": 0.0, "exposure_multiplier": 16.0,
                "digital_gain": 1.0, "angle_deg": 0.0}
        locked = {**auto, "exposure_multiplier": 1.0}
        a = c2.exposure_motion_transform(img, auto, np.random.default_rng(1))
        b = c2.exposure_motion_transform(img, locked, np.random.default_rng(1))
        self.assertGreater(float(a.mean()), float(b.mean()) * 2.0)
        short = {"deficit_stops": 4, "blur_length_px": 4.0, "exposure_multiplier": 0.5,
                 "digital_gain": 32.0, "angle_deg": 0.0}
        long = {**short, "blur_length_px": 64.0, "exposure_multiplier": 16.0, "digital_gain": 1.0}
        s = c2.exposure_motion_transform(img, short, np.random.default_rng(2))
        l = c2.exposure_motion_transform(img, long, np.random.default_rng(2))
        self.assertGreater(float(np.abs(np.diff(s.astype(float), axis=1)).mean()),
                           float(np.abs(np.diff(l.astype(float), axis=1)).mean()))


if __name__ == "__main__":
    unittest.main()
