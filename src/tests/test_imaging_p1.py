from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo import imaging_p1 as p1  # noqa: E402


def sample_image(size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size]
    rgb = np.stack([
        (0.2 + 0.6 * xx / (size - 1)) * 255,
        (0.15 + 0.55 * yy / (size - 1)) * 255,
        (0.2 + 0.5 * (xx + yy) / (2 * size - 2)) * 255,
    ], axis=-1)
    rgb += rng.normal(0, 2, rgb.shape)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


class ImagingP1Tests(unittest.TestCase):
    def test_condition_inventory_is_unique_and_counts(self) -> None:
        specs = p1.build_condition_specs()
        self.assertEqual(len(specs), 39)
        self.assertEqual(len({s["id"] for s in specs}), 39)
        counts = {g: sum(s["group"] == g for s in specs) for g in ("clean", "resolution", "lowlight", "backlight", "motion")}
        self.assertEqual(counts, {"clean": 1, "resolution": 9, "lowlight": 6, "backlight": 12, "motion": 11})
        self.assertTrue(all("scale=1.0" not in str(s["params"]) for s in specs))

    def test_resolution_identity_shape_and_pixel_scale(self) -> None:
        img = sample_image()
        self.assertTrue(np.array_equal(p1.resolution_transform(img, 1.0), img))
        self.assertEqual(p1.resolution_transform(img, 0.5).shape, (32, 32, 3))
        self.assertEqual(p1.resolution_transform(img, 0.25).shape, (16, 16, 3))
        small = p1.resolution_transform(img, 0.4)
        self.assertLess(float(small.mean()), float(img.mean()) + 1.0)
        self.assertGreater(float(small.mean()), float(img.mean()) - 1.0)
        self.assertEqual(small.dtype, np.uint8)

    def test_lowlight_deterministic_and_darker_with_more_stops(self) -> None:
        img = sample_image()
        a = p1.low_light_transform(img, 3, p1.rng_for("a.jpg", "light_e3"))
        b = p1.low_light_transform(img, 3, p1.rng_for("a.jpg", "light_e3"))
        self.assertTrue(np.array_equal(a, b))
        c = p1.low_light_transform(img, 1, p1.rng_for("a.jpg", "light_e1"))
        self.assertLess(float(a.mean()), float(c.mean()))
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a.shape, img.shape)
        self.assertGreater(float(a.min()), -1)  # uint8 guard; central values stay in range

    def test_backlight_bright_side_and_deficit_direction(self) -> None:
        img = sample_image()
        a = p1.backlight_transform(img, 1, 0.30)
        b = p1.backlight_transform(img, 4, 0.30)
        self.assertGreater(float(a[:8, -8:].mean()), float(a[-8:, :8].mean()))
        self.assertLess(float(b.mean()), float(a.mean()))
        self.assertTrue(np.isfinite(a.astype(np.float32)).all())
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a.shape, img.shape)

    def test_motion_kernel_unit_sum_symmetry_and_identity(self) -> None:
        k = p1.motion_psf_kernel(0, 0)
        self.assertEqual(k.shape, (1, 1))
        self.assertEqual(float(k[0, 0]), 1.0)
        for length, angle in ((2, 0), (8, 0), (16, 45), (32, 90)):
            k = p1.motion_psf_kernel(length, angle)
            self.assertAlmostEqual(float(k.sum()), 1.0, places=6)
            self.assertTrue(np.all(k >= 0))
            if angle in (0, 90):
                self.assertTrue(np.allclose(k, np.flip(k), atol=1e-6))
        img = sample_image()
        self.assertTrue(np.array_equal(p1.motion_blur_transform(img, 0, 0), img))

    def test_motion_blur_smooths_and_is_deterministic(self) -> None:
        img = sample_image()
        a = p1.motion_blur_transform(img, 12, 0.0)
        b = p1.motion_blur_transform(img, 12, 0.0)
        c = p1.motion_blur_transform(img, 12, 90.0)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertLess(float(a.astype(np.float32).std()), float(img.astype(np.float32).std()))
        self.assertAlmostEqual(float(a.mean()), float(img.mean()), delta=1.5)
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a.shape, img.shape)


if __name__ == "__main__":
    unittest.main()
