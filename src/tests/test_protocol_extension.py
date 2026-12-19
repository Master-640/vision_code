from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
from face_demo import protocol_extension as extension  # noqa: E402
from identity_decision_extension import quality_is_valid  # noqa: E402


class ProtocolExtensionTests(unittest.TestCase):
    def test_first_run_and_cached_quality_rows_agree_on_validity(self) -> None:
        self.assertTrue(quality_is_valid({"valid": True}))
        self.assertTrue(quality_is_valid({"valid": "True"}))
        self.assertFalse(quality_is_valid({"valid": "False"}))

    def test_cohort_normalization_preserves_ranking_and_outputs_affine_scores(self) -> None:
        rng = np.random.default_rng(7)
        gallery = np.stack([extension.normalize(row) for row in rng.normal(size=(8, 16))])
        cohort = np.stack([extension.normalize(row) for row in rng.normal(size=(21, 16))])
        query = extension.normalize(rng.normal(size=16))
        got = extension.normalize_scores(query, gallery, cohort)
        self.assertEqual(extension.top1(got["raw"])[0], extension.top1(got["norm"])[0])
        np.testing.assert_allclose(got["norm"] * got["scale"] + got["center"], got["raw"], atol=1e-5)
        self.assertGreaterEqual(got["scale"], 1e-3)

    def test_crc_uses_the_bounded_loss_n_plus_one_formula(self) -> None:
        grid = np.array([0.1, 0.2, 0.3, 0.4])
        # Three calibration units; losses fall at different thresholds.
        losses = np.array([
            [1.0, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        tau, bound = extension.crc_threshold(losses, grid, alpha=0.30)
        # At 0.1: 3/4*2/3+1/4=0.75; at 0.2: 3/4*0.5/3+1/4=0.375;
        # at 0.3: 0.25 <= 0.30 -> smallest feasible threshold.
        self.assertEqual(tau, 0.3)
        self.assertAlmostEqual(bound, 0.25)
        self.assertEqual(extension.crc_threshold(losses, grid, alpha=0.10), (None, None))

    def test_crc_rejects_a_loss_that_increases_with_threshold(self) -> None:
        with self.assertRaises(ValueError):
            extension.crc_threshold(np.array([[0.0, 1.0]]), np.array([0.1, 0.2]), 0.5)

    def test_empirical_threshold_counts_correct_known_accepts_and_resolves_ties_up(self) -> None:
        grid = np.array([0.1, 0.2, 0.3, 0.4])
        tau = extension.empirical_threshold(
            known_scores=[0.9, 0.8], known_correct=[True, True],
            unknown_scores=[0.2, 0.1], grid=grid, alpha=0.0,
        )
        self.assertEqual(tau, 0.4)
        with self.assertRaises(RuntimeError):
            extension.empirical_threshold([0.5], [True], [0.2], np.array([0.1]), 0.0)

    def test_quality_weight_penalizes_bad_pose_and_ignores_fallback(self) -> None:
        good = extension.quality_weight(0.9, 0.10, 0.05, 0.05, 200.0)
        tilted = extension.quality_weight(0.9, 0.10, 0.40, 0.40, 200.0)
        blurred = extension.quality_weight(0.9, 0.10, 0.05, 0.05, 20.0)
        self.assertGreater(good, tilted)
        self.assertGreater(good, blurred)
        self.assertEqual(extension.quality_weight(0, 0.1, 0.05, 0.05, 200.0), 0.0)
        self.assertTrue(math.isfinite(good))

    def test_fusion_skips_zero_weight_observations_and_abstains_when_none_valid(self) -> None:
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        fused = extension.weighted_fusion(vectors, np.array([0.0, 2.0]))
        np.testing.assert_allclose(fused, np.array([0.0, 1.0], dtype=np.float32))
        self.assertIsNone(extension.weighted_fusion(vectors, np.array([0.0, 0.0])))

    def test_pose_proxy_is_zero_for_symmetric_landmarks(self) -> None:
        points = np.array([
            [30.0, 40.0], [70.0, 40.0], [50.0, 60.0],
            [35.0, 80.0], [65.0, 80.0],
        ])
        yaw, roll = extension.pose_quality(points)
        self.assertAlmostEqual(yaw, 0.0)
        self.assertAlmostEqual(roll, 0.0)


if __name__ == "__main__":
    unittest.main()
