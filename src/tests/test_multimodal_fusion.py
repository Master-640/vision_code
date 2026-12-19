import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.multimodal_fusion import (
    accept_threshold,
    det_curve,
    fit_logistic,
    normalized_weights,
    paired_cluster_bootstrap,
    roc_auc,
    sigmoid,
    standardized_quality,
    top1_scores,
)


class MultimodalFusionTest(unittest.TestCase):
    def test_sigmoid_is_stable(self):
        values = sigmoid(np.asarray([-1000.0, 0.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertEqual(values[1], 0.5)
        self.assertGreater(values[2], 0.999999)
        self.assertLess(values[0], 1e-6)

    def test_fit_logistic_learns_a_monotone_signal(self):
        x = np.linspace(-2, 2, 200)
        target = (x > 0).astype(float)
        features = np.column_stack([np.ones(len(x)), x])
        coefficients = fit_logistic(features, target, l2=0.1)
        probabilities = sigmoid(features @ coefficients)
        self.assertGreater(probabilities[-1], probabilities[0])
        self.assertGreater(probabilities[target == 1].mean(), 0.5)
        self.assertLess(probabilities[target == 0].mean(), 0.5)

    def test_fit_logistic_handles_one_class_without_blowing_up(self):
        features = np.column_stack([np.ones(5), np.arange(5)])
        coefficients = fit_logistic(features, np.ones(5), l2=1.0)
        self.assertTrue(np.all(np.isfinite(coefficients)))
        self.assertGreater(sigmoid(features @ coefficients).min(), 0.5)

    def test_standardized_quality_bounds_and_monotonic_direction(self):
        features = np.asarray([[1.0], [2.0], [3.0]])
        mean = np.asarray([2.0])
        std = np.asarray([1.0])
        coefficients = np.asarray([0.0, 1.0])
        values = standardized_quality(features, mean, std, coefficients)
        self.assertTrue(np.all((values > 0) & (values < 1)))
        self.assertLess(values[0], values[2])
        clipped = standardized_quality(np.asarray([[100.0]]), mean, std, coefficients)
        self.assertLess(clipped[0], 1.0)

    def test_normalized_weights(self):
        face, voice, valid = normalized_weights(np.asarray([1.0, 0.0, 3.0]), np.asarray([3.0, 0.0, 1.0]))
        self.assertTrue(np.all(valid[[0, 2]]))
        self.assertFalse(valid[1])
        self.assertAlmostEqual(float(face[0]), 0.25)
        self.assertTrue(np.isnan(face[1]))
        self.assertAlmostEqual(float(face[2]), 0.75)

    def test_top1_scores(self):
        scores = np.asarray([[0.1, 0.9, 0.2], [0.8, 0.2, 0.7]])
        index, value = top1_scores(scores)
        self.assertEqual(index.tolist(), [1, 0])
        self.assertEqual(value.tolist(), [0.9, 0.8])

    def test_accept_threshold_meets_crc_budget(self):
        unknown = np.arange(300, dtype=float)
        threshold, bound = accept_threshold(unknown, 0.05)
        self.assertIsNotNone(threshold)
        self.assertLessEqual(float(np.mean(unknown >= threshold)), 0.05 + 1e-12)
        self.assertLessEqual(bound, 0.05)
        with self.assertRaises(ValueError):
            accept_threshold(np.arange(12, dtype=float).reshape(3, 4), 0.05)

    def test_roc_auc(self):
        self.assertEqual(roc_auc(np.asarray([False, False, True, True]), np.asarray([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(np.asarray([False, False, True, True]), np.asarray([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertIsNone(roc_auc(np.asarray([True, True]), np.asarray([0.3, 0.5])))

    def test_det_curve_is_monotone_in_far_and_tar(self):
        known = np.asarray([0.2, 0.8, 0.9, 0.4])
        correct = np.asarray([False, True, True, True])
        unknown = np.asarray([0.1, 0.3, 0.6])
        far, tar = det_curve(known, correct, unknown)
        self.assertTrue(np.all(np.diff(far) >= -1e-12))
        self.assertTrue(np.all(np.diff(tar) >= -1e-12))
        self.assertEqual(float(far[0]), 0.0)
        self.assertAlmostEqual(float(tar[-1]), 0.75)

    def test_paired_cluster_bootstrap_beats_none(self):
        success_a = np.asarray([1, 1, 1, 1, 1, 1], dtype=bool)
        success_b = np.asarray([0, 0, 0, 0, 0, 0], dtype=bool)
        clusters = np.asarray([1, 1, 2, 2, 3, 3])
        result = paired_cluster_bootstrap(success_a, success_b, clusters, n_bootstrap=200, seed=1)
        self.assertEqual(result["difference"], 1.0)
        self.assertGreater(result["ci95"][0], 0.0)

    def test_paired_cluster_bootstrap_identical_zero(self):
        success = np.asarray([1, 0, 1, 0], dtype=bool)
        clusters = np.asarray([1, 1, 2, 2])
        result = paired_cluster_bootstrap(success, success, clusters, n_bootstrap=100, seed=1)
        self.assertEqual(result["difference"], 0.0)
        self.assertEqual(result["ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
