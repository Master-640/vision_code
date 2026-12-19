from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
import study_expanded as expanded  # noqa: E402


class ExpandedDesignTests(unittest.TestCase):
    def test_roles_are_balanced_and_order_invariant(self) -> None:
        names = [f"subject_{i}" for i in range(610)]
        first = expanded.assign_roles(names)
        second = expanded.assign_roles(list(reversed(names)))
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 305)
        self.assertEqual(len(first), 610)

    def test_folds_cover_every_identity_once_and_balance_roles(self) -> None:
        roles = expanded.assign_roles([f"subject_{i}" for i in range(610)])
        for repeat in (0, 1, 19):
            folds = expanded.make_folds(roles, repeat)
            flat = [name for fold in folds for name in fold]
            self.assertEqual(len(flat), 610)
            self.assertEqual(len(set(flat)), 610)
            self.assertEqual(set(flat), set(roles))
            for fold in folds:
                self.assertEqual(len(fold), 122)
                self.assertEqual(sum(roles[name] for name in fold), 61)

    def test_gate_respects_calibration_budget(self) -> None:
        rng = np.random.default_rng(7)
        n_known, n_unknown = 80, 60
        score = np.concatenate([np.linspace(0.40, 0.95, n_known), np.linspace(0.05, 0.75, n_unknown)])
        margin = np.concatenate([rng.uniform(0, 0.4, n_known), rng.uniform(0, 0.4, n_unknown)])
        known = np.arange(n_known + n_unknown) < n_known
        correct = known & (rng.random(n_known + n_unknown) < 0.8)
        for alpha in (0.05, 0.01):
            base = expanded.select_gate(score, margin, known, correct, alpha, margin_gate=False)
            raif = expanded.select_gate(score, margin, known, correct, alpha, margin_gate=True)
            self.assertLessEqual(base["calibration_far"], alpha)
            self.assertLessEqual(raif["calibration_far"], alpha)
            self.assertEqual(base["gamma"], 0.0)
            self.assertGreaterEqual(raif["known_correct_accept"], base["known_correct_accept"])

    def test_gate_matches_bruteforce_grid(self) -> None:
        rng = np.random.default_rng(11)
        n_known, n_unknown = 12, 11
        score = np.concatenate([np.linspace(0.40, 0.95, n_known), np.linspace(0.05, 0.75, n_unknown)])
        margin = np.concatenate([rng.uniform(0, 0.4, n_known), rng.uniform(0, 0.4, n_unknown)])
        known = np.arange(n_known + n_unknown) < n_known
        correct = known & (rng.random(n_known + n_unknown) < 0.8)
        for margin_gate in (False, True):
            got = expanded.select_gate(score, margin, known, correct, 0.05, margin_gate=margin_gate)
            best_key, best = None, None
            for tau in expanded.TAUS:
                gammas = expanded.GAMMAS if margin_gate else np.array([0.0])
                for gamma in gammas:
                    accepted = (score >= tau) & (margin >= gamma)
                    unknown_accept = int((accepted & ~known).sum())
                    if unknown_accept / n_unknown > 0.05 + 1e-12:
                        continue
                    key = (int((accepted & known & correct).sum()), -unknown_accept, float(tau), float(gamma))
                    if best_key is None or key > best_key:
                        best_key, best = key, (float(tau), float(gamma), key[0], unknown_accept)
            self.assertIsNotNone(best)
            self.assertEqual((got["tau"], got["gamma"], got["known_correct_accept"], got["unknown_accept"]), best)


if __name__ == "__main__":
    unittest.main()
