from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.config import IMAGES_DIR, MODELS_DIR, RELIABILITY_CALIBRATION  # noqa: E402
from face_demo.image_io import imread, imwrite  # noqa: E402
from face_demo.registry import FaceRegistry  # noqa: E402
from face_demo.resolver import ReliabilityCalibration, ReliabilityResolver  # noqa: E402


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = ROOT / ".test_tmp" / self._testMethodName
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_running_prototype_equals_normalised_mean(self) -> None:
        path = self.tmp / "store.sqlite3"
        reg = FaceRegistry(path)
        a = np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 4.0, 0.0, 0.0], dtype=np.float32)
        reg.enroll("Alice", a, "img1")
        first, count = reg.profile("Alice")
        self.assertEqual(count, 1)
        self.assertTrue(np.allclose(first, [1, 0, 0, 0]))
        reg.enroll("Alice", b, "img2")
        mean = reg.profile("Alice")[0]
        self.assertEqual(reg.count_samples("Alice"), 2)
        self.assertEqual(len(reg), 1)
        self.assertTrue(np.allclose(mean, np.sqrt(0.5) * np.array([1, 1, 0, 0])))
        self.assertTrue(reg.remove("Alice"))
        self.assertEqual(len(reg), 0)
        reg.close()

    def test_legacy_rows_are_consolidated_not_replayed(self) -> None:
        path = self.tmp / "legacy.sqlite3"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE face_entries(id INTEGER PRIMARY KEY, name TEXT, source TEXT, embedding BLOB)")
        con.executemany("INSERT INTO face_entries(name,source,embedding) VALUES(?,?,?)",
                        [("A", "x", np.array([1, 0, 0, 0], dtype=np.float32).tobytes()),
                         ("A", "y", np.array([0, 1, 0, 0], dtype=np.float32).tobytes()),
                         ("B", "z", np.array([0, 0, 1, 0], dtype=np.float32).tobytes())])
        con.commit()
        con.close()
        reg = FaceRegistry(path)
        self.assertEqual(reg.names(), ["A", "B"])
        self.assertEqual(reg.count_samples("A"), 2)
        self.assertEqual(reg.count_samples(), 3)
        self.assertFalse(reg._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='face_entries'").fetchone())
        reg.close()


class ResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = ROOT / ".test_tmp" / self._testMethodName
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.reg = FaceRegistry(self.tmp / "store.sqlite3")
        self.reg.enroll("Alice", np.array([1, 0, 0, 0], dtype=np.float32))
        self.reg.enroll("Bob", np.array([0, 1, 0, 0], dtype=np.float32))
        self.cal = ReliabilityCalibration(alpha=0.05, tau=0.50, gamma=0.10,
                                          tau_fused=0.50, gamma_fused=0.10)
        self.resolver = ReliabilityResolver(self.reg, self.cal)
        self.addCleanup(self.reg.close)

    def test_confident_frame_is_immediate(self) -> None:
        decision = self.resolver.resolve([np.array([1, 0, 0, 0], dtype=np.float32)])
        self.assertEqual((decision.state, decision.identity, decision.frames_used), ("identified", "Alice", 1))

    def test_narrow_margin_defers_then_fuses(self) -> None:
        ambiguous = np.array([1, 1, 0, 0], dtype=np.float32)
        self.assertLess(self.resolver.evidence([ambiguous]).margin, 0.10)
        unilateral = self.resolver.resolve([ambiguous], max_frames=1)
        self.assertEqual((unilateral.state, unilateral.identity, unilateral.frames_used), ("abstain", None, 1))
        resolved = self.resolver.resolve([ambiguous, np.array([1, 0, 0, 0], dtype=np.float32)])
        self.assertEqual((resolved.state, resolved.identity, resolved.frames_used), ("identified", "Alice", 2))

    def test_unknown_stays_abstained_after_budget(self) -> None:
        unknown = np.array([0, 0, 1, 0], dtype=np.float32)
        decision = self.resolver.resolve([unknown, unknown])
        self.assertEqual((decision.state, decision.identity, decision.frames_used), ("abstain", None, 2))
        self.assertEqual(decision.reason, "insufficient_evidence")

    def test_calibration_artifact_is_from_frozen_protocol(self) -> None:
        payload = json.loads(RELIABILITY_CALIBRATION.read_text(encoding="utf-8"))
        self.assertIn("alpha_0.05", payload["thresholds"])
        cal = ReliabilityCalibration.from_file()
        self.assertAlmostEqual(cal.alpha, 0.05)
        self.assertGreaterEqual(cal.gamma, 0)


@unittest.skipUnless((MODELS_DIR / "mobilefacenet.onnx").exists() and
                     (MODELS_DIR / "face_detection_yunet_2023mar.onnx").exists() and
                     (IMAGES_DIR / "obama.jpg").exists(), "local assets not downloaded")
class EngineIntegrationTests(unittest.TestCase):
    def test_reliable_demo_path(self) -> None:
        from face_demo.engine import GlassIDEngine

        tmp = ROOT / ".test_tmp" / self._testMethodName
        tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        engine = GlassIDEngine(tmp / "store.sqlite3")
        try:
            for img, name in (("obama.jpg", "Barack Obama"), ("biden.jpg", "Joe Biden"),
                              ("lin-manuel-miranda.png", "Lin-Manuel Miranda")):
                self.assertTrue(engine.enroll_image(name, imread(IMAGES_DIR / img)))
            obs = engine.observe(imread(IMAGES_DIR / "obama2.jpg"))
            decision = engine.identify(obs, max_frames=1)
            self.assertEqual(decision.state, "identified")
            self.assertEqual(decision.identity, "Barack Obama")
            self.assertEqual(len(engine.registry), 3)
            self.assertEqual(engine.registry.count_samples(), 3)
        finally:
            engine.close()


class UnicodePathTests(unittest.TestCase):
    def test_image_round_trip_in_chinese_path(self) -> None:
        tmp = ROOT / ".test_tmp" / self._testMethodName
        path = tmp / "中文目录" / "人物.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :, 1] = 73
        self.assertTrue(imwrite(path, image))
        np.testing.assert_array_equal(imread(path), image)
        self.assertIsNone(imread(path.with_name("缺失.png")))


if __name__ == "__main__":
    unittest.main()
