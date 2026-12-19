from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.registry import FaceRegistry  # noqa: E402


class RegistryCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = ROOT / ".test_tmp" / self._testMethodName
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = self.tmp / "store.sqlite3"
        self.reg = FaceRegistry(self.path)
        self.addCleanup(self.reg.close)
        self.a = np.array([1, 0, 0, 0], dtype=np.float32)
        self.b = np.array([0, 1, 0, 0], dtype=np.float32)
        self.c = np.array([0, 0, 1, 0], dtype=np.float32)
        self.reg.enroll("Alice", self.a)
        self.reg.enroll("Bob", self.b)

    def test_second_read_reuses_readonly_snapshot(self) -> None:
        names1, matrix1 = self.reg.all_embeddings()
        names2, matrix2 = self.reg.all_embeddings()
        self.assertEqual(names1, names2)
        self.assertIs(matrix1, matrix2)
        self.assertFalse(matrix1.flags.writeable)
        with self.assertRaises(ValueError):
            matrix1[0, 0] = 99.0
        names1.append("Mallory")
        self.assertEqual(self.reg.all_embeddings()[0], ["Alice", "Bob"])

    def test_enroll_invalidates_snapshot(self) -> None:
        _, before = self.reg.all_embeddings()
        self.reg.enroll("Alice", self.b)
        names, after = self.reg.all_embeddings()
        self.assertIsNot(after, before)
        self.assertTrue(np.allclose(after[0], np.sqrt(0.5) * np.array([1, 1, 0, 0])))
        self.reg.enroll("Charlie", self.c)
        names, after = self.reg.all_embeddings()
        self.assertEqual(names, ["Alice", "Bob", "Charlie"])
        other = FaceRegistry(self.path)
        self.addCleanup(other.close)
        other_names, other_matrix = other.all_embeddings()
        self.assertEqual(names, other_names)
        self.assertTrue(np.array_equal(after, other_matrix))

    def test_remove_invalidates_snapshot(self) -> None:
        self.reg.all_embeddings()
        self.assertTrue(self.reg.remove("Bob"))
        names, matrix = self.reg.all_embeddings()
        self.assertEqual(names, ["Alice"])
        self.assertEqual(matrix.shape, (1, 4))
        self.assertFalse(self.reg.remove("Bob"))
        self.assertEqual(self.reg.all_embeddings()[0], ["Alice"])

    def test_external_commit_invalidates_snapshot(self) -> None:
        self.assertEqual(self.reg.all_embeddings()[0], ["Alice", "Bob"])
        other = FaceRegistry(self.path)
        self.addCleanup(other.close)
        other.enroll("Charlie", self.c)
        names, matrix = self.reg.all_embeddings()
        self.assertEqual(names, ["Alice", "Bob", "Charlie"])
        self.assertEqual(matrix.shape, (3, 4))
        other.enroll("Alice", self.c)
        names, matrix = self.reg.all_embeddings()
        self.assertTrue(np.allclose(matrix[0], np.sqrt(0.5) * np.array([1, 0, 1, 0])))
        self.assertTrue(other.remove("Bob"))
        self.assertEqual(self.reg.all_embeddings()[0], ["Alice", "Charlie"])

    def test_empty_registry_returns_empty_snapshot(self) -> None:
        empty = FaceRegistry(self.tmp / "empty.sqlite3")
        self.addCleanup(empty.close)
        names, matrix = empty.all_embeddings()
        self.assertEqual(names, [])
        self.assertEqual(matrix.shape, (0, 512))
        self.assertFalse(matrix.flags.writeable)


if __name__ == "__main__":
    unittest.main()
