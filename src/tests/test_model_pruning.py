from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.model_pruning import (  # noqa: E402
    embedding_head_bindings,
    prune_embedding_head,
    prunable_weight_names,
    top_channels,
    unstructured_prune,
)


class ModelPruningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = onnx.load(str(ROOT / "assets" / "models" / "mobilefacenet.onnx"))
        cls.initializers = {t.name: numpy_helper.to_array(t).copy() for t in cls.model.graph.initializer}

    def test_unstructured_prune_zeros_exact_global_count_and_keeps_shape(self) -> None:
        names = prunable_weight_names(self.model)
        total = sum(self.initializers[n].size for n in names)
        original_zeros = sum(int((self.initializers[n] == 0).sum()) for n in names)
        pruned, stats = unstructured_prune(self.model, 0.3)
        self.assertEqual(stats["numel"], total)
        self.assertEqual(stats["zero_count"], round(total * 0.3))
        pruned_inits = {t.name: numpy_helper.to_array(t) for t in pruned.graph.initializer}
        self.assertEqual(sorted(pruned_inits), sorted(self.initializers))
        for name in names:
            self.assertEqual(pruned_inits[name].shape, self.initializers[name].shape)
        pruned_zeros = sum(int(np.count_nonzero(pruned_inits[n] == 0)) for n in names)
        self.assertEqual(pruned_zeros, stats["zero_count"])
        self.assertEqual(pruned_zeros - original_zeros, round(total * 0.3) - original_zeros)
        np.testing.assert_array_equal(numpy_helper.to_array(self.model.graph.initializer[0]),
                                      self.initializers[self.model.graph.initializer[0].name])
        onnx.checker.check_model(pruned)

    def test_structured_head_prunes_dependent_tensors_and_runs(self) -> None:
        bindings = embedding_head_bindings(self.model)
        keep_h, keep_k = top_channels(np.arange(512)[::-1], 256), top_channels(np.arange(64)[::-1], 32)
        pruned, info = prune_embedding_head(self.model, keep_h, keep_k)
        dims = {t.name: list(t.dims) for t in pruned.graph.initializer}
        self.assertEqual(dims[bindings["hidden_weight"]], [256, 256, 1, 1])
        self.assertEqual(dims[bindings["hidden_slope"]], [256, 1, 1])
        self.assertEqual(dims[bindings["out_weight"]], [32, 256, 1, 1])
        self.assertEqual(dims[bindings["out_slope"]], [32, 1, 1])
        self.assertEqual(dims[bindings["fc_weight"]], [512, 1568])
        self.assertEqual(info["flatten_dim"], 1568)
        pruned_values = {t.name: numpy_helper.to_array(t) for t in pruned.graph.initializer}
        for channel_index, original_index in enumerate(keep_k):
            np.testing.assert_array_equal(
                pruned_values[bindings["out_bias"]][channel_index], self.initializers[bindings["out_bias"]][original_index]
            )
        other_name = "518"
        np.testing.assert_array_equal(pruned_values[other_name], self.initializers[other_name])
        session = ort.InferenceSession(pruned.SerializeToString(), providers=["CPUExecutionProvider"])
        output = session.run(None, {"input.1": np.zeros((1, 3, 112, 112), dtype=np.float32)})[0]
        self.assertEqual(output.shape, (1, 512))
        self.assertTrue(np.isfinite(output).all())

    def test_top_channels_ties_pick_smallest_indices_and_keep_order(self) -> None:
        self.assertEqual(top_channels([1, 5, 5, 2], 2).tolist(), [1, 2])
        self.assertEqual(top_channels([1, 5, 5, 2], 3).tolist(), [1, 2, 3])
        self.assertEqual(top_channels([1, 5, 5, 2], 4).tolist(), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            top_channels([1, 2], 3)

    def test_structured_prune_is_deterministic(self) -> None:
        keep_h, keep_k = np.arange(384), np.arange(32)
        first, _ = prune_embedding_head(self.model, keep_h, keep_k)
        second, _ = prune_embedding_head(self.model, keep_h, keep_k)
        self.assertEqual(first.SerializeToString(), second.SerializeToString())


if __name__ == "__main__":
    unittest.main()
