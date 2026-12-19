"""Post-training pruning helpers for the frozen MobileFaceNet embedder.

Protocol: docs/02_软件与算法/prereg_pruning_20261218.md. No retraining, no change to
detector/alignment or the 512-dimensional output.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


def _initializers(model):
    return {tensor.name: tensor for tensor in model.graph.initializer}


def _set_initializer(model, name, array):
    for index, tensor in enumerate(model.graph.initializer):
        if tensor.name == name:
            model.graph.initializer[index].CopyFrom(
                numpy_helper.from_array(np.asarray(array), name=name)
            )
            return
    raise KeyError(name)


def prunable_weight_names(model):
    """Initializers used as Conv/Gemm weights, in first-use graph order."""
    names = []
    initializers = _initializers(model)
    for node in model.graph.node:
        if node.op_type in {"Conv", "Gemm"}:
            name = node.input[1]
            if name not in initializers:
                raise ValueError(f"missing weight initializer {name}")
            if name not in names:
                names.append(name)
    return names


def unstructured_prune(model, sparsity):
    """Zero the globally smallest |w| Conv/Gemm weights (dense ONNX)."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    pruned = deepcopy(model)
    names = prunable_weight_names(pruned)
    initializers = _initializers(pruned)
    arrays = [numpy_helper.to_array(initializers[name]).astype(np.float32, copy=True) for name in names]
    flat = np.concatenate([array.ravel() for array in arrays])
    k = int(round(flat.size * sparsity))
    if k:
        order = np.argsort(np.abs(flat), kind="stable")[:k]
        flat[order] = 0.0
    offset = 0
    for name, array in zip(names, arrays):
        size = array.size
        _set_initializer(pruned, name, flat[offset:offset + size].reshape(array.shape))
        offset += size
    return pruned, {
        "target_sparsity": sparsity,
        "numel": int(flat.size),
        "zero_count": int(np.count_nonzero(flat == 0)),
        "actual_zero_fraction": float(np.count_nonzero(flat == 0) / flat.size),
    }


def top_channels(energy, count):
    """Stable descending-energy indices, returned in original channel order."""
    values = np.asarray(energy, dtype=np.float64).ravel()
    if not 1 <= count <= values.size:
        raise ValueError(f"invalid channel count {count} for {values.size} channels")
    order = np.argsort(-values, kind="stable")
    return np.sort(order[:count])


def embedding_head_bindings(model):
    """Resolve the final Conv→PReLU→Conv→PReLU→Flatten→Gemm dependency chain."""
    producers = {output: node for node in model.graph.node for output in node.output}
    gemm = next(node for node in model.graph.node if node.op_type == "Gemm")
    flatten = producers[gemm.input[0]]
    out_prelu = producers[flatten.input[0]]
    out_conv = producers[out_prelu.input[0]]
    hidden_prelu = producers[out_conv.input[0]]
    hidden_conv = producers[hidden_prelu.input[0]]
    if (
        flatten.op_type != "Flatten"
        or out_prelu.op_type != "PRelu"
        or out_conv.op_type != "Conv"
        or hidden_prelu.op_type != "PRelu"
        or hidden_conv.op_type != "Conv"
    ):
        raise ValueError("unexpected embedding-head graph")
    return {
        "hidden_weight": hidden_conv.input[1],
        "hidden_bias": hidden_conv.input[2],
        "hidden_slope": hidden_prelu.input[1],
        "out_weight": out_conv.input[1],
        "out_bias": out_conv.input[2],
        "out_slope": out_prelu.input[1],
        "fc_weight": gemm.input[1],
        "fc_bias": gemm.input[2],
        "hidden_activation": hidden_prelu.output[0],
        "out_activation": out_prelu.output[0],
    }


def prune_embedding_head(model, keep_h, keep_k):
    """Structurally remove hidden/output channels from the final embedding head."""
    keep_h = np.asarray(keep_h, dtype=np.int64)
    keep_k = np.asarray(keep_k, dtype=np.int64)
    if not len(keep_h) or not len(keep_k):
        raise ValueError("must keep at least one channel")
    if np.any(np.diff(keep_h) <= 0) or np.any(np.diff(keep_k) <= 0):
        raise ValueError("channel indices must be unique and ascending")
    pruned = deepcopy(model)
    names = embedding_head_bindings(pruned)
    initializers = _initializers(pruned)
    arrays = {key: name for key, name in names.items() if not key.endswith("activation")}
    tensors = {key: numpy_helper.to_array(initializers[name]) for key, name in arrays.items()}
    hidden, out = tensors["hidden_weight"], tensors["out_weight"]
    fc_weight = tensors["fc_weight"]
    hidden_channels, out_channels = hidden.shape[0], out.shape[0]
    if np.any(keep_h >= hidden_channels) or np.any(keep_k >= out_channels):
        raise IndexError("channel index out of range")
    if tensors["hidden_slope"].shape[0] != hidden_channels or tensors["out_slope"].shape[0] != out_channels:
        raise ValueError("PReLU slope channel mismatch")
    spatial = fc_weight.shape[1] // out_channels
    if fc_weight.shape[1] != out_channels * spatial:
        raise ValueError("Gemm input is not channel-major flattened output")
    tensors["hidden_weight"] = hidden[keep_h]
    tensors["hidden_bias"] = tensors["hidden_bias"][keep_h]
    tensors["hidden_slope"] = tensors["hidden_slope"][keep_h]
    tensors["out_weight"] = out[keep_k][:, keep_h]
    tensors["out_bias"] = tensors["out_bias"][keep_k]
    tensors["out_slope"] = tensors["out_slope"][keep_k]
    columns = (keep_k[:, None] * spatial + np.arange(spatial)).ravel()
    tensors["fc_weight"] = fc_weight[:, columns]
    for key, value in tensors.items():
        _set_initializer(pruned, arrays[key], value)
    pruned.graph.ClearField("value_info")
    inferred = shape_inference.infer_shapes(pruned, strict_mode=True)
    onnx.checker.check_model(inferred, full_check=True)
    return inferred, {
        "keep_h": int(len(keep_h)),
        "keep_k": int(len(keep_k)),
        "kept_hidden_indices": keep_h.tolist(),
        "kept_output_indices": keep_k.tolist(),
        "flatten_dim": int(len(columns)),
    }
