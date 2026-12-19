"""Preregistered post-training pruning evaluation for MobileFaceNet.

Protocol: docs/02_软件与算法/prereg_pruning_20261218.md. Reuses the fixed person-disjoint
LFW split, aligned crops and evaluation helpers from quantization_eval.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference
from onnx.version_converter import convert_version
from onnxruntime.quantization import quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.model_pruning import (  # noqa: E402
    embedding_head_bindings,
    prune_embedding_head,
    top_channels,
    unstructured_prune,
)
import quantization_eval as q  # noqa: E402

OUT = ROOT / "outputs" / "pruning_20261218"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_pruning_20261218.md"
PRUNED_INT8 = "mobilefacenet_pruned_int8_qdq.onnx"
STRUCTURED = [(512, 56), (512, 48), (512, 40), (512, 32), (512, 24),
              (512, 16), (512, 8), (384, 32), (384, 16), (256, 32),
              (256, 16), (128, 16), (128, 8)]
SPARSITIES = [0.10, 0.30, 0.50, 0.70, 0.90]
TIME_CALLS = 1000
TIME_BLOCK = 100
WARM_CALLS = 50


def now_iso():
    return q.now_iso()


def write_json(path, payload):
    q.write_json(path, payload)


def parameter_count(model):
    return int(sum(int(np.prod(t.dims)) for t in model.graph.initializer))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def activation_energy(model_path, names, aligned_images, activation_names):
    """Mean over calibration images of per-channel spatial mean square."""
    model = onnx.load(str(model_path))
    inferred = shape_inference.infer_shapes(model, strict_mode=True)
    value_shapes = {value.name: value for value in inferred.graph.value_info}
    already = {value.name for value in model.graph.output}
    for name in activation_names:
        if name not in already:
            if name not in value_shapes:
                raise ValueError(f"missing shape for activation {name}")
            model.graph.output.append(copy.deepcopy(value_shapes[name]))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    totals = {name: None for name in activation_names}
    started = time.perf_counter()
    for i, name in enumerate(names, 1):
        values = session.run(activation_names, {input_name: q.preprocess(aligned_images[name])})
        for key, value in zip(activation_names, values):
            energy = np.mean(np.square(value[0].astype(np.float64)), axis=(1, 2))
            totals[key] = energy if totals[key] is None else totals[key] + energy
        if i % 250 == 0 or i == len(names):
            print(f"energy {i}/{len(names)} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    return {key: totals[key] / len(names) for key in activation_names}


def calibration_metrics(model_path, cal_files, aligned, plan, files_by_id, emb=None):
    if emb is None:
        emb = q.embed_all(model_path, cal_files, aligned)
    emb_map = {name: emb[i].astype(np.float32) for i, name in enumerate(cal_files)}
    rows = q.top_rows(emb_map, plan, files_by_id, "calibration")
    try:
        tau = q.choose_tau(rows)
        return emb, rows, tau, q.summarize(rows, tau["tau"])
    except RuntimeError as error:
        if str(error) != "empty threshold grid":
            raise
        return emb, rows, None, unthresholded_summary(rows)


def unthresholded_summary(rows):
    known = [row for row in rows if row["role"] == "known"]
    correct = sum(row["top1_correct"] for row in known)
    return {
        "closed_set_top1_correct": correct,
        "closed_set_top1": correct / len(known),
        "threshold_tau": None,
        "tar_correct_accept": None, "tar": None, "unknown_accept": None, "far": None,
        "calibration_threshold_status": "no_feasible_tau_at_FAR_le_0.05",
        "unknown_n": len(rows) - len(known),
    }


def make_structured(source_model, path, hidden_count, output_count, hidden_order, output_order):
    keep_h = np.sort(hidden_order[:hidden_count])
    keep_k = np.sort(output_order[:output_count])
    pruned, info = prune_embedding_head(source_model, keep_h, keep_k)
    onnx.save(pruned, str(path))
    return info


def quantize_selected(source_path, out, cal_files, aligned):
    prepared = out / "mobilefacenet_pruned_prepared_fp32.onnx"
    converted = out / "mobilefacenet_pruned_opset13.onnx"
    target = out / PRUNED_INT8
    quant_pre_process(str(source_path), str(prepared), skip_symbolic_shape=True)
    model = onnx.load(str(prepared))
    source_opset = int(model.opset_import[0].version)
    model = convert_version(model, 13)
    onnx.save(model, str(converted))
    input_name = model.graph.input[0].name
    started = time.perf_counter()
    quantize_static(
        str(converted), str(target),
        q.CalibrationReader(cal_files, aligned, input_name),
        quant_format=q.QuantFormat.QDQ, per_channel=True,
        activation_type=q.QuantType.QUInt8, weight_type=q.QuantType.QInt8,
        calibrate_method=q.CalibrationMethod.MinMax,
    )
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    return {
        "created": now_iso(),
        "source_model": str(source_path.relative_to(ROOT)),
        "source_sha256": q.sha256(source_path),
        "source_size_bytes": source_path.stat().st_size,
        "source_opset": source_opset,
        "quantized_model": str(target.relative_to(ROOT)),
        "quantized_sha256": q.sha256(target),
        "quantized_size_bytes": target.stat().st_size,
        "method": "ONNX Runtime static post-training quantization",
        "quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
        "per_channel": True, "calibration_method": "MinMax",
        "calibration_images": len(cal_files),
        "input_name": session.get_inputs()[0].name,
        "input_shape": str(session.get_inputs()[0].shape),
        "opset_after_upgrade": 13,
        "quantize_seconds": round(time.perf_counter() - started, 3),
        "providers": session.get_providers(),
    }


def cosine_stats(reference, candidate):
    cosine = np.clip(np.sum(reference * candidate, axis=1), -1.0, 1.0)
    return {
        "n": int(len(cosine)), "cosine_mean": float(cosine.mean()),
        "cosine_min": float(cosine.min()), "cosine_p05": float(np.quantile(cosine, 0.05)),
        "cosine_median": float(np.median(cosine)),
        "fraction_cos_ge_0.99": float((cosine >= 0.99).mean()),
    }


def benchmark(models, files, aligned, out):
    """Four-model balanced rotation, same in-memory embedding segment as prior work."""
    embedders = {label: FaceEmbedder(path) for label, path in models.items()}
    labels = list(embedders)
    init_seconds = {label: None for label in labels}
    for label, path in models.items():
        started = time.perf_counter()
        FaceEmbedder(path)
        init_seconds[label] = round(time.perf_counter() - started, 6)
    for i in range(WARM_CALLS):
        image = aligned[files[i % len(files)]]
        for embedder in embedders.values():
            embedder.embed(image)
    timings = {label: [] for label in labels}
    records = []
    for block_start in range(0, TIME_CALLS, TIME_BLOCK):
        block = block_start // TIME_BLOCK
        shifted = labels[block % len(labels):] + labels[:block % len(labels)]
        order = list(reversed(shifted)) if (block // len(labels)) % 2 else shifted
        for label in order:
            for i in range(block_start, min(block_start + TIME_BLOCK, TIME_CALLS)):
                source = files[i % len(files)]
                start = time.perf_counter_ns()
                embedders[label].embed(aligned[source])
                ms = (time.perf_counter_ns() - start) / 1e6
                timings[label].append(ms)
                records.append({"model": label, "call": i, "source": source, "latency_ms": f"{ms:.6f}"})
    write_rows(out / "embed_latency_frames.csv", records)
    return {
        "protocol": {
            "calls_per_model": TIME_CALLS, "block_calls": TIME_BLOCK,
            "warmup_calls_per_model": WARM_CALLS,
            "order": "10 blocks of 100; four models rotate by block, odd 4-block groups reversed",
            "segment": "FaceEmbedder.embed on in-memory aligned 112x112 BGR crops only",
            "threads": "ONNX Runtime defaults (CPUExecutionProvider)",
        },
        "models": {
            label: {**q.latency_stats(timings[label]), "session_init_s": init_seconds[label]}
            for label in labels
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=q.PARQUET)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if (out / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite existing results: {out / 'results.json'}")
    out.mkdir(parents=True, exist_ok=True)
    structured_dir = out / "structured"
    unstructured_dir = out / "unstructured"
    structured_dir.mkdir(exist_ok=True)
    unstructured_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    prereg_sha = q.sha256(PREREG)
    source = onnx.load(str(q.EMB_MODEL))
    source_bytes = q.EMB_MODEL.stat().st_size
    source_sha = q.sha256(q.EMB_MODEL)
    source_params = parameter_count(source)
    print(f"prereg {prereg_sha} source_params={source_params} bytes={source_bytes}", flush=True)
    plan, files_by_id, needed, digest = q.prepare_plan(args.parquet)
    aligned = q.load_aligned(args.parquet, needed, digest, q.OUT)
    cal_names = sorted(n for n, p in plan.items() if p["split"] == "calibration")
    test_names = sorted(n for n, p in plan.items() if p["split"] == "test")
    cal_files = sorted(f for n in cal_names for f in files_by_id[n][:4])
    test_files = sorted(f for n in test_names for f in files_by_id[n][:4])
    if not (len(cal_files) == 1220 and len(test_files) == 1220 and len(needed) == 2440):
        raise AssertionError("unexpected fixed split counts")
    existing = np.load(q.OUT / "embeddings.npz", allow_pickle=False)
    if existing["files"].tolist() != needed:
        raise AssertionError("existing FP32/INT8 embedding file order differs")
    fp32_emb = existing["fp32"].astype(np.float32)
    int8_emb = existing["int8"].astype(np.float32)
    fp32_map = {name: fp32_emb[i] for i, name in enumerate(needed)}
    fp32_cal_rows = q.top_rows(fp32_map, plan, files_by_id, "calibration")
    fp32_cal_tau = q.choose_tau(fp32_cal_rows)
    fp32_cal_sum = q.summarize(fp32_cal_rows, fp32_cal_tau["tau"])
    fp32_test_rows = q.top_rows(fp32_map, plan, files_by_id, "test")
    fp32_test_sum = q.summarize(fp32_test_rows, fp32_cal_tau["tau"])
    prior = json.loads((q.OUT / "results.json").read_text(encoding="utf-8"))
    if fp32_test_sum["closed_set_top1_correct"] != prior["metrics"]["fp32"]["test"]["closed_set_top1_correct"]:
        raise AssertionError("baseline not reproducible from saved embeddings")
    baseline = {
        "calibration": {"threshold_calibrated": fp32_cal_tau, "summary": fp32_cal_sum},
        "test": fp32_test_sum,
    }
    print("FP32 cal", fp32_cal_sum["closed_set_top1_correct"], fp32_cal_sum["tar_correct_accept"],
          "test", fp32_test_sum["closed_set_top1_correct"], fp32_test_sum["tar_correct_accept"], flush=True)

    print("collecting calibrated channel activation energy", flush=True)
    bindings = embedding_head_bindings(source)
    activation_names = [bindings["hidden_activation"], bindings["out_activation"]]
    energy = activation_energy(q.EMB_MODEL, cal_files, aligned, activation_names)
    hidden_energy = energy[bindings["hidden_activation"]]
    output_energy = energy[bindings["out_activation"]]
    hidden_order = np.argsort(-hidden_energy, kind="stable")
    output_order = np.argsort(-output_energy, kind="stable")
    np.savez_compressed(out / "channel_importance.npz",
                        hidden_energy=hidden_energy, output_energy=output_energy,
                        hidden_order=hidden_order, output_order=output_order,
                        calibration_files=np.asarray(cal_files))
    print("channel energy computed", flush=True)

    structured_rows = []
    structured_embeddings = {}
    for candidate_index, (hidden, output) in enumerate(STRUCTURED):
        candidate_id = f"structured_H{hidden}_K{output}"
        path = structured_dir / f"{candidate_id}.onnx"
        info = make_structured(source, path, hidden, output, hidden_order, output_order)
        emb, _, tau, summary = calibration_metrics(path, cal_files, aligned, plan, files_by_id)
        structured_embeddings[candidate_id] = emb
        tau_value = None if tau is None else tau["tau"]
        tar_drop = None if summary.get("tar") is None else (fp32_cal_sum["tar"] - summary["tar"]) * 100
        row = {
            "candidate_id": candidate_id, "candidate_order": candidate_index,
            "hidden_channels": hidden, "output_channels": output,
            "model_path": str(path.relative_to(ROOT)), "model_sha256": q.sha256(path),
            "model_size_bytes": path.stat().st_size, "parameter_count": parameter_count(onnx.load(str(path))),
            "flatten_dim": info["flatten_dim"],
            "closed_set_top1_correct": summary["closed_set_top1_correct"],
            "closed_set_top1": summary["closed_set_top1"],
            "tar_correct_accept": summary.get("tar_correct_accept"), "tar": summary.get("tar"),
            "unknown_accept": summary.get("unknown_accept"), "far": summary.get("far"),
            "threshold_tau": tau_value,
            "top1_drop_pp": (fp32_cal_sum["closed_set_top1"] - summary["closed_set_top1"]) * 100,
            "tar_drop_pp": tar_drop,
        }
        row["calibration_gate_pass"] = bool(
            tar_drop is not None and row["top1_drop_pp"] <= 1.0 + 1e-9 and tar_drop <= 1.0 + 1e-9)
        row["calibration_threshold_status"] = summary.get("calibration_threshold_status", "ok")
        row["size_reduction_pct_vs_fp32"] = (1 - row["model_size_bytes"] / source_bytes) * 100
        structured_rows.append(row)
        write_json(out / "calibration_sweep.partial.json", {"structured": structured_rows})
        far_text = "NA" if row["far"] is None else f"{row['far']:.4f}"
        print(f"structured {candidate_id}: top1={summary['closed_set_top1_correct']}/306 "
              f"tar={summary.get('tar_correct_accept')}/306 far={far_text} bytes={row['model_size_bytes']} "
              f"gate={row['calibration_gate_pass']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    qualified = [row for row in structured_rows if row["calibration_gate_pass"]]
    selected = min(qualified, key=lambda row: (row["model_size_bytes"], row["candidate_order"])) if qualified else None
    selection = {
        "rule": "calibration top1 and TAR drop <= 1.00 pp; choose minimum ONNX bytes, ties by prereg order",
        "qualified_ids": [row["candidate_id"] for row in qualified],
        "selected": selected,
        "structured_calibration_sweep": structured_rows,
    }
    write_json(out / "selection.json", selection)
    print("SELECTED", None if selected is None else selected["candidate_id"], flush=True)

    unstructured_rows = []
    for s in SPARSITIES:
        candidate_id = f"unstructured_S{int(round(s * 100)):02d}"
        path = unstructured_dir / f"{candidate_id}.onnx"
        pruned, stats = unstructured_prune(source, s)
        onnx.save(pruned, str(path))
        emb = q.embed_all(path, needed, aligned)
        emb_map = {name: emb[i].astype(np.float32) for i, name in enumerate(needed)}
        cal_rows = q.top_rows(emb_map, plan, files_by_id, "calibration")
        test_rows = q.top_rows(emb_map, plan, files_by_id, "test")
        try:
            tau = q.choose_tau(cal_rows)
            cal_sum = q.summarize(cal_rows, tau["tau"])
            test_sum = q.summarize(test_rows, tau["tau"])
        except RuntimeError as error:
            if str(error) != "empty threshold grid":
                raise
            tau = None
            cal_sum = unthresholded_summary(cal_rows)
            test_sum = unthresholded_summary(test_rows)
        row = {
            "candidate_id": candidate_id, "requested_sparsity": s,
            "zero_count": stats["zero_count"], "actual_zero_fraction": stats["actual_zero_fraction"],
            "model_path": str(path.relative_to(ROOT)), "model_sha256": q.sha256(path),
            "model_size_bytes": path.stat().st_size,
            "calibration": {"threshold_calibrated": tau, "summary": cal_sum},
            "test": test_sum,
        }
        unstructured_rows.append(row)
        write_json(out / "calibration_sweep.partial.json", {"structured": structured_rows, "unstructured": unstructured_rows})
        print(f"unstructured {s:.2f}: top1={cal_sum['closed_set_top1_correct']}/306 -> "
              f"{test_sum['closed_set_top1_correct']}/306 tar={test_sum.get('tar_correct_accept')}/306 "
              f"zero={stats['zero_count']}/{stats['numel']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    write_rows(out / "structured_calibration_sweep.csv", [
        {**{k: row[k] for k in ("candidate_id", "hidden_channels", "output_channels", "model_size_bytes",
                                "parameter_count", "closed_set_top1_correct", "closed_set_top1", "tar",
                                "far", "top1_drop_pp", "tar_drop_pp", "calibration_gate_pass")}}
        for row in structured_rows
    ])
    write_rows(out / "unstructured_sweep.csv", [{
        "candidate_id": row["candidate_id"], "requested_sparsity": row["requested_sparsity"],
        "zero_count": row["zero_count"], "actual_zero_fraction": row["actual_zero_fraction"],
        "model_size_bytes": row["model_size_bytes"],
        "calibration_top1_correct": row["calibration"]["summary"]["closed_set_top1_correct"],
        "calibration_top1": row["calibration"]["summary"]["closed_set_top1"],
        "calibration_tar": row["calibration"]["summary"].get("tar"),
        "test_top1_correct": row["test"]["closed_set_top1_correct"],
        "test_top1": row["test"]["closed_set_top1"], "test_tar": row["test"].get("tar"),
        "test_far": row["test"].get("far"), "threshold_tau": row["test"]["threshold_tau"],
    } for row in unstructured_rows])

    results = {
        "status": "completed", "finished": None, "started": now_iso(),
        "scope": "Post-training pruning of frozen MobileFaceNet only. No retraining, detector/alignment unchanged.",
        "prereg": {"path": str(PREREG.relative_to(ROOT)), "sha256": prereg_sha},
        "protocol": {"parquet_sha256": digest, "identities": len(plan), "images": len(needed),
                     "calibration_identities": len(cal_names), "test_identities": len(test_names),
                     "calibration_images": len(cal_files), "test_images": len(test_files),
                     "queries": "per identity imgs[2:4]; prototypes from imgs[0:2]", "alpha": q.ALPHA},
        "source_model": {"path": str(q.EMB_MODEL.relative_to(ROOT)), "sha256": source_sha,
                         "size_bytes": source_bytes, "parameter_count": source_params},
        "baseline_fp32": baseline,
        "channel_importance": {
            "method": "mean over calibration images of per-channel spatial mean-square activation",
            "hidden_activation": bindings["hidden_activation"], "output_activation": bindings["out_activation"],
            "hidden_top10_indices": hidden_order[:10].tolist(),
            "output_top10_indices": output_order[:10].tolist(),
            "energy_npz": "channel_importance.npz",
        },
        "structured": selection,
        "unstructured": unstructured_rows,
        "selected_evaluation": None, "quantized_pruned": None, "efficiency": None, "decision": None,
    }
    if selected is None:
        results["status"] = "no_structured_candidate_passed_calibration_gate"
        results["finished"] = now_iso()
        write_json(out / "results.json", results)
        print("no candidate passed; no test set used for structured pruning", flush=True)
        return

    selected_path = ROOT / selected["model_path"]
    selected_cal_emb = structured_embeddings[selected["candidate_id"]]
    selected_test_emb = q.embed_all(selected_path, test_files, aligned)
    selected_test_map = {name: selected_test_emb[i].astype(np.float32) for i, name in enumerate(test_files)}
    selected_test_rows = q.top_rows(selected_test_map, plan, files_by_id, "test")
    selected_tau = selected["threshold_tau"]
    selected_test_sum = q.summarize(selected_test_rows, selected_tau)
    selected_cal_rows = q.top_rows(
        {name: selected_cal_emb[i].astype(np.float32) for i, name in enumerate(cal_files)},
        plan, files_by_id, "calibration")
    write_rows(out / "per_query_pruned_calibration.csv", selected_cal_rows)
    write_rows(out / "per_query_pruned_test.csv", selected_test_rows)
    # Query by name: calibration/test files are interleaved in `needed`.
    selected_by_name = {name: selected_cal_emb[i] for i, name in enumerate(cal_files)}
    selected_by_name.update({name: selected_test_emb[i] for i, name in enumerate(test_files)})
    selected_all = np.stack([selected_by_name[name] for name in needed]).astype(np.float32)
    fidelity = cosine_stats(fp32_emb, selected_all)
    print("selected test", selected_test_sum["closed_set_top1_correct"], selected_test_sum["tar_correct_accept"],
          selected_test_sum["unknown_accept"], "fidelity", fidelity, flush=True)

    results["selected_evaluation"] = {
        "candidate": selected,
        "calibration": {"threshold_calibrated": selected_tau,
                        "summary": q.summarize(selected_cal_rows, selected_tau)},
        "test": selected_test_sum,
        "test_top1_drop_pp": (fp32_test_sum["closed_set_top1"] - selected_test_sum["closed_set_top1"]) * 100,
        "test_tar_drop_pp": (fp32_test_sum["tar"] - selected_test_sum["tar"]) * 100,
        "embedding_fidelity_vs_fp32": fidelity,
    }

    print("quantizing selected pruned model to static INT8", flush=True)
    quant_config = quantize_selected(selected_path, out, cal_files, aligned)
    write_json(out / "pruned_quantization_config.json", quant_config)
    int8_pruned_path = out / PRUNED_INT8
    int8_pruned_emb_all = q.embed_all(int8_pruned_path, needed, aligned)
    int8_pruned_by_name = {name: int8_pruned_emb_all[i].astype(np.float32) for i, name in enumerate(needed)}
    int8_pruned_cal_rows = q.top_rows(int8_pruned_by_name, plan, files_by_id, "calibration")
    int8_pruned_tau = q.choose_tau(int8_pruned_cal_rows)
    int8_pruned_test_rows = q.top_rows(int8_pruned_by_name, plan, files_by_id, "test")
    int8_pruned_cal = q.summarize(int8_pruned_cal_rows, int8_pruned_tau["tau"])
    int8_pruned_test = q.summarize(int8_pruned_test_rows, int8_pruned_tau["tau"])
    write_rows(out / "per_query_pruned_int8_calibration.csv", int8_pruned_cal_rows)
    write_rows(out / "per_query_pruned_int8_test.csv", int8_pruned_test_rows)
    results["quantized_pruned"] = {
        "config": quant_config,
        "calibration": {"threshold_calibrated": int8_pruned_tau, "summary": int8_pruned_cal},
        "test": int8_pruned_test,
        "embedding_fidelity_to_pruned_fp32": cosine_stats(selected_all, int8_pruned_emb_all),
        "embedding_fidelity_to_original_fp32": cosine_stats(fp32_emb, int8_pruned_emb_all),
    }
    np.savez_compressed(out / "embeddings_selected.npz", files=np.asarray(needed),
                        fp32=fp32_emb, structured_fp32=selected_all, pruned_int8=int8_pruned_emb_all)
    print("pruned_int8 test", int8_pruned_test["closed_set_top1_correct"], int8_pruned_test["tar_correct_accept"],
          int8_pruned_test["unknown_accept"], flush=True)

    print("benchmarking four embedders", flush=True)
    models_for_bench = {
        "fp32": q.EMB_MODEL, "structured_fp32": selected_path,
        "original_int8": q.OUT / "mobilefacenet_int8_qdq.onnx", "pruned_int8": int8_pruned_path,
    }
    efficiency = benchmark(models_for_bench, test_files, aligned, out)
    results["efficiency"] = efficiency
    fp_t = fp32_test_sum
    sel_t = selected_test_sum
    fp_p = efficiency["models"]["fp32"]
    sel_p = efficiency["models"]["structured_fp32"]
    decision = {
        "calibration_gate_pass": True,
        "closed_set_top1_drop_pp": (fp_t["closed_set_top1"] - sel_t["closed_set_top1"]) * 100,
        "size_reduction_pct_vs_fp32": (1 - selected["model_size_bytes"] / source_bytes) * 100,
        "embedding_mean_latency_change_pct_vs_fp32": (sel_p["mean_ms"] / fp_p["mean_ms"] - 1) * 100,
        "quality_gate_drop_le_1pp": bool((fp_t["closed_set_top1"] - sel_t["closed_set_top1"]) * 100 <= 1.0 + 1e-9),
        "size_improved": bool(selected["model_size_bytes"] < source_bytes),
        "latency_improved": bool(sel_p["mean_ms"] < fp_p["mean_ms"]),
    }
    decision["efficiency_gate_size_or_latency_improved"] = bool(decision["size_improved"] or decision["latency_improved"])
    decision["passes_primary_gates"] = bool(decision["quality_gate_drop_le_1pp"] and decision["efficiency_gate_size_or_latency_improved"])
    decision["recommend_direct_replacement"] = bool(decision["passes_primary_gates"])
    results["decision"] = decision
    results["finished"] = now_iso()
    results["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    results["environment"] = {"onnx": onnx.__version__, "onnxruntime": ort.__version__,
                              "numpy": np.__version__, "python": sys.version}
    write_json(out / "results.json", results)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
