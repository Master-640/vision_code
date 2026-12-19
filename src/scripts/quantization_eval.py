"""Static INT8 quantization and held-out evaluation of the GlassID embedder.

Protocol: docs/02_软件与算法/prereg_emergency_20261217.md. Only the frozen embedder is
quantized; detection/alignment and the evaluation split stay unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
from onnx.version_converter import convert_version
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import EMB_MODEL  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
import study_reliability as old  # noqa: E402

PARQUET = ROOT / "data" / "lfw_full.parquet"
OUT = ROOT / "outputs" / "quantization"
ALPHA = 0.05
TAUS = np.round(np.arange(0.05, 0.9001, 0.005), 3)
TIME_CALLS = 1000
TIME_BLOCK = 100
WARM_CALLS = 50


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def prepare_plan(parquet: Path) -> tuple[dict, dict[str, list[str]], list[str], str]:
    table = pq.read_table(parquet, columns=["filename"])
    filenames = table.column("filename").to_pylist()
    cats = Counter(f.rsplit("_", 1)[0] for f in filenames)
    plan, _ = old.build_plan(cats)
    files_by_id: dict[str, list[str]] = defaultdict(list)
    for fname in sorted(filenames):
        name = fname.rsplit("_", 1)[0]
        if name in plan:
            files_by_id[name].append(fname)
    needed = sorted({f for n in plan for f in files_by_id[n][:4]})
    return plan, files_by_id, needed, sha256(parquet)


def load_aligned(parquet: Path, needed: list[str], digest: str, out: Path) -> dict[str, np.ndarray]:
    cache = out / "aligned_core_4.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if data["files"].tolist() == needed and str(data["parquet_sha256"].item()) == digest:
            images = data["images"]
            print("loaded aligned cache", cache, len(needed), flush=True)
            return {name: images[i] for i, name in enumerate(needed)}
        raise RuntimeError(f"aligned cache mismatch: {cache}")
    table = pq.read_table(parquet)
    rows = dict(zip(table.column("filename").to_pylist(), table.column("image").to_pylist()))
    detector = FaceDetector()
    arrays: list[np.ndarray] = []
    failed: list[str] = []
    started = time.perf_counter()
    for i, name in enumerate(needed, 1):
        img = cv2.imdecode(np.frombuffer(rows[name]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        faces = detector.detect(img) if img is not None else []
        if not faces:
            failed.append(name)
            continue
        face = max(faces, key=lambda x: int(x["bbox"][2]) * int(x["bbox"][3]))
        arrays.append(align_face(img, face["landmarks"]))
        if i % 250 == 0 or i == len(needed):
            print(f"aligned {i}/{len(needed)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    if failed:
        raise RuntimeError(f"face detection failed for preregistered images: {failed}")
    if len(arrays) != len(needed):
        raise AssertionError("aligned count mismatch")
    np.savez_compressed(cache, files=np.asarray(needed), images=np.stack(arrays),
                        parquet_sha256=np.asarray(digest))
    return {name: arrays[i] for i, name in enumerate(needed)}


def preprocess(aligned_bgr: np.ndarray) -> np.ndarray:
    img = aligned_bgr.astype(np.float32)
    img = (img - 127.5) / 127.5
    return img.transpose(2, 0, 1)[None, ...]


class CalibrationReader(CalibrationDataReader):
    def __init__(self, names: list[str], aligned: dict[str, np.ndarray], input_name: str) -> None:
        self.names = names
        self.aligned = aligned
        self.input_name = input_name
        self.index = 0

    def get_next(self):
        if self.index >= len(self.names):
            return None
        name = self.names[self.index]
        self.index += 1
        return {self.input_name: preprocess(self.aligned[name])}

    def rewind(self) -> None:
        self.index = 0


def make_quantized_model(cal_names: list[str], aligned: dict[str, np.ndarray], out: Path) -> dict:
    source = EMB_MODEL
    prepared = out / "mobilefacenet_prepared_fp32.onnx"
    converted = out / "mobilefacenet_prepared_opset13.onnx"
    target = out / "mobilefacenet_int8_qdq.onnx"
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    model = onnx.load(str(prepared))
    source_opset = int(model.opset_import[0].version)
    model = convert_version(model, 13)
    onnx.save(model, str(converted))
    input_name = model.graph.input[0].name
    started = time.perf_counter()
    quantize_static(
        str(converted), str(target), CalibrationReader(cal_names, aligned, input_name),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    quantize_s = time.perf_counter() - started
    # Fail early if the generated graph cannot be loaded.
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    config = {
        "created": now_iso(),
        "source_model": str(source.relative_to(ROOT)),
        "source_sha256": sha256(source),
        "source_size_bytes": source.stat().st_size,
        "source_opset": source_opset,
        "quantized_model": str(target.relative_to(ROOT)),
        "quantized_sha256": sha256(target),
        "quantized_size_bytes": target.stat().st_size,
        "method": "ONNX Runtime static post-training quantization",
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": True,
        "calibration_method": "MinMax",
        "calibration_images": len(cal_names),
        "input_name": session.get_inputs()[0].name,
        "input_shape": str(shape),
        "opset_after_upgrade": 13,
        "quantize_seconds": round(quantize_s, 3),
        "providers": session.get_providers(),
    }
    return config


def embed_all(model_path: Path, names: list[str], aligned: dict[str, np.ndarray]) -> np.ndarray:
    embedder = FaceEmbedder(model_path)
    return np.stack([embedder.embed(aligned[name]) for name in names]).astype(np.float32)


def top_rows(emb_map: dict[str, np.ndarray], plan: dict, files_by_id: dict[str, list[str]],
             split: str) -> list[dict]:
    names = sorted(n for n, p in plan.items() if p["split"] == split)
    known = [n for n in names if plan[n]["known"]]
    protos = {}
    for name in known:
        refs = [old.normalize(emb_map[f]) for f in files_by_id[name][:2]]
        protos[name] = old.normalize(np.mean(refs, axis=0))
    gallery_names = sorted(protos)
    gallery = np.stack([protos[n] for n in gallery_names])
    rows: list[dict] = []
    for name in names:
        is_known = bool(plan[name]["known"])
        for frame, fname in enumerate(files_by_id[name][2:4]):
            vec = old.normalize(emb_map[fname])
            scores = gallery @ vec
            order = np.argsort(-scores, kind="stable")
            top1 = gallery_names[int(order[0])]
            rows.append({
                "split": split, "identity": name, "role": "known" if is_known else "unknown",
                "frame": frame, "source": fname, "top1": top1,
                "top1_correct": bool(is_known and top1 == name),
                "score_top1": float(scores[order[0]]),
                "score_top2": float(scores[order[1]]),
                "margin": float(scores[order[0]] - scores[order[1]]),
            })
    return rows


def choose_tau(rows: list[dict], alpha: float = ALPHA) -> dict:
    score = np.asarray([r["score_top1"] for r in rows])
    known = np.asarray([r["role"] == "known" for r in rows])
    correct = np.asarray([r["top1_correct"] for r in rows])
    best = None
    best_key = None
    for tau in TAUS:
        accepted = score >= tau
        far = float(accepted[~known].mean())
        if far > alpha + 1e-12:
            continue
        kc = int((accepted & known & correct).sum())
        ua = int((accepted & ~known).sum())
        key = (kc, -ua, float(tau))
        if best_key is None or key > best_key:
            best_key = key
            best = {"tau": float(tau), "known_correct_accept": kc, "unknown_accept": ua,
                    "calibration_far": far, "alpha": alpha}
    if best is None:
        raise RuntimeError("empty threshold grid")
    return best


def summarize(rows: list[dict], tau: float) -> dict:
    known = [r for r in rows if r["role"] == "known"]
    unknown = [r for r in rows if r["role"] == "unknown"]
    hk = sum(r["top1_correct"] for r in known)
    ac = [r for r in rows if r["score_top1"] >= tau]
    kc = sum(r["top1_correct"] for r in ac if r["role"] == "known")
    kw = sum((not r["top1_correct"]) for r in ac if r["role"] == "known")
    ua = sum(r["role"] == "unknown" for r in ac)
    nk, nu = len(known), len(unknown)
    return {
        "known_n": nk, "unknown_n": nu,
        "closed_set_top1_correct": hk,
        "closed_set_top1": hk / nk, "closed_set_top1_wilson95": old.wilson(hk, nk),
        "threshold_tau": tau,
        "tar_correct_accept": kc, "known_wrong_accept": kw, "known_other": nk - kc - kw,
        "unknown_accept": ua,
        "tar": kc / nk, "tar_wilson95": old.wilson(kc, nk),
        "far": ua / nu, "far_wilson95": old.wilson(ua, nu),
        "precision": kc / (kc + kw + ua) if kc + kw + ua else None,
        "coverage": (kc + kw + ua) / (nk + nu),
    }


def latency_stats(a: list[float]) -> dict:
    arr = np.asarray(a, dtype=np.float64)
    q = np.quantile(arr, [0.5, 0.95, 0.99])
    return {
        "n": len(a), "mean_ms": float(arr.mean()), "std_ms": float(arr.std()),
        "min_ms": float(arr.min()), "p50_ms": float(q[0]), "p95_ms": float(q[1]),
        "p99_ms": float(q[2]), "max_ms": float(arr.max()),
        "serial_throughput_img_s": len(a) / (arr.sum() / 1000.0),
    }


def benchmark_embedders(fp_path: Path, int8_path: Path, files: list[str],
                        aligned: dict[str, np.ndarray], out: Path) -> dict:
    t0 = time.perf_counter()
    fp = FaceEmbedder(fp_path)
    fp_init = time.perf_counter() - t0
    t0 = time.perf_counter()
    q = FaceEmbedder(int8_path)
    q_init = time.perf_counter() - t0
    for i in range(WARM_CALLS):
        a = aligned[files[i % len(files)]]
        fp.embed(a)
        q.embed(a)
    fp_ms: list[float] = []
    q_ms: list[float] = []
    records: list[dict] = []
    block_models = [("fp32", fp), ("int8", q)]
    for block_start in range(0, TIME_CALLS, TIME_BLOCK):
        order = block_models if (block_start // TIME_BLOCK) % 2 == 0 else list(reversed(block_models))
        for label, model in order:
            for i in range(block_start, min(block_start + TIME_BLOCK, TIME_CALLS)):
                name = files[i % len(files)]
                a = aligned[name]
                t0 = time.perf_counter_ns()
                model.embed(a)
                ms = (time.perf_counter_ns() - t0) / 1e6
                (fp_ms if label == "fp32" else q_ms).append(ms)
                records.append({"model": label, "call": i, "source": name, "latency_ms": f"{ms:.6f}"})
    with (out / "embed_latency_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    return {
        "protocol": {"calls_per_model": TIME_CALLS, "block_calls": TIME_BLOCK,
                     "warmup_calls_per_model": WARM_CALLS,
                     "order": "10 blocks of 100 calls; FP32/INT8 order alternates by block",
                     "segment": "FaceEmbedder.embed on in-memory aligned 112x112 BGR crops only",
                     "threads": "ONNX Runtime defaults (CPUExecutionProvider)"},
        "fp32": {**latency_stats(fp_ms), "session_init_s": fp_init},
        "int8": {**latency_stats(q_ms), "session_init_s": q_init},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite existing results: {out / 'results.json'}")
    plan, files_by_id, needed, digest = prepare_plan(args.parquet)
    print("core identities", len(plan), "images", len(needed), "parquet", digest, flush=True)
    aligned = load_aligned(args.parquet, needed, digest, out)
    cal_files = sorted(f for n, p in plan.items() if p["split"] == "calibration"
                       for f in files_by_id[n][:4])
    test_files = sorted(f for n, p in plan.items() if p["split"] == "test"
                        for f in files_by_id[n][:4])

    print("quantizing on", len(cal_files), "calibration crops", flush=True)
    config = make_quantized_model(cal_files, aligned, out)
    write_json(out / "quantization_config.json", config)
    print("quantized model", config["quantized_size_bytes"], "bytes in", config["quantize_seconds"], "s", flush=True)

    print("computing FP32 and INT8 embeddings", flush=True)
    fp_emb = embed_all(EMB_MODEL, needed, aligned)
    q_emb = embed_all(out / "mobilefacenet_int8_qdq.onnx", needed, aligned)
    np.savez_compressed(out / "embeddings.npz", files=np.asarray(needed),
                        fp32=fp_emb.astype(np.float32), int8=q_emb.astype(np.float32))
    fp_map = {name: fp_emb[i] for i, name in enumerate(needed)}
    q_map = {name: q_emb[i].astype(np.float32) for i, name in enumerate(needed)}

    # The original study cached these same FP32 embeddings. Recomputing from the
    # aligned cache checks that our crops reproduce the earlier backbone path.
    old_cache = np.load(ROOT / "outputs" / "reliability" / "lfw480_embeddings.npz", allow_pickle=False)
    old_files = old_cache["files"].tolist()
    old_rows = {name: i for i, name in enumerate(old_files)}
    overlap = [name for name in needed if name in old_rows]
    max_abs = float(max(np.max(np.abs(fp_map[name] - old_cache["embeddings"][old_rows[name]])) for name in overlap))
    consistency = {"old_cache_files": len(old_files), "overlap": len(overlap),
                   "max_abs_diff_fp32_recomputed_vs_old_cache": max_abs,
                   "identical_within_1e-5": bool(max_abs <= 1e-5)}

    cos = np.sum(fp_emb * q_emb, axis=1)
    cos = np.clip(cos, -1.0, 1.0)
    fidelity = {
        "n": int(len(cos)), "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min()),
        "cosine_p05": float(np.quantile(cos, 0.05)), "cosine_median": float(np.median(cos)),
        "fraction_cos_ge_0.99": float((cos >= 0.99).mean()),
    }

    analyses: dict[str, dict] = {}
    all_rows: dict[str, dict[str, list[dict]]] = {}
    for model, emb_map in (("fp32", fp_map), ("int8", q_map)):
        cal_rows = top_rows(emb_map, plan, files_by_id, "calibration")
        test_rows = top_rows(emb_map, plan, files_by_id, "test")
        threshold = choose_tau(cal_rows)
        analyses[model] = {"threshold_calibrated": threshold,
                           "calibration": summarize(cal_rows, threshold["tau"]),
                           "test": summarize(test_rows, threshold["tau"])}
        all_rows[model] = {"calibration": cal_rows, "test": test_rows}
        for split, rows in all_rows[model].items():
            with (out / f"per_query_{model}_{split}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        print(model, json.dumps(analyses[model]["test"], ensure_ascii=False), flush=True)

    # Top-1 predictions (argmax) agreement, for both calibration and held-out test.
    agreement = {}
    for split in ("calibration", "test"):
        a = all_rows["fp32"][split]
        b = all_rows["int8"][split]
        agreement[split] = {
            "all_query_top1_same": sum(x["top1"] == y["top1"] for x, y in zip(a, b)) / len(a),
            "known_query_top1_same": sum(x["top1"] == y["top1"] for x, y in zip(a, b)
                                          if x["role"] == "known")
            / sum(x["role"] == "known" for x in a),
        }

    print("timing FP32 vs INT8 embeddings", flush=True)
    perf = benchmark_embedders(EMB_MODEL, out / "mobilefacenet_int8_qdq.onnx", test_files, aligned, out)
    fp_t = analyses["fp32"]["test"]
    q_t = analyses["int8"]["test"]
    fp_p = perf["fp32"]
    q_p = perf["int8"]
    decision = {
        "closed_set_top1_drop_pp": (fp_t["closed_set_top1"] - q_t["closed_set_top1"]) * 100,
        "size_reduction_pct": (1 - config["quantized_size_bytes"] / config["source_size_bytes"]) * 100,
        "embedding_mean_latency_change_pct": (q_p["mean_ms"] / fp_p["mean_ms"] - 1) * 100,
        "embedding_throughput_ratio_int8_over_fp32": q_p["serial_throughput_img_s"] / fp_p["serial_throughput_img_s"],
        "quality_gate_drop_le_1pp": bool((fp_t["closed_set_top1"] - q_t["closed_set_top1"]) * 100 <= 1.0),
        "efficiency_gate_size_or_latency_improved": bool(
            config["quantized_size_bytes"] < config["source_size_bytes"] or q_p["mean_ms"] < fp_p["mean_ms"]),
    }
    decision["recommend_direct_replacement"] = bool(
        decision["quality_gate_drop_le_1pp"] and decision["efficiency_gate_size_or_latency_improved"])
    results = {
        "status": "completed", "finished": now_iso(),
        "scope": "Only the MobileFaceNet embedder is quantized; detector/alignment unchanged. "
                 "Quantization is only one part of the application task '量化与裁剪'.",
        "protocol": {
            "parquet_sha256": digest, "identities": len(plan),
            "calibration_identities": sum(p["split"] == "calibration" for p in plan.values()),
            "test_identities": sum(p["split"] == "test" for p in plan.values()),
            "images": len(needed), "calibration_images": len(cal_files), "test_images": len(test_files),
            "split": "study_reliability.build_plan, person-disjoint, fixed prior salt",
            "queries": "per identity imgs[2:4]; gallery prototypes from imgs[0:2]",
            "alpha": ALPHA,
        },
        "quantization": config, "consistency_with_prior_fp32_cache": consistency,
        "embedding_fidelity": fidelity, "top1_agreement": agreement,
        "metrics": analyses, "efficiency": perf, "decision": decision,
        "environment": {"onnx": onnx.__version__, "onnxruntime": ort.__version__,
                        "numpy": np.__version__, "python": sys.version},
    }
    write_json(out / "results.json", results)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
