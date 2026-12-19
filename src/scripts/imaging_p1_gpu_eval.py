"""GPU batched runner for the preregistered P1 imaging-stress datasets.

The protocol is the frozen P1 preregistration; this runner changes only the
execution backend. YuNet detection/alignment stay on CPU, while all aligned
queries for each condition are embedded by ONNX Runtime's CUDA provider in
batches. Clean-anchor counts must reproduce the CPU reference before results
are accepted. Output goes to a separate GPU-tagged directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import EMB_MODEL  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from study_reliability import build_plan  # noqa: E402

DATA_DIR = ROOT / "outputs/imaging_p1_20261219"
DEFAULT_OUT = ROOT / "outputs/imaging_p1_gpu_20261219"
PREREG = ROOT / "docs/03_硬件与仿真/prereg_imaging_p1_20261219.md"
PREREG_SHA256 = "5dbea214fe8176e8789d46d12f6392d975f337efc35432b465925000c965310b"
QUANT = ROOT / "outputs/quantization"
MODELS = {
    "fp32": {"path": EMB_MODEL, "tau": 0.275, "expected": {"top1": 305, "tar": 303, "far": 16}},
    "int8": {"path": QUANT / "mobilefacenet_int8_qdq.onnx", "tau": 0.305,
             "expected": {"top1": 305, "tar": 301, "far": 12}},
}
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261219


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def prepare_plan(parquet: Path) -> tuple[dict, dict[str, list[str]], list[str], str]:
    """Same split construction as quantization_eval, without importing onnx."""
    table = pq.read_table(parquet, columns=["filename"])
    filenames = table.column("filename").to_pylist()
    cats = Counter(f.rsplit("_", 1)[0] for f in filenames)
    plan, _ = build_plan(cats)
    files_by_id: dict[str, list[str]] = defaultdict(list)
    for fname in sorted(filenames):
        name = fname.rsplit("_", 1)[0]
        if name in plan:
            files_by_id[name].append(fname)
    needed = sorted({f for n in plan for f in files_by_id[n][:4]})
    return plan, files_by_id, needed, sha256_file(parquet)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(centre - half), float(centre + half)]


def build_galleries(plan: dict, files_by_id: dict[str, list[str]]) -> tuple[list[str], dict[str, np.ndarray]]:
    cache = np.load(QUANT / "embeddings.npz", allow_pickle=False)
    index = {name: i for i, name in enumerate(cache["files"].tolist())}
    known = sorted(n for n, p in plan.items() if p["split"] == "test" and p["known"])
    galleries: dict[str, np.ndarray] = {}
    for model in MODELS:
        arrays = cache[model]
        protos = []
        for name in known:
            refs = [normalize(arrays[index[f]]) for f in files_by_id[name][:2]]
            protos.append(normalize(np.mean(refs, axis=0)))
        galleries[model] = np.stack(protos).astype(np.float32)
    return known, galleries


def summarize(rows: list[dict], tau: float) -> dict:
    known = [r for r in rows if r["role"] == "known"]
    unknown = [r for r in rows if r["role"] == "unknown"]
    hk = sum(bool(r["top1_correct"]) for r in known)
    accepted = [r for r in rows if r["detected"] and r["score_top1"] >= tau]
    kc = sum(r["role"] == "known" and r["top1_correct"] for r in accepted)
    kw = sum(r["role"] == "known" and not r["top1_correct"] for r in accepted)
    ua = sum(r["role"] == "unknown" for r in accepted)
    nk, nu = len(known), len(unknown)
    detected_known = [r for r in known if r["detected"]]
    detected_unknown = [r for r in unknown if r["detected"]]
    scores_known = np.array([r["score_top1"] for r in known if r["detected"]], dtype=float)
    scores_unknown = np.array([r["score_top1"] for r in unknown if r["detected"]], dtype=float)
    bbox_h = np.array([r["bbox_h"] for r in rows if r["detected"]], dtype=float)
    return {
        "known_n": nk, "unknown_n": nu, "total_n": len(rows),
        "detected_n": sum(bool(r["detected"]) for r in rows),
        "known_detected_n": len(detected_known), "unknown_detected_n": len(detected_unknown),
        "closed_set_top1_correct": hk, "closed_set_top1": hk / nk,
        "closed_set_top1_wilson95": wilson(hk, nk),
        "tar_correct_accept": kc, "known_wrong_accept": kw, "known_other": nk - kc - kw,
        "unknown_accept": ua, "tar": kc / nk, "tar_wilson95": wilson(kc, nk),
        "far": ua / nu, "far_wilson95": wilson(ua, nu),
        "precision": kc / (kc + kw + ua) if kc + kw + ua else None,
        "acceptance_coverage": (kc + kw + ua) / len(rows),
        "known_score_median": float(np.median(scores_known)) if len(scores_known) else None,
        "known_score_p05": float(np.quantile(scores_known, 0.05)) if len(scores_known) else None,
        "unknown_score_median": float(np.median(scores_unknown)) if len(scores_unknown) else None,
        "known_score_below_tau_n": sum(r["score_top1"] < tau for r in detected_known),
        "unknown_score_above_tau_n": sum(r["score_top1"] >= tau for r in detected_unknown),
        "detected_bbox_h_median": float(np.median(bbox_h)) if len(bbox_h) else None,
        "detected_bbox_h_p05": float(np.quantile(bbox_h, 0.05)) if len(bbox_h) else None,
        "detected_bbox_h_p95": float(np.quantile(bbox_h, 0.95)) if len(bbox_h) else None,
    }


def cluster_bootstrap_deltas(rows: list[dict], clean_rows: list[dict]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out: dict[str, dict] = {}
    specs = {"top1": ("known", "top1_correct"), "tar": ("known", "tar_event"), "far": ("unknown", "far_event")}
    for metric, (role, field) in specs.items():
        ids = sorted({r["identity"] for r in rows if r["role"] == role})
        idx = {name: i for i, name in enumerate(ids)}
        cond = np.zeros(len(ids), dtype=float)
        clean = np.zeros(len(ids), dtype=float)
        denom = np.zeros(len(ids), dtype=float)
        for r in rows:
            if r["role"] == role:
                cond[idx[r["identity"]]] += float(r[field])
                denom[idx[r["identity"]]] += 1.0
        for r in clean_rows:
            if r["role"] == role:
                clean[idx[r["identity"]]] += float(r[field])
        delta = float((cond.sum() - clean.sum()) / denom.sum() * 100.0)
        draws = rng.integers(0, len(ids), size=(BOOTSTRAPS, len(ids)))
        boot = (cond[draws].sum(axis=1) - clean[draws].sum(axis=1)) / denom[draws].sum(axis=1) * 100.0
        out[metric] = {"delta_pp": delta, "bootstrap95_pp": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
    return out


def detect_condition(job: tuple[str, str, list[dict], str]) -> dict:
    """CPU detector worker: same operations/order as frozen CPU evaluator."""
    cid, npz_path, expected, approved_digest = job
    cv2.setNumThreads(1)
    detector = FaceDetector()
    array = np.load(npz_path, allow_pickle=False)
    images = array["images"]
    queries = array["queries"].tolist()
    if images.shape[0] != 610 or queries != [q["source"] for q in expected]:
        raise AssertionError(f"bad data keys/shape in {cid}: {images.shape}")
    started = time.perf_counter()
    metadata: list[dict] = []
    aligned: list[np.ndarray] = []
    for qi, img in enumerate(images):
        try:
            faces = detector.detect(img)
        except cv2.error:
            faces = []
        if faces:
            face = max(faces, key=lambda f: int(f["bbox"][2]) * int(f["bbox"][3]))
            aligned.append(np.asarray(align_face(img, face["landmarks"]), dtype=np.uint8))
            bbox = face["bbox"]
            metadata.append({"detected": True, "detection_score": float(face["score"]),
                             "bbox_h": int(bbox[3]), "bbox_w": int(bbox[2]), "aligned_idx": len(aligned) - 1})
        else:
            metadata.append({"detected": False, "detection_score": None, "bbox_h": None, "bbox_w": None, "aligned_idx": None})
    aligned_stack = np.stack(aligned) if aligned else np.empty((0, 112, 112, 3), dtype=np.uint8)
    return {"id": cid, "metadata": metadata, "aligned": aligned_stack, "elapsed_s": time.perf_counter() - started}


class BatchEmbedder:
    def __init__(self, path: Path, provider: str):
        self.path = path
        self.provider = provider
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if provider == "CUDA":
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"])
        else:
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()
        if provider == "CUDA" and self.providers[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"CUDA provider requested but session uses {self.providers}")
        # First CUDA/cuDNN call selects kernels and is not representative of steady state.
        self.embed(np.zeros((8, 112, 112, 3), dtype=np.uint8), 8)

    def embed(self, aligned: np.ndarray, batch_size: int = 256) -> np.ndarray:
        if len(aligned) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        chunks = []
        for start in range(0, len(aligned), batch_size):
            chunk = aligned[start:start + batch_size]
            img = chunk.astype(np.float32)
            blob = ((img - 127.5) / 127.5).transpose(0, 3, 1, 2)
            chunks.append(np.asarray(self.session.run(None, {self.input_name: blob})[0], dtype=np.float32))
        return normalize(np.concatenate(chunks, axis=0)).astype(np.float32)


def run_parity(clean_det: dict, clean_expected: list[dict], galleries: dict[str, np.ndarray],
               known: list[str], gpu_models: dict[str, BatchEmbedder], batch_size: int) -> dict:
    """Compare GPU batched embeddings with the original CPU single-image path."""
    out: dict = {}
    aligned = clean_det["aligned"]
    for model in gpu_models:
        cfg = MODELS[model]
        cpu = BatchEmbedder(cfg["path"], "CPU")
        t0 = time.perf_counter()
        cpu_emb = normalize(np.concatenate([cpu.embed(aligned[i:i + 1], 1) for i in range(len(aligned))], axis=0))
        cpu_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        gpu_emb = gpu_models[model].embed(aligned, batch_size)
        gpu_s = time.perf_counter() - t1
        diff = np.abs(cpu_emb.astype(np.float64) - gpu_emb.astype(np.float64))
        cos = np.sum(cpu_emb * gpu_emb, axis=1)
        cpu_scores = cpu_emb @ galleries[model].T
        gpu_scores = gpu_emb @ galleries[model].T
        cpu_labels = [known[int(i)] for i in np.argmax(cpu_scores, axis=1)]
        gpu_labels = [known[int(i)] for i in np.argmax(gpu_scores, axis=1)]
        score_diff = np.abs(cpu_scores - gpu_scores)
        out[model] = {
            "aligned_n": int(len(aligned)), "cpu_providers": cpu.providers, "gpu_providers": gpu_models[model].providers,
            "cpu_batch1_seconds": cpu_s, "gpu_batched_seconds": gpu_s, "batch_size": batch_size,
            "embedding_max_abs_diff": float(diff.max()), "embedding_mean_abs_diff": float(diff.mean()),
            "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()),
            "score_max_abs_diff": float(score_diff.max()), "score_mean_abs_diff": float(score_diff.mean()),
            "top1_label_disagreements": int(sum(a != b for a, b in zip(cpu_labels, gpu_labels))),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--models", default="fp32", choices=["fp32"],
                        help="FP32 is the GPU-validated path; CUDA INT8 failed parity and is excluded")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()
    if (args.out_dir / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite {args.out_dir / 'results.json'}")
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not evaluate")
    manifest = json.loads((args.data_dir / "dataset.json").read_text(encoding="utf-8"))
    expected_queries = manifest["queries"]
    if len(expected_queries) != 610:
        raise RuntimeError("full 610-query dataset required")
    plan, files_by_id, _needed, digest = prepare_plan(ROOT / "data/lfw_full.parquet")
    if manifest["source"]["parquet_sha256"] != digest:
        raise RuntimeError("parquet hash mismatch")
    known, galleries = build_galleries(plan, files_by_id)
    expected_labels = [q["identity"] for q in expected_queries if q["role"] == "known"]
    selected = args.models.split(",")
    gpu_models = {m: BatchEmbedder(MODELS[m]["path"], "CUDA") for m in selected}
    started = time.perf_counter()
    phase = {"providers": {m: x.providers for m, x in gpu_models.items()}, "batch_size": args.batch_size, "workers": args.workers}
    print("providers", phase["providers"], flush=True)
    warm_rng = np.random.default_rng(20261219)
    phase["warmup_seconds"] = {}
    for m in selected:
        t0 = time.perf_counter()
        gpu_models[m].embed(warm_rng.integers(0, 256, (args.batch_size, 112, 112, 3), dtype=np.uint8), args.batch_size)
        phase["warmup_seconds"][m] = time.perf_counter() - t0

    all_rows: dict[str, dict[str, list[dict]]] = {m: {} for m in MODELS}
    summary_rows: list[dict] = []
    baseline_check: dict[str, dict] = {}
    worker_results: list[dict] = []
    jobs = [(c["id"], str(args.data_dir / c["path"]), expected_queries, PREREG_SHA256) for c in manifest["conditions"]]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for ci, det in enumerate(pool.map(detect_condition, jobs), 1):
            cid = det["id"]
            cond = next(c for c in manifest["conditions"] if c["id"] == cid)
            worker_results.append({"id": cid, "detector_seconds": det["elapsed_s"], "max_array_mb": round(float(det["aligned"].nbytes) / 1e6, 2)})
            if ci == 1 and cid != "clean":
                raise AssertionError("conditions order changed")
            if cid == "clean" and not args.skip_parity:
                t0 = time.perf_counter()
                phase["parity"] = run_parity(det, expected_queries, galleries, known, gpu_models, args.batch_size)
                phase["parity_seconds"] = time.perf_counter() - t0
                write_json(args.out_dir / "gpu_parity.json", phase["parity"])
                print("parity", json.dumps(phase["parity"], ensure_ascii=False), flush=True)
            aligned = det["aligned"]
            metadata = det["metadata"]
            for model in selected:
                cfg = MODELS[model]
                t_emb = time.perf_counter()
                emb = gpu_models[model].embed(aligned, args.batch_size)
                emb_s = time.perf_counter() - t_emb
                rows = []
                for qi, q in enumerate(expected_queries):
                    meta = metadata[qi]
                    rec = {
                        "model": model, "condition": cid, "group": cond["group"], "query_index": qi,
                        "identity": q["identity"], "role": q["role"], "frame": q["frame"], "source": q["source"],
                        "detected": bool(meta["detected"]), "threshold": cfg["tau"],
                    }
                    if not meta["detected"]:
                        rec.update({"detection_score": None, "bbox_h": None, "bbox_w": None, "top1": None, "top1_correct": False,
                                    "score_top1": None, "score_top2": None, "margin": None, "accepted": False,
                                    "tar_event": False, "far_event": False})
                    else:
                        vec = emb[meta["aligned_idx"]]
                        scores = galleries[model] @ vec
                        order = np.argsort(-scores, kind="stable")
                        top1 = known[int(order[0])]
                        correct = bool(q["role"] == "known" and top1 == q["identity"])
                        score1 = float(scores[order[0]])
                        accepted = bool(score1 >= cfg["tau"])
                        rec.update({
                            "detection_score": meta["detection_score"], "bbox_h": meta["bbox_h"], "bbox_w": meta["bbox_w"],
                            "top1": top1, "top1_correct": correct, "score_top1": score1,
                            "score_top2": float(scores[order[1]]), "margin": float(score1 - scores[order[1]]),
                            "accepted": accepted, "tar_event": bool(accepted and correct),
                            "far_event": bool(accepted and q["role"] == "unknown"),
                        })
                    rows.append(rec)
                all_rows[model][cid] = rows
                summary = {"model": model, **cond, **summarize(rows, cfg["tau"]), "gpu_embed_seconds": emb_s}
                if cond["group"] == "resolution":
                    target_h = np.array([q["clean_bbox_h"] * cond["params"]["scale"] for q in expected_queries])
                    summary.update({"nominal_target_face_h_median": float(np.median(target_h)),
                                    "nominal_target_face_h_p05": float(np.quantile(target_h, 0.05)),
                                    "nominal_target_face_h_p95": float(np.quantile(target_h, 0.95))})
                else:
                    summary.update({"nominal_target_face_h_median": None, "nominal_target_face_h_p05": None, "nominal_target_face_h_p95": None})
                summary_rows.append(summary)
                if cid == "clean":
                    got = {"top1": summary["closed_set_top1_correct"], "tar": summary["tar_correct_accept"], "far": summary["unknown_accept"]}
                    baseline_check[model] = {"expected": cfg["expected"], "got": got,
                                             "exact_match": got == cfg["expected"] and summary["detected_n"] == 610,
                                             "detected_n": summary["detected_n"]}
            print(f"[{ci:02d}/{len(jobs)}] {cid} detected={sum(bool(x['detected']) for x in metadata)}/610 wall={time.perf_counter()-started:.1f}s", flush=True)
    phase["worker_results"] = sorted(worker_results, key=lambda x: x["id"])
    if any(not v["exact_match"] for v in baseline_check.values()):
        write_json(args.out_dir / "gpu_baseline_failure.json", {"baseline_check": baseline_check, "phase": phase})
        raise AssertionError(f"clean baseline does not reproduce: {baseline_check}")
    clean_rows = {m: all_rows[m]["clean"] for m in selected}
    for s in summary_rows:
        s["deltas_vs_clean"] = cluster_bootstrap_deltas(all_rows[s["model"]][s["id"]], clean_rows[s["model"]])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_query_fields = ["model", "condition", "group", "query_index", "identity", "role", "frame", "source",
                        "detected", "detection_score", "bbox_h", "bbox_w", "top1", "top1_correct", "score_top1",
                        "score_top2", "margin", "threshold", "accepted", "tar_event", "far_event"]
    with (args.out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_query_fields)
        w.writeheader()
        for model in selected:
            for cond in manifest["conditions"]:
                w.writerows(all_rows[model][cond["id"]])
    flat_rows = []
    for s in summary_rows:
        flat = {k: v for k, v in s.items() if k not in ("params", "deltas_vs_clean", "closed_set_top1_wilson95", "tar_wilson95", "far_wilson95")}
        flat["params_json"] = json.dumps(s["params"], ensure_ascii=False, sort_keys=True)
        for metric in ("closed_set_top1", "tar", "far"):
            lo, hi = s[f"{metric}_wilson95"]
            flat[f"{metric}_ci_lo"], flat[f"{metric}_ci_hi"] = lo, hi
        for metric, d in s["deltas_vs_clean"].items():
            flat[f"delta_{metric}_pp"] = d["delta_pp"]
            flat[f"delta_{metric}_ci_lo_pp"], flat[f"delta_{metric}_ci_hi_pp"] = d["bootstrap95_pp"]
        flat_rows.append(flat)
    fieldnames = list(dict.fromkeys(k for row in flat_rows for k in row))
    with (args.out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
    results = {
        "status": "completed", "finished": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": PREREG_SHA256, "dataset_manifest_sha256": sha256_file(args.data_dir / "dataset.json"),
        "execution": {"backend": "ONNX Runtime CUDAExecutionProvider batched embeddings; CPU YuNet detection/alignment",
                      "providers": phase["providers"], "batch_size": args.batch_size, "detection_workers": args.workers,
                      "wall_seconds": time.perf_counter() - started},
        "protocol": {"queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
                     "models": {m: {"tau": MODELS[m]["tau"], "model_path": str(MODELS[m]["path"].relative_to(ROOT)).replace("\\", "/")} for m in selected},
                     "metrics_order": ["closed_set_top1", "far", "tar"],
                     "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
                     "performance_go_band": None, "descriptive_only": True,
                     "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "identity cluster, paired with clean"}},
        "baseline_check": baseline_check, "summary": summary_rows,
    }
    write_json(args.out_dir / "results.json", results)
    host = {
        "hostname": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__, "onnxruntime": ort.__version__, "available_providers": ort.get_available_providers(),
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "phase_timings": phase, "finished_wall_seconds": time.perf_counter() - started,
    }
    write_json(args.out_dir / "gpu_run.json", host)
    print("wrote", args.out_dir / "results.json", "wall", round(time.perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    main()
