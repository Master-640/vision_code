"""Run the frozen GlassID pipeline on the three P1 imaging-stress datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.config import EMB_MODEL  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from quantization_eval import prepare_plan  # noqa: E402
from study_reliability import normalize, wilson  # noqa: E402

OUT = ROOT / "outputs" / "imaging_p1_20261219"
PREREG = ROOT / "docs" / "03_硬件与仿真" / "prereg_imaging_p1_20261219.md"
PREREG_SHA256 = "5dbea214fe8176e8789d46d12f6392d975f337efc35432b465925000c965310b"
QUANT = ROOT / "outputs" / "quantization"
MODELS = {
    "fp32": {"path": EMB_MODEL, "tau": 0.275,
             "expected": {"top1": 305, "tar": 303, "far": 16}},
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
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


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


def embed_batch(embedder: FaceEmbedder, aligned: list[np.ndarray], batch_size: int = 128) -> np.ndarray:
    """Same preprocessing and L2 normalization as FaceEmbedder.embed, evaluated in batches."""
    chunks: list[np.ndarray] = []
    for start in range(0, len(aligned), batch_size):
        block = np.stack(aligned[start:start + batch_size]).astype(np.float32)
        blob = ((block - 127.5) / 127.5).transpose(0, 3, 1, 2)
        feat = embedder._sess.run(None, {embedder._input_name: blob})[0]
        feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        chunks.append(feat.astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros((0, 512), dtype=np.float32)


def cluster_bootstrap_deltas(rows: list[dict], clean_rows: list[dict]) -> dict:
    """Paired identity-cluster bootstrap deltas: condition minus clean, percentage points."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out: dict[str, dict] = {}
    specs = {
        "top1": ("known", "top1_correct"),
        "tar": ("known", "tar_event"),
        "far": ("unknown", "far_event"),
    }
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    data_dir = args.data_dir
    out = args.out_dir or data_dir
    if (out / "results.json").exists():
        raise FileExistsError(f"refusing to overwrite: {out / 'results.json'}")
    if sha256_file(PREREG) != PREREG_SHA256:
        raise RuntimeError("preregistration hash changed; do not evaluate")
    ort.set_default_logger_severity(3)
    manifest = json.loads((data_dir / "dataset.json").read_text(encoding="utf-8"))
    if manifest["source"]["queries"] != 610 or len(manifest["queries"]) != 610:
        raise RuntimeError("full 610-query dataset required for evaluation")
    plan, files_by_id, _needed, digest = prepare_plan(ROOT / "data" / "lfw_full.parquet")
    if manifest["source"]["parquet_sha256"] != digest:
        raise RuntimeError("parquet hash mismatch")
    expected_queries = manifest["queries"]
    known_gallery, galleries = build_galleries(plan, files_by_id)
    # Recompute exact prototype construction is part of the frozen baseline.
    print("test identities", len([n for n, p in plan.items() if p["split"] == "test"]),
          "gallery", len(known_gallery), flush=True)
    detectors = FaceDetector()
    embedders = {m: FaceEmbedder(cfg["path"]) for m, cfg in MODELS.items()}
    all_rows: dict[str, dict[str, list[dict]]] = {m: {} for m in MODELS}
    summary_rows: list[dict] = []
    baseline_check: dict[str, dict] = {}
    old_results = json.loads((QUANT / "results.json").read_text(encoding="utf-8"))
    started = time.perf_counter()

    for ci, cond in enumerate(manifest["conditions"]):
        cid = cond["id"]
        array = np.load(data_dir / cond["path"], allow_pickle=False)
        images = array["images"]
        queries = array["queries"].tolist()
        if images.shape[0] != 610 or queries != [q["source"] for q in expected_queries]:
            raise AssertionError(f"bad data keys/shape in {cid}: {images.shape}")
        metadata: list[dict | None] = []
        aligned_for_q: list[np.ndarray | None] = []
        for qi, q in enumerate(expected_queries):
            image = images[qi]
            faces = []
            try:
                faces = detectors.detect(image)
            except cv2.error:
                faces = []
            if faces:
                face = max(faces, key=lambda f: int(f["bbox"][2]) * int(f["bbox"][3]))
                aligned = align_face(image, face["landmarks"])
                bbox = face["bbox"]
                metadata.append({"detection_score": float(face["score"]), "bbox_h": int(bbox[3]), "bbox_w": int(bbox[2])})
                aligned_for_q.append(aligned)
            else:
                face = None
                aligned = None
                bbox = None
                metadata.append(None)
                aligned_for_q.append(None)
        valid_index = [i for i, a in enumerate(aligned_for_q) if a is not None]
        valid_aligned = [aligned_for_q[i] for i in valid_index]
        embedded = {m: embed_batch(embedders[m], valid_aligned) for m in MODELS}
        rows_by_model: dict[str, list[dict]] = {m: [] for m in MODELS}
        for model, cfg in MODELS.items():
            emb_lookup = {qi: embedded[model][j] for j, qi in enumerate(valid_index)}
            for qi, q in enumerate(expected_queries):
                rec = {
                    "model": model, "condition": cid, "group": cond["group"], "query_index": qi,
                    "identity": q["identity"], "role": q["role"], "frame": q["frame"], "source": q["source"],
                    "detected": bool(metadata[qi] is not None), "threshold": cfg["tau"],
                }
                if metadata[qi] is None:
                    rec.update({"detection_score": None, "bbox_h": None, "bbox_w": None, "top1": None,
                                "top1_correct": False, "score_top1": None, "score_top2": None,
                                "margin": None, "accepted": False, "tar_event": False, "far_event": False})
                else:
                    vec = normalize(emb_lookup[qi])
                    scores = galleries[model] @ vec
                    order = np.argsort(-scores, kind="stable")
                    top1 = known_gallery[int(order[0])]
                    correct = bool(q["role"] == "known" and top1 == q["identity"])
                    score1 = float(scores[order[0]])
                    accepted = bool(score1 >= cfg["tau"])
                    rec.update({
                        "detection_score": metadata[qi]["detection_score"], "bbox_h": metadata[qi]["bbox_h"],
                        "bbox_w": metadata[qi]["bbox_w"],
                        "top1": top1, "top1_correct": correct, "score_top1": score1,
                        "score_top2": float(scores[order[1]]), "margin": float(score1 - scores[order[1]]),
                        "accepted": accepted, "tar_event": bool(accepted and correct),
                        "far_event": bool(accepted and q["role"] == "unknown"),
                    })
                rows_by_model[model].append(rec)
        for model, cfg in MODELS.items():
            all_rows[model][cid] = rows_by_model[model]
            summ = {"model": model, **cond, **summarize(rows_by_model[model], cfg["tau"])}
            if cond["group"] == "resolution":
                target_h = np.array([q["clean_bbox_h"] * cond["params"]["scale"] for q in expected_queries])
                summ["nominal_target_face_h_median"] = float(np.median(target_h))
                summ["nominal_target_face_h_p05"] = float(np.quantile(target_h, 0.05))
                summ["nominal_target_face_h_p95"] = float(np.quantile(target_h, 0.95))
            else:
                summ["nominal_target_face_h_median"] = None
                summ["nominal_target_face_h_p05"] = None
                summ["nominal_target_face_h_p95"] = None
            summary_rows.append(summ)
            if cid == "clean":
                expected = cfg["expected"]
                got = {"top1": summ["closed_set_top1_correct"], "tar": summ["tar_correct_accept"],
                       "far": summ["unknown_accept"]}
                baseline_check[model] = {"expected": expected, "got": got,
                                         "exact_match": got == expected and summ["detected_n"] == 610,
                                         "detected_n": summ["detected_n"]}
                if not baseline_check[model]["exact_match"]:
                    raise AssertionError(f"clean baseline does not reproduce: {model} {baseline_check[model]}")
                old = old_results["metrics"][model]["test"]
                if old["closed_set_top1_correct"] != expected["top1"] or old["tar_correct_accept"] != expected["tar"] or old["unknown_accept"] != expected["far"]:
                    raise AssertionError(f"quantization reference mismatch for {model}")
        print(f"[{ci+1}/{len(manifest['conditions'])}] {cid} detected={sum(bool(r['detected']) for r in all_rows['fp32'][cid])}/610 "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)

    clean_rows = {m: all_rows[m]["clean"] for m in MODELS}
    for s in summary_rows:
        model = s["model"]
        s["deltas_vs_clean"] = cluster_bootstrap_deltas(all_rows[model][s["id"]], clean_rows[model])

    out.mkdir(parents=True, exist_ok=True)
    per_query_fields = [
        "model", "condition", "group", "query_index", "identity", "role", "frame", "source",
        "detected", "detection_score", "bbox_h", "bbox_w", "top1", "top1_correct", "score_top1",
        "score_top2", "margin", "threshold", "accepted", "tar_event", "far_event",
    ]
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_query_fields)
        w.writeheader()
        for model in MODELS:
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
    fieldnames = []
    for flat in flat_rows:
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(flat_rows)
    results = {
        "status": "completed", "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg_sha256": PREREG_SHA256,
        "dataset_manifest_sha256": sha256_file(data_dir / "dataset.json"),
        "protocol": {
            "queries": 610, "known_n": 306, "unknown_n": 304, "gallery_known_identities": 153,
            "models": {m: {"tau": cfg["tau"], "model_path": str(cfg["path"].relative_to(ROOT)).replace("\\", "/")}
                       for m, cfg in MODELS.items()},
            "metrics_order": ["closed_set_top1", "far", "tar"],
            "missing_face_policy": "full-denominator failure: known not correct/accepted; unknown not accepted",
            "performance_go_band": None,
            "descriptive_only": True,
            "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "identity cluster, paired with clean"},
        },
        "baseline_check": baseline_check,
        "summary": summary_rows,
    }
    write_json(out / "results.json", results)
    print("wrote", out / "results.json", "rows", len(summary_rows), "elapsed", round(time.perf_counter()-started, 1), flush=True)


if __name__ == "__main__":
    main()
