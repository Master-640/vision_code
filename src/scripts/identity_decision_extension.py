"""Run the frozen AgeDB exploration for protocol P1 and algorithms A1/A2.

Preregistration: docs/02_软件与算法/prereg_identity_decision_extension_20261218.md
Run with the repository venv:
    .venv/Scripts/python.exe -X utf8 src/scripts/identity_decision_extension.py
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.protocol_extension import (  # noqa: E402
    NORM_GRID,
    RAW_GRID,
    crc_threshold,
    empirical_threshold,
    normalize,
    normalize_scores,
    pose_quality,
    quality_weight,
    top1,
    weighted_fusion,
)

OUT = ROOT / "outputs" / "identity_decision_extension_20261218"
OLD = ROOT / "outputs" / "far_exploration_20261218_aligned"
AGE = ROOT / "data" / "agedb" / "train"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_identity_decision_extension_20261218.md"
SEED = 20261218
BOOTSTRAPS = 2000
ALPHAS = (0.05, 0.01)
MODEL_PATHS = {
    "fp32": ROOT / "assets" / "models" / "mobilefacenet.onnx",
    "int8": ROOT / "outputs" / "quantization" / "mobilefacenet_int8_qdq.onnx",
    "adaface": ROOT / "assets" / "models" / "adaface_ir50_ms1mv2.onnx",
}
ADAFACE_SHA256 = "a3c1b24e4271c98526d7b840c9d18e57ee281c6782675ace3e09e79dcedd98e8"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quality_is_valid(row: dict) -> bool:
    # First-run rows carry bool; cached CSV rows carry "True"/"False".
    return str(row["valid"]).lower() == "true"


def load_plan() -> tuple[dict, list[dict], list[str]]:
    data = json.loads((OLD / "plan.json").read_text(encoding="utf-8"))
    items = data["items"]
    files = sorted({entry["file_name"] for item in items for entry in item["images"]})
    if len(items) != 426 or len(files) != 2556:
        raise AssertionError("unexpected frozen AgeDB plan")
    return data, items, files


def load_old_embeddings(model: str, files: list[str]) -> dict[str, np.ndarray]:
    data = np.load(OLD / f"embeddings_{model}.npz", allow_pickle=False)
    if data["files"].tolist() != files:
        raise AssertionError(f"stale old embedding cache for {model}")
    matrix = data["embeddings"].astype(np.float32)
    return {name: normalize(row) for name, row in zip(files, matrix)}


def detect_align(image: np.ndarray, detector: FaceDetector) -> tuple[np.ndarray, dict]:
    """Exact copy of AgeDB v1's frozen detection/alignment branch choices."""
    h, w = image.shape[:2]
    border = int(round(max(h, w) * 0.2))
    used, branch = image, "original"
    faces = detector.detect(used)
    if not faces:
        used = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        branch = "pad_black_20pct"
        faces = detector.detect(used)
    if not faces:
        used = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_REPLICATE)
        branch = "pad_replicate_20pct"
        faces = detector.detect(used)
    if not faces:
        aligned = cv2.resize(image, (112, 112), interpolation=cv2.INTER_CUBIC)
        return aligned, {"branch": "direct_resize_fallback", "n_faces": 0, "bbox": "", "det_score": 0.0,
                         "valid": False, "area_fraction": 0.0, "yaw": 0.0, "roll": 0.0,
                         "laplacian_variance": 0.0, "weight": 0.0}
    face = max(faces, key=lambda item: int(item["bbox"][2]) * int(item["bbox"][3]))
    aligned = align_face(used, face["landmarks"])
    yaw, roll = pose_quality(face["landmarks"])
    x, y, bw, bh = [float(v) for v in face["bbox"]]
    area = (bw * bh) / float(used.shape[0] * used.shape[1])
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    weight = quality_weight(float(face["score"]), area, yaw, roll, sharpness)
    bbox = " ".join(str(int(v)) for v in face["bbox"])
    return aligned, {"branch": branch, "n_faces": len(faces), "bbox": bbox,
                     "det_score": float(face["score"]), "valid": True, "area_fraction": area,
                     "yaw": yaw, "roll": roll, "laplacian_variance": sharpness, "weight": weight}


def extract_quality_and_adaface(items: list[dict], files: list[str]) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    quality_path = OUT / "quality_features.csv"
    ada_path = OUT / "adaface_embeddings.npz"
    if quality_path.exists() and ada_path.exists():
        rows = list(csv.DictReader(quality_path.open(encoding="utf-8")))
        quality = {row["file_name"]: row for row in rows}
        data = np.load(ada_path, allow_pickle=False)
        if data["files"].tolist() != files:
            raise AssertionError("stale AdaFace embedding cache")
        return quality, {name: normalize(row) for name, row in zip(files, data["embeddings"])}

    old_rows = list(csv.DictReader((OLD / "preprocess_audit.csv").open(encoding="utf-8")))
    old = {row["file_name"]: row for row in old_rows}
    details = {
        entry["file_name"]: (item["identity"], item["split"], item["role"], position)
        for item in items for position, entry in enumerate(item["images"])
    }
    detector = FaceDetector()
    embedder = FaceEmbedder(MODEL_PATHS["adaface"])
    arrays: list[np.ndarray] = []
    rows: list[dict] = []
    started = time.perf_counter()
    for index, name in enumerate(files, 1):
        image = cv2.imdecode(np.fromfile(AGE / name, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode {name}")
        aligned, info = detect_align(image, detector)
        previous = old[name]
        if info["branch"] != previous["branch"] or info["bbox"] != previous["bbox"]:
            raise AssertionError(f"v1 preprocessing mismatch for {name}: {info} vs {previous}")
        if info["valid"] and abs(info["det_score"] - float(previous["det_score"])) > 1e-5:
            raise AssertionError(f"v1 detector score mismatch for {name}")
        identity, split, role, position = details[name]
        rows.append({"file_name": name, "identity": identity, "split": split, "role": role,
                     "position": position, **info})
        vector = embedder.embed(aligned)
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise AssertionError(f"invalid AdaFace embedding for {name}")
        arrays.append(vector.astype(np.float32))
        if index % 100 == 0 or index == len(files):
            print(f"extract {index}/{len(files)} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    write_csv(quality_path, rows)
    matrix = np.stack(arrays).astype(np.float32)
    np.savez_compressed(ada_path, files=np.asarray(files), embeddings=matrix)
    return ({row["file_name"]: row for row in rows},
            {name: normalize(row) for name, row in zip(files, matrix)})


def build_gallery(items: list[dict], embeddings: dict[str, np.ndarray], split: str) -> tuple[list[str], np.ndarray]:
    names, prototypes = [], []
    for item in items:
        if item["split"] != split or item["role"] != "known":
            continue
        first, second = item["images"][:2]
        names.append(item["identity"])
        prototypes.append(normalize(np.mean([
            normalize(embeddings[first["file_name"]]), normalize(embeddings[second["file_name"]])
        ], axis=0)))
    if len(names) != 107 or len(set(names)) != 107:
        raise AssertionError(f"unexpected {split} gallery size")
    return names, np.stack(prototypes).astype(np.float32)


def build_single_rows(items: list[dict], embeddings: dict[str, np.ndarray], model: str) -> list[dict]:
    galleries = {split: build_gallery(items, embeddings, split) for split in ("calibration", "test")}
    cohort = galleries["calibration"][1]
    rows: list[dict] = []
    for item in items:
        names, gallery = galleries[item["split"]]
        for query_index, entry in enumerate(item["images"][2:]):
            out = normalize_scores(embeddings[entry["file_name"]], gallery, cohort)
            raw_index, raw_top1, raw_margin = top1(out["raw"])
            norm_index, ztop, zmargin = top1(out["norm"])
            same_top1 = raw_index == norm_index
            if not same_top1:
                raise AssertionError("cohort normalization changed a query's top-1")
            rows.append({
                "model": model, "identity": item["identity"], "split": item["split"], "role": item["role"],
                "query_index": query_index, "file_name": entry["file_name"],
                "top1": names[raw_index], "top1_correct": item["role"] == "known" and names[raw_index] == item["identity"],
                "raw_top1": raw_top1, "raw_margin": raw_margin, "cohort_center": out["center"],
                "cohort_scale": out["scale"], "z_top1": ztop, "z_margin": zmargin,
                "top1_norm_equals_raw": same_top1,
            })
    return rows


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [center - half, center + half]


def summarize_single(rows: list[dict], score_key: str, tau: float | None, split: str = "test") -> dict:
    known = [row for row in rows if row["split"] == split and row["role"] == "known"]
    unknown = [row for row in rows if row["split"] == split and row["role"] == "unknown"]
    if len(known) != 428 or len(unknown) != 424:
        raise AssertionError("unexpected single-query denominators")
    accepted = lambda row: tau is not None and row[score_key] >= tau - 1e-12
    kc = sum(accepted(row) and row["top1_correct"] for row in known)
    kw = sum(accepted(row) and not row["top1_correct"] for row in known)
    ua = sum(accepted(row) for row in unknown)
    tc = sum(row["top1_correct"] for row in known)
    return {
        "known_n": len(known), "unknown_n": len(unknown), "closed_top1_correct": tc,
        "closed_top1": tc / len(known), "correct_accept": kc, "known_wrong_accept": kw,
        "unknown_accept": ua, "tar": kc / len(known), "tar_wilson95": wilson(kc, len(known)),
        "far": ua / len(unknown), "far_wilson95": wilson(ua, len(unknown)),
    }


def losses_from_scores_by_identity(rows: list[dict], score_key: str, grid: np.ndarray) -> tuple[np.ndarray, list[str]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["split"] == "calibration" and row["role"] == "unknown":
            grouped[row["identity"]].append(float(row[score_key]))
    identities = sorted(grouped)
    if len(identities) != 106 or any(len(grouped[name]) != 4 for name in identities):
        raise AssertionError("each calibration unknown must contribute four queries")
    losses = np.zeros((len(identities), len(grid)), dtype=np.float64)
    for i, name in enumerate(identities):
        scores = np.sort(np.asarray(grouped[name], dtype=np.float64))[::-1]
        losses[i] = np.mean(scores[:, None] >= grid[None, :], axis=0)
    return losses, identities


def protocol_point(rows: list[dict], method: str, alpha: float) -> dict:
    raw = method.startswith("raw")
    empirical = "empirical" in method
    score_key = "raw_top1" if raw else "z_top1"
    grid = RAW_GRID if raw else NORM_GRID
    if empirical:
        cal_known = [row for row in rows if row["split"] == "calibration" and row["role"] == "known"]
        cal_unknown = [row for row in rows if row["split"] == "calibration" and row["role"] == "unknown"]
        tau = empirical_threshold(
            [row[score_key] for row in cal_known], [row["top1_correct"] for row in cal_known],
            [row[score_key] for row in cal_unknown], grid, alpha,
        )
        bound = None
    else:
        losses, _ = losses_from_scores_by_identity(rows, score_key, grid)
        tau, bound = crc_threshold(losses, grid, alpha)
    calibration = summarize_single(rows, score_key, tau, "calibration")
    test = summarize_single(rows, score_key, tau, "test")
    return {"method": method, "alpha": alpha, "score": "raw_cosine" if raw else "cohort_T_z",
            "threshold": tau, "always_abstain": tau is None, "grid_step": 0.0025 if raw else 0.05,
            "calibration_risk_bound": bound, "calibration_far": calibration["far"],
            "calibration": calibration, "test": test}


def identity_single_rates(rows: list[dict], score_key: str, tau: float | None, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            grouped[row["identity"]].append(row)
    known_ids = sorted(name for name, group in grouped.items() if group[0]["role"] == "known")
    unknown_ids = sorted(name for name, group in grouped.items() if group[0]["role"] == "unknown")
    def accept(row: dict) -> bool:
        return tau is not None and row[score_key] >= tau - 1e-12
    known = np.asarray([np.mean([accept(row) and row["top1_correct"] for row in grouped[name]]) for name in known_ids])
    unknown = np.asarray([np.mean([accept(row) for row in grouped[name]]) for name in unknown_ids])
    if len(known) != 107 or len(unknown) != 106:
        raise AssertionError("unexpected identity units")
    return known, unknown


def bootstrap_delta(a_known: np.ndarray, a_unknown: np.ndarray,
                    b_known: np.ndarray, b_unknown: np.ndarray) -> dict:
    if len(a_known) != len(b_known) or len(a_unknown) != len(b_unknown):
        raise AssertionError("paired bootstrap lengths differ")
    rng = np.random.default_rng(SEED)
    dk = a_known - b_known
    du = a_unknown - b_unknown
    ki = rng.integers(0, len(dk), size=(BOOTSTRAPS, len(dk)))
    ui = rng.integers(0, len(du), size=(BOOTSTRAPS, len(du)))
    kboot = dk[ki].mean(axis=1) * 100
    uboot = du[ui].mean(axis=1) * 100
    return {"delta_tar_pp": float(dk.mean() * 100), "delta_far_pp": float(du.mean() * 100),
            "delta_tar_ci95_pp": [float(x) for x in np.quantile(kboot, [0.025, 0.975])],
            "delta_far_ci95_pp": [float(x) for x in np.quantile(uboot, [0.025, 0.975])]}


def evaluate_p1(rows_by_model: dict[str, list[dict]]) -> dict:
    methods = ("raw_empirical", "norm_empirical", "raw_crc", "norm_crc")
    result = {}
    for model, rows in rows_by_model.items():
        points = [protocol_point(rows, method, alpha) for alpha in ALPHAS for method in methods]
        by_key = {(p["method"], p["alpha"]): p for p in points}
        for alpha in ALPHAS:
            raw_k, raw_u = identity_single_rates(rows, "raw_top1", by_key[("raw_empirical", alpha)]["threshold"])
            t_k, t_u = identity_single_rates(rows, "z_top1", by_key[("norm_crc", alpha)]["threshold"])
            by_key[("norm_crc", alpha)]["delta_vs_raw_empirical"] = bootstrap_delta(t_k, t_u, raw_k, raw_u)
            tn_k, tn_u = identity_single_rates(rows, "z_top1", by_key[("norm_empirical", alpha)]["threshold"])
            by_key[("norm_crc", alpha)]["delta_vs_norm_empirical"] = bootstrap_delta(t_k, t_u, tn_k, tn_u)
        p = by_key[("norm_crc", 0.05)]
        base = by_key[("raw_empirical", 0.05)]
        gate = {
            "closed_top1_identical_every_query": all(row["top1_norm_equals_raw"] for row in rows),
            "far_not_higher_than_raw_empirical": p["test"]["far"] <= base["test"]["far"],
            "tar_not_lower_than_raw_empirical": p["test"]["tar"] >= base["test"]["tar"],
        }
        gate["p1_supported_at_alpha_0.05"] = all(gate.values())
        result[model] = {"operating_points": {f"{m}@{a}": by_key[(m, a)] for m, a in by_key}, "gate": gate}
    return result


def flatten_single_rows(rows: list[dict]) -> None:
    for row in rows:
        for key, value in list(row.items()):
            if isinstance(value, (np.bool_,)):
                row[key] = bool(value)
            elif isinstance(value, (np.floating, np.integer)):
                row[key] = float(value) if isinstance(value, np.floating) else int(value)


def encode_trajectory_rows(items: list[dict], embeddings: dict[str, np.ndarray],
                           quality: dict[str, dict], model: str) -> list[dict]:
    galleries = {split: build_gallery(items, embeddings, split) for split in ("calibration", "test")}
    cohort = galleries["calibration"][1]

    def score_vec(vector: np.ndarray | None, split: str) -> dict:
        if vector is None:
            return {"top1": "ABSTAIN_NO_VALID", "z": None, "margin": None, "correct": False}
        names, gallery = galleries[split]
        out = normalize_scores(vector, gallery, cohort)
        idx, ztop, zmargin = top1(out["norm"])
        return {"top1": names[idx], "z": ztop, "margin": zmargin, "correct": None}

    rows: list[dict] = []
    for item in items:
        split, identity, role = item["split"], item["identity"], item["role"]
        names, _ = galleries[split]
        query_entries = item["images"][2:]
        qvecs = [normalize(embeddings[entry["file_name"]]) for entry in query_entries]
        weights = []
        valid = []
        for entry in query_entries:
            q = quality[entry["file_name"]]
            ok = quality_is_valid(q)
            valid.append(ok)
            weights.append(float(q["weight"]) if ok else 0.0)
        bases = {
            "T_B0": qvecs[0],
            "T_B2": normalize(np.mean(qvecs[:2], axis=0)),
            "T_B4_equal": normalize(np.mean(qvecs, axis=0)),
        }
        row: dict = {"model": model, "identity": identity, "split": split, "role": role,
                     "valid_count": int(sum(valid)), "w0": weights[0], "w1": weights[1],
                     "w2": weights[2], "w3": weights[3]}
        for base_name, vector in bases.items():
            got = score_vec(vector, split)
            row[f"{base_name}_top1"] = got["top1"]
            row[f"{base_name}_z"] = got["z"]
            row[f"{base_name}_correct"] = bool(role == "known" and got["top1"] == identity)
        for prefix_name, use_weights in (("A1", True), ("A1_equal", False)):
            for t in range(1, 5):
                sel = list(range(t))
                if use_weights:
                    ws = np.asarray([weights[i] if valid[i] else 0.0 for i in sel], dtype=np.float64)
                else:
                    ws = np.asarray([1.0 if valid[i] else 0.0 for i in sel], dtype=np.float64)
                vecs = np.stack([qvecs[i] for i in sel]).astype(np.float32) if sel else np.zeros((0, 512), np.float32)
                fused = weighted_fusion(vecs, ws) if len(sel) else None
                # weighted_fusion receives all prefix frames; zero-weight frames drop out.
                got = score_vec(fused, split)
                row[f"{prefix_name}_t{t}_top1"] = got["top1"]
                row[f"{prefix_name}_t{t}_z"] = got["z"]
                row[f"{prefix_name}_t{t}_correct"] = bool(role == "known" and got["top1"] == identity)
            row[f"{prefix_name}_final_correct"] = row[f"{prefix_name}_t4_correct"]
        rows.append(row)
    return rows


def policy_single(rows: list[dict], base: str, alpha: float) -> dict:
    cal_unknown = [row for row in rows if row["split"] == "calibration" and row["role"] == "unknown"]
    cal_known = [row for row in rows if row["split"] == "calibration" and row["role"] == "known"]
    zkey = f"{base}_z"
    ckey = f"{base}_correct"
    grid = NORM_GRID
    # One trajectory/identity for fixed budgets: loss is its single acceptance indicator.
    scores_by_id = {row["identity"]: float(row[zkey]) for row in cal_unknown}
    identities = sorted(scores_by_id)
    scores = np.asarray([scores_by_id[name] for name in identities])
    losses = (scores[:, None] >= grid[None, :]).astype(np.float64)
    tau, bound = crc_threshold(losses, grid, alpha)
    cal_tar = np.mean([row[zkey] >= (tau if tau is not None else math.inf) and row[ckey] for row in cal_known])
    return single_trajectory_stats(rows, base, tau, bound=bound, calibration_tar=float(cal_tar))


def single_trajectory_stats(rows: list[dict], base: str, tau: float | None, *,
                            bound: float | None, calibration_tar: float) -> dict:
    zkey, ckey, topkey = f"{base}_z", f"{base}_correct", f"{base}_top1"
    frames_budget = {"T_B0": 1, "T_B2": 2, "T_B4_equal": 4}[base]
    def decision(row: dict) -> tuple[bool, bool, int]:
        accepted = tau is not None and float(row[zkey]) >= tau - 1e-12
        return accepted, accepted and bool(row[ckey]), frames_budget
    return aggregate_policy(rows, decision, tau, extra={"calibration_risk_bound": bound,
                                                         "calibration_tar": calibration_tar})


def aggregate_policy(rows: list[dict], decision, tau: float | None, extra: dict | None = None) -> dict:
    def stats(split: str) -> dict:
        known = [row for row in rows if row["split"] == split and row["role"] == "known"]
        unknown = [row for row in rows if row["split"] == split and row["role"] == "unknown"]
        kc = kw = ua = frames_known = frames_unknown = 0
        frame_hist = {1: 0, 2: 0, 3: 0, 4: 0}
        for row in known:
            accepted, correct, frames = decision(row)
            kc += int(accepted and correct)
            kw += int(accepted and not correct)
            frames_known += frames
            frame_hist[frames] += 1
        for row in unknown:
            accepted, _, frames = decision(row)
            ua += int(accepted)
            frames_unknown += frames
            frame_hist[frames] += 1
        return {"known_n": len(known), "unknown_n": len(unknown), "correct_accept": kc,
                "known_wrong_accept": kw, "unknown_accept": ua, "tar": kc / len(known),
                "tar_wilson95": wilson(kc, len(known)), "far": ua / len(unknown),
                "far_wilson95": wilson(ua, len(unknown)), "known_mean_frames": frames_known / len(known),
                "unknown_mean_frames": frames_unknown / len(unknown),
                "overall_mean_frames": (frames_known + frames_unknown) / (len(known) + len(unknown)),
                "frames_hist": {str(k): v for k, v in frame_hist.items()}}
    out = {"threshold": tau, "always_abstain": tau is None, "test": stats("test"), "calibration": stats("calibration")}
    if extra:
        out.update(extra)
    return out


def policy_sequential(rows: list[dict], prefix: str, alpha: float) -> dict:
    grid = NORM_GRID
    cal_unknown = [row for row in rows if row["split"] == "calibration" and row["role"] == "unknown"]
    max_scores = []
    for row in cal_unknown:
        values = [row[f"{prefix}_t{t}_z"] for t in range(1, 5) if row[f"{prefix}_t{t}_z"] is not None]
        max_scores.append(max(values) if values else -math.inf)
    max_scores = np.asarray(max_scores, dtype=np.float64)
    # Sort by identity for auditability; CRC only depends on the multiset.
    order = np.argsort([row["identity"] for row in cal_unknown])
    max_scores = max_scores[order]
    losses = (max_scores[:, None] >= grid[None, :]).astype(np.float64)
    tau, bound = crc_threshold(losses, grid, alpha)
    def decision(row: dict) -> tuple[bool, bool, int]:
        for t in range(1, 5):
            z = row[f"{prefix}_t{t}_z"]
            if z is not None and tau is not None and float(z) >= tau - 1e-12:
                return True, bool(row[f"{prefix}_t{t}_correct"]), t
        return False, False, 4
    return aggregate_policy(rows, decision, tau, extra={"calibration_risk_bound": bound})


def policy_identity_rates(rows: list[dict], kind: str, prefix_or_base: str,
                          tau: float | None) -> tuple[np.ndarray, np.ndarray]:
    grouped: dict[str, dict] = {}
    for row in rows:
        if row["split"] == "test":
            grouped[row["identity"]] = row
    known_ids = sorted(name for name, row in grouped.items() if row["role"] == "known")
    unknown_ids = sorted(name for name, row in grouped.items() if row["role"] == "unknown")
    def outcome(row: dict) -> tuple[bool, bool]:
        if kind == "single":
            accepted = tau is not None and float(row[f"{prefix_or_base}_z"]) >= tau - 1e-12
            return accepted and bool(row[f"{prefix_or_base}_correct"]), accepted
        for t in range(1, 5):
            z = row[f"{prefix_or_base}_t{t}_z"]
            if z is not None and tau is not None and float(z) >= tau - 1e-12:
                return bool(row[f"{prefix_or_base}_t{t}_correct"]), True
        return False, False
    known = np.asarray([float(outcome(grouped[name])[0]) for name in known_ids])
    unknown = np.asarray([float(outcome(grouped[name])[1]) for name in unknown_ids])
    return known, unknown


def evaluate_trajectory(rows_by_model: dict[str, list[dict]]) -> dict:
    result = {}
    for model, rows in rows_by_model.items():
        for r in rows:
            for key in list(r):
                if isinstance(r[key], np.bool_):
                    r[key] = bool(r[key])
                elif isinstance(r[key], np.floating):
                    r[key] = float(r[key])
        points = {}
        for alpha in ALPHAS:
            for base in ("T_B0", "T_B2", "T_B4_equal"):
                points[(base, alpha)] = policy_single(rows, base, alpha)
            for prefix in ("A1", "A1_equal"):
                points[(prefix, alpha)] = policy_sequential(rows, prefix, alpha)
        known_tests = [row for row in rows if row["split"] == "test" and row["role"] == "known"]
        closed = {}
        for name, ckey in (("legacy_single_all_queries", None), ("T_B0", "T_B0_correct"),
                           ("T_B2", "T_B2_correct"), ("T_B4_equal", "T_B4_equal_correct"),
                           ("A1_weighted_final", "A1_final_correct"), ("A1_equal_final", "A1_equal_final_correct")):
            if ckey is None:
                closed[name] = {"correct": 402 if model == "fp32" else 392, "n": 428, "rate": (402 if model == "fp32" else 392) / 428,
                                "source": "legacy per-query single-frame baseline; retained for reference"}
            else:
                count = sum(bool(row[ckey]) for row in known_tests)
                closed[name] = {"correct": count, "n": len(known_tests), "rate": count / len(known_tests)}
        p05 = points[("A1", 0.05)]
        b2 = points[("T_B2", 0.05)]
        eq = points[("A1_equal", 0.05)]
        b4 = points[("T_B4_equal", 0.05)]
        gate = {
            "top1_not_lower_than_legacy_single": closed["A1_weighted_final"]["rate"] >= closed["legacy_single_all_queries"]["rate"],
            "top1_not_lower_than_T_B0": closed["A1_weighted_final"]["rate"] >= closed["T_B0"]["rate"],
            "top1_not_lower_than_T_B2": closed["A1_weighted_final"]["rate"] >= closed["T_B2"]["rate"],
            "tar_higher_than_T_B2": p05["test"]["tar"] > b2["test"]["tar"],
            "far_not_higher_than_T_B2": p05["test"]["far"] <= b2["test"]["far"],
        }
        gate["GO_at_alpha_0.05"] = all(gate.values())
        gate["quality_weight_supported_by_ablation"] = bool(
            gate["GO_at_alpha_0.05"] and p05["test"]["tar"] > eq["test"]["tar"]
            and p05["test"]["far"] <= eq["test"]["far"]
            and closed["A1_weighted_final"]["rate"] > closed["T_B4_equal"]["rate"]
        )
        deltas = {}
        for alpha in ALPHAS:
            a_k, a_u = policy_identity_rates(rows, "seq", "A1", points[("A1", alpha)]["threshold"])
            for comparator, kind in (("T_B2", "single"), ("T_B0", "single"), ("A1_equal", "seq")):
                b_k, b_u = policy_identity_rates(rows, kind, comparator, points[(comparator, alpha)]["threshold"])
                deltas[(comparator, alpha)] = bootstrap_delta(a_k, a_u, b_k, b_u)
        result[model] = {"operating_points": {f"{k[0]}@{k[1]}": v for k, v in points.items()},
                         "closed_top1": closed, "gate": gate, "deltas_A1_minus": {f"{k[0]}@{k[1]}": v for k, v in deltas.items()}}
    return result


def latency_benchmark(items: list[dict]) -> dict:
    # Fixed 200 calibration queries in plan order; preprocessing is outside the timed region.
    selected = []
    for item in items:
        if item["split"] == "calibration":
            selected.extend(entry["file_name"] for entry in item["images"][2:])
    selected = selected[:200]
    detector = FaceDetector()
    aligned_images = []
    for name in selected:
        image = cv2.imdecode(np.fromfile(AGE / name, dtype=np.uint8), cv2.IMREAD_COLOR)
        aligned, _ = detect_align(image, detector)
        aligned_images.append(aligned)
    gc.collect()
    embedders = {model: FaceEmbedder(MODEL_PATHS[model]) for model in ("fp32", "int8", "adaface")}
    for embedder in embedders.values():
        for image in aligned_images[:10]:
            embedder.embed(image)
    # Five passes, rotating model order, guard against transient host CPU stalls.
    # The reported primary location is the median of the five per-pass medians;
    # pooled mean/P95 and every pass median remain in the JSON for inspection.
    timings: dict[str, list[float]] = {model: [] for model in embedders}
    orders = (
        ("fp32", "int8", "adaface"), ("int8", "adaface", "fp32"), ("adaface", "fp32", "int8"),
        ("fp32", "int8", "adaface"), ("int8", "adaface", "fp32"),
    )
    pass_medians: dict[str, list[float]] = {model: [] for model in embedders}
    for pass_index, order in enumerate(orders):
        if pass_index:
            time.sleep(1.0)
        for model in order:
            one_pass = []
            for image in aligned_images:
                start = time.perf_counter_ns()
                embedders[model].embed(image)
                one_pass.append((time.perf_counter_ns() - start) / 1e6)
            timings[model].extend(one_pass)
            pass_medians[model].append(float(np.median(one_pass)))
    results = {}
    for model, arr_list in timings.items():
        arr = np.asarray(arr_list)
        results[model] = {"n": len(arr_list), "passes": len(orders), "images_per_pass": 200,
                          "mean_ms": float(arr.mean()), "median_ms": float(np.median(pass_medians[model])),
                          "pooled_median_ms": float(np.median(arr)),
                          "p95_ms": float(np.quantile(arr, 0.95)), "min_ms": float(arr.min()), "max_ms": float(arr.max()),
                          "pass_medians_ms": pass_medians[model],
                          "model_bytes": MODEL_PATHS[model].stat().st_size,
                          "model_sha256": file_hash(MODEL_PATHS[model]),
                          "unit": "embedding_only_batch1_CPUExecutionProvider"}
        print(model, "latency", results[model]["median_ms"], "ms passes", pass_medians[model], flush=True)
    return results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan_meta, items, files = load_plan()
    prereg_hash = file_hash(PREREG)
    if file_hash(MODEL_PATHS["adaface"]) != ADAFACE_SHA256:
        raise AssertionError("AdaFace ONNX SHA-256 mismatch")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    print("extracting quality features and AdaFace embeddings", flush=True)
    quality, ada_emb = extract_quality_and_adaface(items, files)
    old_fp32 = load_old_embeddings("fp32", files)
    old_int8 = load_old_embeddings("int8", files)
    embeddings = {"fp32": old_fp32, "int8": old_int8, "adaface": ada_emb}
    single_rows = {model: build_single_rows(items, emb, model) for model, emb in embeddings.items()}
    for rows in single_rows.values():
        flatten_single_rows(rows)
    write_csv(OUT / "per_query_protocol_fp32_int8_adaface.csv", [row for model in ("fp32", "int8", "adaface") for row in single_rows[model]])
    p1 = evaluate_p1({"fp32": single_rows["fp32"], "int8": single_rows["int8"]})
    print("P1 evaluated", flush=True)
    trajectory_rows = {model: encode_trajectory_rows(items, embeddings[model], quality, model)
                       for model in ("fp32", "int8")}
    write_csv(OUT / "per_identity_trajectory.csv", [row for model in ("fp32", "int8") for row in trajectory_rows[model]])
    a1 = evaluate_trajectory(trajectory_rows)
    print("A1 evaluated", flush=True)
    ada_p1 = evaluate_p1({"adaface": single_rows["adaface"]})
    # H2a: paired exact one-sided McNemar over the same 428 known test queries.
    base_test = [row for row in single_rows["fp32"] if row["split"] == "test" and row["role"] == "known"]
    ada_test = [row for row in single_rows["adaface"] if row["split"] == "test" and row["role"] == "known"]
    if [(r["identity"], r["query_index"]) for r in base_test] != [(r["identity"], r["query_index"]) for r in ada_test]:
        raise AssertionError("McNemar pairing order mismatch")
    b = sum(ada["top1_correct"] and not base["top1_correct"] for ada, base in zip(ada_test, base_test))
    c = sum(base["top1_correct"] and not ada["top1_correct"] for ada, base in zip(ada_test, base_test))
    n_disc = b + c
    p_value = (sum(math.comb(n_disc, k) for k in range(b, n_disc + 1)) / (2 ** n_disc)) if n_disc else 1.0
    base_ada = ada_p1["adaface"]["operating_points"]["norm_crc@0.05"]["test"]
    fp32_normcrc = p1["fp32"]["operating_points"]["norm_crc@0.05"]["test"]
    int8_normcrc = p1["int8"]["operating_points"]["norm_crc@0.05"]["test"]
    h2a = {"adaface_correct": sum(r["top1_correct"] for r in ada_test), "baseline_correct": sum(r["top1_correct"] for r in base_test),
           "n": len(ada_test), "discordant_adaface_only": b, "discordant_baseline_only": c,
           "one_sided_exact_mcnemar_p": p_value,
           "pass": sum(r["top1_correct"] for r in ada_test) > sum(r["top1_correct"] for r in base_test) and p_value < 0.05}
    h2b = {"alpha": 0.05, "adaface_test": base_ada, "baseline_fp32_test": fp32_normcrc,
           "int8_test_reference": int8_normcrc,
           "pass": base_ada["tar"] > fp32_normcrc["tar"] and base_ada["far"] <= fp32_normcrc["far"]}
    a_k, a_u = identity_single_rates(single_rows["adaface"], "z_top1", ada_p1["adaface"]["operating_points"]["norm_crc@0.05"]["threshold"])
    b_k, b_u = identity_single_rates(single_rows["fp32"], "z_top1", p1["fp32"]["operating_points"]["norm_crc@0.05"]["threshold"])
    h2b["delta_vs_fp32"] = bootstrap_delta(a_k, a_u, b_k, b_u)
    a2_gate = {"H2a": h2a, "H2b": h2b, "overall_pass": bool(h2a["pass"] and h2b["pass"])}
    print("benchmarking embedding latency", flush=True)
    latency = latency_benchmark(items)
    metadata = {
        "started": started, "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg": str(PREREG.relative_to(ROOT)), "prereg_sha256": prereg_hash,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "seed": SEED, "bootstraps": BOOTSTRAPS,
        "grids": {"raw": [float(RAW_GRID[0]), float(RAW_GRID[-1]), 0.0025, len(RAW_GRID)],
                  "norm": [float(NORM_GRID[0]), float(NORM_GRID[-1]), 0.05, len(NORM_GRID)]},
        "adaface_sha256_expected": ADAFACE_SHA256, "adaface_sha256_observed": file_hash(MODEL_PATHS["adaface"]),
        "source_plan": str((OLD / "plan.json").relative_to(ROOT)),
        "reused_old_cache": True, "not_independent_confirmation": True,
    }
    results = {"metadata": metadata,
               "protocol_extension_P1": p1,
               "trajectory_A1": a1,
               "representation_A2": {"encoder_protocol": ada_p1, "H2a": h2a, "H2b": h2b,
                                     "latency_and_model_size": latency, "gate": {"overall_pass": a2_gate["overall_pass"]}}}
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "P1_fp32_supported": p1["fp32"]["gate"]["p1_supported_at_alpha_0.05"],
        "P1_int8_supported": p1["int8"]["gate"]["p1_supported_at_alpha_0.05"],
        "A1_fp32_GO": a1["fp32"]["gate"]["GO_at_alpha_0.05"],
        "A1_fp32_quality_weight_supported": a1["fp32"]["gate"]["quality_weight_supported_by_ablation"],
        "A1_int8_GO": a1["int8"]["gate"]["GO_at_alpha_0.05"],
        "A2_H2a": h2a["pass"], "A2_H2b": h2b["pass"], "A2_overall": a2_gate["overall_pass"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    files_to_hash = ["results.json", "summary.json", "quality_features.csv", "per_identity_trajectory.csv",
                     "per_query_protocol_fp32_int8_adaface.csv"]
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{file_hash(OUT / name)}  {name}" for name in files_to_hash) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
