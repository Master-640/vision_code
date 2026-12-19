"""Aligned AgeDB follow-up to the preregistered FAR exploration.

Pre-registrations: docs/02_软件与算法/prereg_far_exploration_20261218.md (v0) and
docs/02_软件与算法/prereg_far_exploration_aligned_20261218.md (v1).
The script never changes the frozen LFW results. It rebuilds AgeDB's
person-disjoint split from metadata, embeds the selected images with the
existing FP32/INT8 models, selects thresholds only on calibration, then reports
held-out test metrics once.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.embedder import FaceEmbedder  # noqa: E402
from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402

OUT = ROOT / "outputs" / "far_exploration_20261218_aligned"
AGE = ROOT / "data" / "agedb" / "train"
LFW = ROOT / "data" / "lfw_full.parquet"
PREFIX = "GlassID-AgeDB-20261218|"
IMAGE_PREFIX = "GlassID-AgeDB-img-20261218|"
SEED = 20261218
BOOTSTRAPS = 2000
GRID = tuple(round(0.05 + 0.005 * i, 3) for i in range(171))
MODELS = {
    "fp32": ROOT / "assets" / "models" / "mobilefacenet.onnx",
    "int8": ROOT / "outputs" / "quantization" / "mobilefacenet_int8_qdq.onnx",
}


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("embedding norm is invalid")
    return vector / norm


def identity_key(value: str, prefix: str) -> str:
    return hashlib.sha256((prefix + value).encode("utf-8")).hexdigest()


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z]", "", value.lower())


def build_plan() -> tuple[list[dict], dict]:
    rows = list(csv.DictReader((AGE / "metadata.csv").open(encoding="utf-8")))
    counts = defaultdict(int)
    by_identity: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        counts[row["identity"]] += 1
        by_identity[row["identity"]].append(row)
    lfw_names = {
        norm_name(name.rsplit("_", 1)[0])
        for name in pq.read_table(LFW, columns=["filename"]).column("filename").to_pylist()
    }
    eligible = sorted(
        (name for name in counts if norm_name(name) not in lfw_names and counts[name] >= 6),
        key=lambda name: identity_key(name, PREFIX),
    )
    if len(eligible) != 426:
        raise AssertionError(f"expected 426 eligible identities, got {len(eligible)}")
    items = []
    for split, names in (("calibration", eligible[::2]), ("test", eligible[1::2])):
        for index, name in enumerate(names):
            chosen = sorted(
                by_identity[name],
                key=lambda row: identity_key(row["source_filename"], IMAGE_PREFIX),
            )[:6]
            if len(chosen) != 6:
                raise AssertionError(f"{name} has fewer than 6 selected images")
            items.append({
                "identity": name,
                "split": split,
                "role": "known" if index % 2 == 0 else "unknown",
                "images": [{"file_name": row["file_name"], "source": row["source_filename"]}
                           for row in chosen],
            })
    for split in ("calibration", "test"):
        group = [item for item in items if item["split"] == split]
        if (len(group), sum(item["role"] == "known" for item in group),
                sum(item["role"] == "unknown" for item in group)) != (213, 107, 106):
            raise AssertionError(f"unexpected plan counts for {split}")
        for item in group:
            for entry in item["images"]:
                if not (AGE / entry["file_name"]).exists():
                    raise FileNotFoundError(AGE / entry["file_name"])
    return items, {"metadata_rows": len(rows), "age_identities": len(counts),
                   "lfw_name_matches_removed": sum(norm_name(n) in lfw_names for n in counts),
                   "eligible_ge6": len(eligible), "selected_images": len(items) * 6}


def prepare_input(detector: FaceDetector, image: np.ndarray) -> tuple[np.ndarray, dict]:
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
        return aligned, {"branch": "direct_resize_fallback", "n_faces": 0,
                         "bbox": "", "det_score": ""}
    face = max(faces, key=lambda item: int(item["bbox"][2]) * int(item["bbox"][3]))
    aligned = align_face(used, face["landmarks"])
    return aligned, {"branch": branch, "n_faces": len(faces),
                     "bbox": " ".join(str(int(x)) for x in face["bbox"]),
                     "det_score": float(face["score"])}


def embed_plan(plan: list[dict], model: str, detector: FaceDetector) -> dict[str, np.ndarray]:
    OUT.mkdir(parents=True, exist_ok=True)
    file_names = sorted({entry["file_name"] for item in plan for entry in item["images"]})
    cache = OUT / f"embeddings_{model}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if data["files"].tolist() == file_names:
            print(f"{model}: loaded {len(file_names)} cached embeddings", flush=True)
            return dict(zip(file_names, data["embeddings"]))
        raise RuntimeError(f"stale embedding cache: {cache}")
    embedder = FaceEmbedder(MODELS[model])
    details = {
        entry["file_name"]: (item["identity"], item["split"], item["role"],
                             "enroll" if position < 2 else f"query{position - 2}")
        for item in plan for position, entry in enumerate(item["images"])
    }
    arrays = []
    audit = []
    branch_counts: dict[str, int] = defaultdict(int)
    for index, file_name in enumerate(file_names, 1):
        # AgeDB has non-ASCII source filenames; cv2.imread is unreliable on them on Windows.
        image = cv2.imdecode(np.fromfile(AGE / file_name, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode {file_name}")
        aligned, info = prepare_input(detector, image)
        branch_counts[info["branch"]] += 1
        identity, split, role, position = details[file_name]
        audit.append({"file_name": file_name, "identity": identity, "split": split,
                      "role": role, "position": position, **info})
        vector = embedder.embed(aligned)
        if not np.isfinite(vector).all():
            raise AssertionError(f"non-finite embedding for {file_name}")
        arrays.append(vector)
        if index % 250 == 0 or index == len(file_names):
            print(f"{model}: {index}/{len(file_names)} branches={dict(branch_counts)}", flush=True)
    matrix = np.stack(arrays).astype(np.float32)
    np.savez_compressed(cache, files=np.asarray(file_names), embeddings=matrix)
    if not (OUT / "preprocess_audit.csv").exists():
        write_csv(OUT / "preprocess_audit.csv", audit)
    return dict(zip(file_names, matrix))


def galleries(plan: list[dict], embeddings: dict[str, np.ndarray]) -> dict[str, list[tuple[str, np.ndarray]]]:
    result: dict[str, list[tuple[str, np.ndarray]]] = {}
    for split in ("calibration", "test"):
        gallery = []
        for item in plan:
            if item["split"] != split or item["role"] != "known":
                continue
            first, second = item["images"][:2]
            refs = [normalize(embeddings[first["file_name"]]),
                    normalize(embeddings[second["file_name"]])]
            gallery.append((item["identity"], normalize(np.mean(refs, axis=0))))
        if len(gallery) != 107:
            raise AssertionError(f"gallery size for {split}: {len(gallery)}")
        result[split] = gallery
    return result


def score_query(gallery: list[tuple[str, np.ndarray]], vector: np.ndarray) -> tuple[str, float, float, float]:
    names = [name for name, _ in gallery]
    scores = np.stack([proto for _, proto in gallery]) @ vector
    order = np.argsort(-scores, kind="stable")
    top1 = names[int(order[0])]
    return top1, float(scores[order[0]]), float(scores[order[1]]), float(scores[order[0]] - scores[order[1]])


def build_single_rows(plan: list[dict], embeddings: dict[str, np.ndarray],
                      gals: dict[str, list[tuple[str, np.ndarray]]]) -> list[dict]:
    rows = []
    for item in plan:
        for query_index, entry in enumerate(item["images"][2:]):
            top1, top1_score, top2_score, margin = score_query(
                gals[item["split"]], normalize(embeddings[entry["file_name"]]))
            rows.append({
                "identity": item["identity"], "split": item["split"], "role": item["role"],
                "query_index": query_index, "source": entry["source"], "top1": top1,
                "top1_correct": item["role"] == "known" and top1 == item["identity"],
                "score_top1": top1_score, "score_top2": top2_score, "margin": margin,
            })
    return rows


def build_pair_rows(plan: list[dict], embeddings: dict[str, np.ndarray],
                    gals: dict[str, list[tuple[str, np.ndarray]]],
                    single_rows: list[dict], mode: str) -> list[dict]:
    by_query = {(row["identity"], row["query_index"]): row for row in single_rows}
    rows = []
    for item in plan:
        name, split = item["identity"], item["split"]
        first, second = item["images"][2:4]
        q0 = by_query[(name, 0)]
        q1 = by_query[(name, 1)]
        if mode == "mean":
            fused = normalize(np.mean([
                normalize(embeddings[first["file_name"]]),
                normalize(embeddings[second["file_name"]]),
            ], axis=0))
            top1, top1_score, top2_score, margin = score_query(gals[split], fused)
            accepted_top1 = top1
            correct = item["role"] == "known" and top1 == name
            score = top1_score
        elif mode == "unanimous":
            agree = q0["top1"] == q1["top1"]
            accepted_top1 = q0["top1"] if agree else "DISAGREE"
            correct = bool(item["role"] == "known" and q0["top1_correct"] and q1["top1_correct"])
            score = min(q0["score_top1"], q1["score_top1"]) if agree else -1.0
            top2_score = max(q0["score_top2"], q1["score_top2"])
            margin = 0.0
        else:
            raise ValueError(mode)
        rows.append({
            "identity": name, "split": split, "role": item["role"], "pair": "q0_q1",
            "top1": accepted_top1, "top1_correct": correct, "score_top1": score,
            "score_top2": top2_score, "margin": margin,
        })
    return rows


def choose_tau(rows: list[dict], alpha: float) -> float:
    calibration = [row for row in rows if row["split"] == "calibration"]
    known = [row for row in calibration if row["role"] == "known"]
    unknown = [row for row in calibration if row["role"] == "unknown"]
    best_key = None
    best_tau = None
    for tau in GRID:
        accepted_u = sum(row["score_top1"] >= tau for row in unknown)
        if accepted_u / len(unknown) > alpha + 1e-12:
            continue
        accepted_k = sum(row["score_top1"] >= tau and row["top1_correct"] for row in known)
        key = (accepted_k, tau)
        if best_key is None or key > best_key:
            best_key, best_tau = key, tau
    if best_tau is None:
        raise RuntimeError(f"no feasible threshold for alpha={alpha}")
    return float(best_tau)


def summarize(rows: list[dict], tau: float | None = None, include_calibration: bool = False) -> dict:
    out = {}
    splits = ("calibration", "test") if include_calibration else ("test",)
    for split in splits:
        known = [row for row in rows if row["split"] == split and row["role"] == "known"]
        unknown = [row for row in rows if row["split"] == split and row["role"] == "unknown"]
        accepted = (lambda row: tau is not None and row["score_top1"] >= tau)
        kc = sum(accepted(row) and row["top1_correct"] for row in known)
        kw = sum(accepted(row) and not row["top1_correct"] for row in known)
        ua = sum(accepted(row) for row in unknown)
        top1 = sum(row["top1_correct"] for row in known)
        out[split] = {
            "known_n": len(known), "unknown_n": len(unknown),
            "closed_set_top1_correct": top1, "closed_set_top1": top1 / len(known),
            "closed_set_top1_wilson95": wilson(top1, len(known)),
            "correct_accept": kc, "known_wrong_accept": kw,
            "unknown_accept": ua, "tar": kc / len(known), "tar_wilson95": wilson(kc, len(known)),
            "far": ua / len(unknown), "far_wilson95": wilson(ua, len(unknown)),
        }
        if tau is not None:
            out[split]["tau"] = tau
    return out


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [center - half, center + half]


def identity_rates(rows: list[dict], tau: float) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    known_ids = sorted({row["identity"] for row in rows if row["role"] == "known"})
    unknown_ids = sorted({row["identity"] for row in rows if row["role"] == "unknown"})
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["identity"]].append(row)
    known = np.array([
        np.mean([row["score_top1"] >= tau and row["top1_correct"] for row in grouped[name]])
        for name in known_ids
    ])
    unknown = np.array([
        np.mean([row["score_top1"] >= tau for row in grouped[name]])
        for name in unknown_ids
    ])
    return known, unknown, known_ids, unknown_ids


def bootstrap_deltas(base_rows: list[dict], base_tau: float, cand_rows: list[dict], cand_tau: float) -> dict:
    base_k, base_u, known_ids, unknown_ids = identity_rates(base_rows, base_tau)
    cand_k, cand_u, known_ids2, unknown_ids2 = identity_rates(cand_rows, cand_tau)
    if known_ids != known_ids2 or unknown_ids != unknown_ids2:
        raise AssertionError("paired bootstrap identity mismatch")
    dk = cand_k - base_k
    du = cand_u - base_u
    rng = np.random.default_rng(SEED)
    dk_samples = rng.integers(0, len(dk), size=(BOOTSTRAPS, len(dk)))
    du_samples = rng.integers(0, len(du), size=(BOOTSTRAPS, len(du)))
    tar_boot = dk[dk_samples].mean(axis=1)
    far_boot = du[du_samples].mean(axis=1)
    return {
        "delta_tar_pp": float(dk.mean() * 100),
        "delta_far_pp": float(du.mean() * 100),
        "delta_tar_ci95_pp": [float(x * 100) for x in np.quantile(tar_boot, [0.025, 0.975])],
        "delta_far_ci95_pp": [float(x * 100) for x in np.quantile(far_boot, [0.025, 0.975])],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan, data_counts = build_plan()
    (OUT / "plan.json").write_text(json.dumps({
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_counts": data_counts,
        "items": plan,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    results = {
        "status": "running", "seed": SEED, "bootstrap": BOOTSTRAPS,
        "protocol": {
            "prereg": ["docs/02_软件与算法/prereg_far_exploration_20261218.md",
                       "docs/02_软件与算法/prereg_far_exploration_aligned_20261218.md"],
            "variant": "v1_yunet_align",
            "data": data_counts, "models": {k: str(v.relative_to(ROOT)) for k, v in MODELS.items()},
            "candidate_order": ["B0", "B1", "B1b", "B2", "B3"],
        },
        "models": {},
    }
    for model in MODELS:
        detector = FaceDetector()
        embeddings = embed_plan(plan, model, detector)
        gals = galleries(plan, embeddings)
        single = build_single_rows(plan, embeddings, gals)
        pair_mean = build_pair_rows(plan, embeddings, gals, single, "mean")
        pair_unanimous = build_pair_rows(plan, embeddings, gals, single, "unanimous")
        write_csv(OUT / f"per_query_{model}_single.csv", single)
        write_csv(OUT / f"per_pair_{model}_mean.csv", pair_mean)
        write_csv(OUT / f"per_pair_{model}_unanimous.csv", pair_unanimous)
        rules = []
        for rule_id, name, rows, alpha in (
            ("B0", "单帧单阈值基线", single, 0.05),
            ("B1", "严格单阈值", single, 0.01),
            ("B1b", "更严格单阈值", single, 0.005),
            ("B2", "两帧平均融合", pair_mean, 0.01),
            ("B3", "两帧一致确认", pair_unanimous, 0.01),
        ):
            tau = choose_tau(rows, alpha)
            stats = summarize(rows, tau, include_calibration=True)
            rules.append({
                "id": rule_id, "name": name, "alpha": alpha, "tau": tau,
                "unit": "single_frame" if rows is single else "two_query_pair",
                "calibration": stats["calibration"], "test": stats["test"],
                "promising": bool(stats["test"]["far"] <= 0.01 and stats["test"]["tar"] >= 0.95),
            })
        baseline = next(rule for rule in rules if rule["id"] == "B0")
        base_rows, base_tau = single, baseline["tau"]
        for rule in rules:
            if rule["id"] == "B0":
                continue
            candidate_rows = (single if rule["unit"] == "single_frame" else
                              pair_mean if rule["id"] == "B2" else pair_unanimous)
            rule["delta_vs_B0"] = bootstrap_deltas(base_rows, base_tau, candidate_rows, rule["tau"])
            rule["promising"] = bool(rule["promising"] and rule["test"]["far"] < baseline["test"]["far"])
        results["models"][model] = {
            "single_frame_top1": {
                "test_correct": baseline["test"]["closed_set_top1_correct"],
                "test_n": baseline["test"]["known_n"],
                "test_top1": baseline["test"]["closed_set_top1"],
                "test_top1_wilson95": baseline["test"]["closed_set_top1_wilson95"],
            },
            "rules": rules,
        }
        print(model, "done", flush=True)
    results["status"] = "completed"
    results["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
