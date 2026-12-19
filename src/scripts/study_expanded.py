"""Expanded LFW evaluation for the frozen GlassID reliability layer.

The full protocol, including roles, folds, tie breaking and decision rules, is
frozen in docs/02_软件与算法/prereg_glassid_expanded.md. This script reads the existing LFW
parquet, reuses the earlier core embeddings and extracts only the additional
images needed for the two new protocols and the singleton stress set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "scripts"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402
import study_reliability as old  # noqa: E402

PARQUET = PROJECT_ROOT / "data" / "lfw_full.parquet"
BASE_CACHE = PROJECT_ROOT / "outputs" / "reliability" / "lfw480_embeddings.npz"
OUT = PROJECT_ROOT / "outputs" / "expanded_lfw"
SALT = "GlassID-2026-expanded|"
SEED = 20261217
REPEATS = 20
FOLDS = 5
BOOTSTRAPS = 2000
ALPHAS = (0.05, 0.01)
TAUS = np.round(np.arange(0.05, 0.9001, 0.005), 3)
GAMMAS = np.round(np.arange(0.0, 0.4001, 0.005), 3)
CORE_METHODS = ("baseline", "raif1", "raif2", "always_fused")
EXPANDED_METHODS = ("baseline", "raif1")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, default=PARQUET)
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def sha256(path: Path) -> str:
    return old.sha256(path)


def assign_roles(names: list[str]) -> dict[str, bool]:
    ordered = sorted(names, key=lambda n: hashlib.sha256((SALT + n).encode("utf-8")).hexdigest())
    if len(ordered) % 2:
        raise ValueError("balanced role assignment requires an even population")
    roles = {n: i % 2 == 0 for i, n in enumerate(ordered)}
    if sum(roles.values()) * 2 != len(roles):
        raise AssertionError("unbalanced role assignment")
    return roles


def make_folds(roles: dict[str, bool], repeat: int, n_folds: int = FOLDS, seed: int = SEED) -> list[list[str]]:
    """Stratified, person-disjoint folds; one RNG stream handles both classes."""
    rng = np.random.default_rng(seed + repeat)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for is_known in (True, False):
        group = np.array(sorted(n for n, flag in roles.items() if flag is is_known), dtype=object)
        group = rng.permutation(group)
        for fold, part in zip(folds, np.array_split(group, n_folds)):
            fold.extend(str(x) for x in part)
    if any(len(f) != len(roles) // n_folds for f in folds):
        raise AssertionError("stratified folds are not balanced")
    flat = [n for f in folds for n in f]
    if len(flat) != len(set(flat)) or set(flat) != set(roles):
        raise AssertionError("folds must be disjoint and cover the population")
    return [sorted(f) for f in folds]


def select_gate(score: np.ndarray, margin: np.ndarray, known: np.ndarray, correct: np.ndarray,
                alpha: float, *, margin_gate: bool) -> dict:
    """Select one gate on calibration rows only (see prereg for tie order)."""
    gamma_grid = GAMMAS if margin_gate else np.array([0.0])
    known_correct = known & correct
    unknown = ~known
    n_unknown = int(unknown.sum())
    max_false = int(np.floor(alpha * n_unknown + 1e-12))
    best_key = None
    best = None
    for tau in TAUS:
        selected = score >= tau
        kc_m = np.sort(margin[known_correct & selected])
        un_m = np.sort(margin[unknown & selected])
        kc_count = len(kc_m) - np.searchsorted(kc_m, gamma_grid, side="left")
        un_count = len(un_m) - np.searchsorted(un_m, gamma_grid, side="left")
        for j, gamma in enumerate(gamma_grid):
            if un_count[j] > max_false:
                continue
            key = (int(kc_count[j]), -int(un_count[j]), float(tau), float(gamma))
            if best_key is None or key > best_key:
                best_key = key
                best = {"tau": float(tau), "gamma": float(gamma),
                        "known_correct_accept": int(kc_count[j]),
                        "unknown_accept": int(un_count[j])}
    if best is None:
        raise RuntimeError("empty gate grid")
    best.update({"alpha": float(alpha), "known_n": int(known.sum()), "unknown_n": n_unknown,
                 "calibration_far": best["unknown_accept"] / n_unknown,
                 "margin_gate": bool(margin_gate)})
    return best


def build_inventory(parquet: Path) -> tuple[list[str], dict[str, list[str]], dict[str, bytes]]:
    table = pq.read_table(parquet)
    filenames = table.column("filename").to_pylist()
    image_rows = dict(zip(filenames, [row["bytes"] for row in table.column("image").to_pylist()]))
    files: dict[str, list[str]] = defaultdict(list)
    for fname in sorted(filenames):
        files[fname.rsplit("_", 1)[0]].append(fname)
    return filenames, files, image_rows


def needed_images(files: dict[str, list[str]]) -> list[str]:
    needed = set()
    for names in files.values():
        if len(names) >= 4:
            needed.update(names[:4])
        elif len(names) >= 2:
            needed.update(names[:2])
        else:
            needed.update(names)
    return sorted(needed)


def extract_needed(image_rows: dict[str, bytes], needed: list[str], parquet: Path, out_dir: Path
                   ) -> tuple[dict[str, np.ndarray], dict[str, float], set[str], dict]:
    cache = out_dir / "lfw480_embeddings.npz"
    digest = sha256(parquet)
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if (data["requested"].tolist() == needed and str(data["parquet_sha256"].item()) == digest):
            names = data["files"].tolist()
            embeddings = data["embeddings"].astype(np.float32, copy=False)
            scores = data["scores"].astype(float)
            base_overlap = 0
            if BASE_CACHE.exists():
                base_files = np.load(BASE_CACHE, allow_pickle=False)["files"].tolist()
                base_overlap = len(set(base_files) & set(names))
            print("loaded expanded embedding cache", cache, "embedded", len(names), flush=True)
            return (dict(zip(names, embeddings)), dict(zip(names, scores.tolist())),
                    set(data["failed"].tolist()), {"reused_base": base_overlap,
                                                   "new_embedded": len(names) - base_overlap,
                                                   "cache_reloaded": True, "cache": str(cache),
                                                   "requested": len(needed)})

    em: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    failed: set[str] = set()
    reused_base = 0
    if BASE_CACHE.exists():
        base = np.load(BASE_CACHE, allow_pickle=False)
        base_files = base["files"].tolist()
        if set(base_files) <= set(needed):
            for i, name in enumerate(base_files):
                em[name] = base["embeddings"][i].astype(np.float32, copy=False)
                scores[name] = float(base["scores"][i])
            reused_base = len(em)
            print("reusing old core embeddings", reused_base, flush=True)
    missing = [name for name in needed if name not in em]
    detector, embedder = FaceDetector(), FaceEmbedder()
    new_embedded = 0
    t0 = time.perf_counter()
    for i, fname in enumerate(missing, 1):
        try:
            img = cv2.imdecode(np.frombuffer(image_rows[fname], dtype=np.uint8), cv2.IMREAD_COLOR)
            faces = detector.detect(img) if img is not None else []
            if not faces:
                failed.add(fname)
                continue
            face = max(faces, key=lambda x: int(x["bbox"][2]) * int(x["bbox"][3]))
            em[fname] = embedder.embed(align_face(img, face["landmarks"]))
            scores[fname] = float(face["score"])
            new_embedded += 1
        except Exception as exc:  # keep a named failure instead of dropping an image silently
            failed.add(fname)
            print("FAILED", fname, repr(exc), flush=True)
        if i % 250 == 0 or i == len(missing):
            print(f"embedded new {i}/{len(missing)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    success = [name for name in needed if name in em]
    np.savez_compressed(
        cache, requested=np.array(needed, dtype=str), files=np.array(success, dtype=str),
        embeddings=np.stack([em[name] for name in success]).astype(np.float32),
        scores=np.array([scores[name] for name in success], dtype=np.float32),
        failed=np.array(sorted(failed), dtype=str), parquet_sha256=np.array(digest))
    print("wrote embedding cache", cache, "embedded", len(success), "failed", len(failed), flush=True)
    return em, scores, failed, {"reused_base": reused_base, "new_embedded": new_embedded,
                                "cache_reloaded": False, "cache": str(cache),
                                "requested": len(needed),
                                "elapsed_seconds": round(time.perf_counter() - t0, 2)}


def rank_query(gallery: np.ndarray, names: list[str], vector: np.ndarray) -> tuple[str, str, float, float, float]:
    s = gallery @ old.normalize(vector)
    order = np.argsort(s)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    return names[top1], names[top2], float(s[top1]), float(s[top2]), float(s[top1] - s[top2])


def build_core_rows(roles: dict[str, bool], files: dict[str, list[str]], embeddings: dict[str, np.ndarray]
                    ) -> tuple[dict[str, dict], list[str]]:
    protos: dict[str, np.ndarray] = {}
    for name, known in roles.items():
        if known and len(files[name]) >= 4 and all(f in embeddings for f in files[name][:2]):
            protos[name] = old.normalize(np.mean([embeddings[f] for f in files[name][:2]], axis=0))
    gallery_names = sorted(protos)
    gallery = np.stack([protos[n] for n in gallery_names])
    rows, excluded = {}, []
    for name in sorted(roles):
        fs = files[name]
        if roles[name] and name not in protos:
            excluded.append(name)
            continue
        if len(fs) < 4 or any(f not in embeddings for f in fs[2:4]):
            excluded.append(name)
            continue
        e0, e1 = old.normalize(embeddings[fs[2]]), old.normalize(embeddings[fs[3]])
        t1, _, s1, _, m1 = rank_query(gallery, gallery_names, e0)
        tf, _, sf, _, mf = rank_query(gallery, gallery_names, (e0 + e1) / 2)
        rows[name] = {"known": bool(roles[name]), "score": s1, "margin": m1,
                      "correct": bool(roles[name] and t1 == name), "top1": t1,
                      "score_fused": sf, "margin_fused": mf,
                      "correct_fused": bool(roles[name] and tf == name), "fused_top1": tf}
    return rows, excluded


def build_expanded_rows(roles: dict[str, bool], files: dict[str, list[str]], embeddings: dict[str, np.ndarray]
                        ) -> tuple[dict[str, dict], list[str], list[str], np.ndarray]:
    protos: dict[str, np.ndarray] = {}
    for name, known in roles.items():
        if known and len(files[name]) >= 2 and files[name][0] in embeddings:
            protos[name] = old.normalize(embeddings[files[name][0]])
    gallery_names = sorted(protos)
    gallery = np.stack([protos[n] for n in gallery_names])
    rows, excluded = {}, []
    for name in sorted(roles):
        if roles[name] and name not in protos:
            excluded.append(name)
            continue
        fs = files[name]
        if len(fs) < 2 or fs[1] not in embeddings:
            excluded.append(name)
            continue
        t1, _, s1, _, m1 = rank_query(gallery, gallery_names, embeddings[fs[1]])
        rows[name] = {"known": bool(roles[name]), "score": s1, "margin": m1,
                      "correct": bool(roles[name] and t1 == name), "top1": t1}
    return rows, excluded, gallery_names, gallery


def evaluate_core(rows: dict[str, dict], files: dict[str, list[str]], repeats: int, seed: int,
                  alphas: tuple[float, ...]) -> tuple[dict, list[dict]]:
    names = sorted(rows)
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    known = np.array([rows[name]["known"] for name in names])
    s = np.array([rows[name]["score"] for name in names])
    m = np.array([rows[name]["margin"] for name in names])
    correct = np.array([rows[name]["correct"] for name in names])
    sf = np.array([rows[name]["score_fused"] for name in names])
    mf = np.array([rows[name]["margin_fused"] for name in names])
    correct_f = np.array([rows[name]["correct_fused"] for name in names])
    roles = {name: rows[name]["known"] for name in names}
    outcomes = {label: {method: {"accept": np.zeros((repeats, n), dtype=bool),
                                 "correct_accept": np.zeros((repeats, n), dtype=bool),
                                 "wrong_accept": np.zeros((repeats, n), dtype=bool)}
                         for method in CORE_METHODS} for label in (f"{a:.2f}" for a in alphas)}
    thresholds = []
    for r in range(repeats):
        for fi, held in enumerate(make_folds(roles, r, seed=seed)):
            held_idx = np.array([index[name] for name in held], dtype=int)
            train_mask = np.ones(n, dtype=bool)
            train_mask[held_idx] = False
            for alpha in alphas:
                label = f"{alpha:.2f}"
                tb = select_gate(s[train_mask], m[train_mask], known[train_mask], correct[train_mask],
                                 alpha, margin_gate=False)
                tr = select_gate(s[train_mask], m[train_mask], known[train_mask], correct[train_mask],
                                 alpha, margin_gate=True)
                tf = select_gate(sf[train_mask], mf[train_mask], known[train_mask], correct_f[train_mask],
                                 alpha, margin_gate=True)
                thresholds.append({"protocol": "core_610", "repeat": r, "fold": fi, "alpha": alpha,
                                   "baseline": tb, "raif1": tr, "fused": tf})
                accept_base = s[held_idx] >= tb["tau"]
                accept_raif = (s[held_idx] >= tr["tau"]) & (m[held_idx] >= tr["gamma"])
                accept_fused = (sf[held_idx] >= tf["tau"]) & (mf[held_idx] >= tf["gamma"])
                accept_map = {"baseline": accept_base, "raif1": accept_raif,
                              "raif2": accept_raif | accept_fused, "always_fused": accept_fused}
                for method, accept in accept_map.items():
                    if method in ("baseline", "raif1"):
                        right = correct[held_idx]
                    elif method == "raif2":
                        right = np.where(accept_raif, correct[held_idx], correct_f[held_idx])
                    else:
                        right = correct_f[held_idx]
                    dst = outcomes[label][method]
                    dst["accept"][r, held_idx] = accept
                    dst["correct_accept"][r, held_idx] = accept & known[held_idx] & right
                    dst["wrong_accept"][r, held_idx] = accept & known[held_idx] & ~right
        print(f"core_610 repeat {r+1}/{repeats}", flush=True)
    return {"names": names, "known": known, "outcomes": outcomes}, thresholds


def evaluate_expanded(rows: dict[str, dict], repeats: int, seed: int,
                      alphas: tuple[float, ...]) -> tuple[dict, list[dict]]:
    names = sorted(rows)
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    known = np.array([rows[name]["known"] for name in names])
    s = np.array([rows[name]["score"] for name in names])
    m = np.array([rows[name]["margin"] for name in names])
    correct = np.array([rows[name]["correct"] for name in names])
    roles = {name: rows[name]["known"] for name in names}
    outcomes = {label: {method: {"accept": np.zeros((repeats, n), dtype=bool),
                                 "correct_accept": np.zeros((repeats, n), dtype=bool),
                                 "wrong_accept": np.zeros((repeats, n), dtype=bool)}
                         for method in EXPANDED_METHODS} for label in (f"{a:.2f}" for a in alphas)}
    thresholds = []
    for r in range(repeats):
        for fi, held in enumerate(make_folds(roles, r, seed=seed)):
            held_idx = np.array([index[name] for name in held], dtype=int)
            train_mask = np.ones(n, dtype=bool)
            train_mask[held_idx] = False
            for alpha in alphas:
                label = f"{alpha:.2f}"
                tb = select_gate(s[train_mask], m[train_mask], known[train_mask], correct[train_mask],
                                 alpha, margin_gate=False)
                tr = select_gate(s[train_mask], m[train_mask], known[train_mask], correct[train_mask],
                                 alpha, margin_gate=True)
                thresholds.append({"protocol": "expanded_1680", "repeat": r, "fold": fi,
                                   "alpha": alpha, "baseline": tb, "raif1": tr})
                accept_base = s[held_idx] >= tb["tau"]
                accept_raif = (s[held_idx] >= tr["tau"]) & (m[held_idx] >= tr["gamma"])
                for method, accept in (("baseline", accept_base), ("raif1", accept_raif)):
                    dst = outcomes[label][method]
                    dst["accept"][r, held_idx] = accept
                    dst["correct_accept"][r, held_idx] = accept & known[held_idx] & correct[held_idx]
                    dst["wrong_accept"][r, held_idx] = accept & known[held_idx] & ~correct[held_idx]
        print(f"expanded_1680 repeat {r+1}/{repeats}", flush=True)
    return {"names": names, "known": known, "outcomes": outcomes}, thresholds


def describe(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)), "max": float(np.max(values))}


def quantile_ci(values: np.ndarray) -> list[float]:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def bootstrap_precision(kc: np.ndarray, kw: np.ndarray, acc: np.ndarray, known: np.ndarray,
                        idx_k: np.ndarray, idx_u: np.ndarray) -> np.ndarray:
    k = kc[:, known][:, idx_k].sum(axis=2).astype(float)
    w = kw[:, known][:, idx_k].sum(axis=2).astype(float)
    u = acc[:, ~known][:, idx_u].sum(axis=2).astype(float)
    denom = k + w + u
    with np.errstate(invalid="ignore", divide="ignore"):
        pr = np.divide(k, denom, out=np.full_like(k, np.nan), where=denom > 0)
    return np.nanmean(pr, axis=0)


def summarize_outcomes(outcomes: dict, known: np.ndarray, methods: tuple[str, ...], bootstrap: int, seed: int
                       ) -> dict:
    k = int(known.sum())
    u = int((~known).sum())
    rng = np.random.default_rng(seed)
    idx_k = rng.integers(0, k, size=(bootstrap, k))
    idx_u = rng.integers(0, u, size=(bootstrap, u))
    output = {}
    for method in methods:
        acc = outcomes[method]["accept"]
        kc = outcomes[method]["correct_accept"]
        kw = outcomes[method]["wrong_accept"]
        n = k + u
        tar_r = kc[:, known].mean(axis=1)
        far_r = acc[:, ~known].mean(axis=1)
        raw_c = kc[:, known].sum(axis=1).astype(float)
        raw_w = kw[:, known].sum(axis=1).astype(float)
        raw_u = acc[:, ~known].sum(axis=1).astype(float)
        denom = raw_c + raw_w + raw_u
        with np.errstate(invalid="ignore", divide="ignore"):
            pr_r = np.divide(raw_c, denom, out=np.full_like(raw_c, np.nan), where=denom > 0)
        cov_r = ((kc + kw)[:, known].sum(axis=1) + acc[:, ~known].sum(axis=1)) / n
        tar_bs = kc[:, known].mean(axis=0)[idx_k].mean(axis=1)
        far_bs = acc[:, ~known].mean(axis=0)[idx_u].mean(axis=1)
        pr_bs = bootstrap_precision(kc, kw, acc, known, idx_k, idx_u)
        known_acc = (kc + kw)[:, known].mean(axis=0)
        unknown_acc = acc[:, ~known].mean(axis=0)
        cov_bs = (known_acc[idx_k].sum(axis=1) + unknown_acc[idx_u].sum(axis=1)) / n
        entry = {
            "tar": {**describe(tar_r), "ci95": quantile_ci(tar_bs),
                    "count_mean": float(raw_c.mean())},
            "far": {**describe(far_r), "ci95": quantile_ci(far_bs),
                    "count_mean": float(raw_u.mean())},
            "precision": {**describe(pr_r), "ci95": quantile_ci(pr_bs),
                          "count_mean": float(raw_c.mean() / denom.mean()) if denom.mean() else None},
            "coverage": {**describe(cov_r), "ci95": quantile_ci(cov_bs)},
            "abstention": {**describe(1.0 - cov_r), "ci95": [1.0 - quantile_ci(cov_bs)[1],
                                                                 1.0 - quantile_ci(cov_bs)[0]]},
            "known_correct_accept_mean": float(raw_c.mean()),
            "known_wrong_accept_mean": float(raw_w.mean()),
            "unknown_accept_mean": float(raw_u.mean()),
            "wilson95_mean_count_approx": {"tar": old.wilson(float(raw_c.mean()), k),
                                             "far": old.wilson(float(raw_u.mean()), u)},
            "known_n": k, "unknown_n": u,
        }
        output[method] = entry
    if "raif2" in methods and "raif1" in methods:
        gate1 = outcomes["raif1"]["accept"]
        accepted2 = outcomes["raif2"]["accept"]
        second = accepted2 & ~gate1
        output["raif2"]["frame_counts_mean"] = {
            "known_frame1": float(gate1[:, known].sum(axis=1).mean()),
            "known_frame2_only": float(second[:, known].sum(axis=1).mean()),
            "unknown_frame1": float(gate1[:, ~known].sum(axis=1).mean()),
            "unknown_frame2_only": float(second[:, ~known].sum(axis=1).mean()),
            "known_abstain": float((~accepted2[:, known]).sum(axis=1).mean()),
            "unknown_abstain": float((~accepted2[:, ~known]).sum(axis=1).mean()),
        }
    return output


def paired_contrast(a: dict, b: dict, known: np.ndarray, idx_k: np.ndarray, idx_u: np.ndarray) -> dict:
    def one(mask: np.ndarray, field: str, ids: np.ndarray) -> dict:
        ia = a[field][:, mask].mean(axis=0)
        ib = b[field][:, mask].mean(axis=0)
        d = ia - ib
        samples = d[ids].mean(axis=1)
        return {"diff": float(d.mean()), "ci95": quantile_ci(samples)}

    return {"tar": one(known, "correct_accept", idx_k),
            "far": one(~known, "accept", idx_u)}


def judgement(contrast: dict) -> dict:
    tar, far = contrast["tar"], contrast["far"]
    direction = bool(tar["diff"] > 0 and far["diff"] <= 0)
    strong = bool(tar["ci95"][0] > 0 and far["ci95"][1] < 0)
    return {"directional_replication": direction, "interval_supported_dominance": strong,
            "verdict": "interval_supported_dominance" if strong else
                       ("directional_only" if direction else "not_supported")}


def full_summary(pop: dict, methods: tuple[str, ...], bootstrap: int, seed: int, *,
                 contrast_pairs: list[tuple[str, str]], alpha: str) -> dict:
    known = pop["known"]
    out = pop["outcomes"][alpha]
    result = {"methods": summarize_outcomes(out, known, methods, bootstrap, seed)}
    rng = np.random.default_rng(seed)
    k = int(known.sum())
    u = int((~known).sum())
    idx_k = rng.integers(0, k, size=(bootstrap, k))
    idx_u = rng.integers(0, u, size=(bootstrap, u))
    contrasts = {}
    for a, b in contrast_pairs:
        key = f"{a}_vs_{b}"
        contrasts[key] = paired_contrast(out[a], out[b], known, idx_k, idx_u)
    result["contrasts"] = contrasts
    result["judgements"] = {}
    for key in contrasts:
        if key in ("raif1_vs_baseline", "raif2_vs_baseline"):
            result["judgements"][key] = judgement(contrasts[key])
    result["calibration_targets"] = {
        m: {"far_mean": result["methods"][m]["far"]["mean"],
            "point_at_or_below_alpha": bool(result["methods"][m]["far"]["mean"] <= float(alpha)),
            "ci_lower_above_alpha": bool(result["methods"][m]["far"]["ci95"][0] > float(alpha))}
        for m in methods}
    return result


def subset_pop(pop: dict, names: list[str]) -> dict:
    keep = [i for i, name in enumerate(pop["names"]) if name in set(names)]
    return {"names": [pop["names"][i] for i in keep], "known": pop["known"][keep],
            "outcomes": {label: {m: {key: arr[:, keep] for key, arr in fields.items()}
                                 for m, fields in methods.items()}
                         for label, methods in pop["outcomes"].items()}}


def flatten_outcomes(pop: dict, protocol: str, alpha: str, method: str) -> list[dict]:
    rows = []
    fields = pop["outcomes"][alpha][method]
    for r in range(fields["accept"].shape[0]):
        for i, name in enumerate(pop["names"]):
            rows.append({"protocol": protocol, "alpha": alpha, "repeat": r, "identity": name,
                         "known": int(pop["known"][i]), "method": method,
                         "accepted": int(fields["accept"][r, i]),
                         "correct_accept": int(fields["correct_accept"][r, i]),
                         "wrong_accept": int(fields["wrong_accept"][r, i])})
    return rows


def write_per_identity(path: Path, populations: list[tuple[str, dict]], alphas: tuple[float, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = None
        for protocol, pop in populations:
            for alpha in alphas:
                label = f"{alpha:.2f}"
                for method in pop["outcomes"][label]:
                    rows = flatten_outcomes(pop, protocol, label, method)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)


def singleton_stress(singleton_names: list[str], files: dict[str, list[str]],
                     embeddings: dict[str, np.ndarray], gallery_names: list[str], gallery: np.ndarray,
                     multi_rows: dict[str, dict], alphas: tuple[float, ...]) -> tuple[dict, list[dict]]:
    names = sorted(multi_rows)
    known = np.array([multi_rows[n]["known"] for n in names])
    correct = np.array([multi_rows[n]["correct"] for n in names])
    score = np.array([multi_rows[n]["score"] for n in names])
    margin = np.array([multi_rows[n]["margin"] for n in names])
    scored = {}
    for name in singleton_names:
        source = files[name][0]
        if source in embeddings:
            top1, _, s1, _, m1 = rank_query(gallery, gallery_names, embeddings[source])
            scored[name] = {"top1": top1, "score": s1, "margin": m1}
        else:
            scored[name] = None
    result, csv_rows = {}, []
    for alpha in alphas:
        label = f"{alpha:.2f}"
        tb = select_gate(score, margin, known, correct, alpha, margin_gate=False)
        tr = select_gate(score, margin, known, correct, alpha, margin_gate=True)
        entry = {"alpha": alpha, "thresholds": {"baseline": tb, "raif1": tr}, "methods": {}}
        for method, gate in (("baseline", tb), ("raif1", tr)):
            accepted = 0
            for name in singleton_names:
                item = scored[name]
                if item is not None and item["score"] >= gate["tau"] and (
                        method == "baseline" or item["margin"] >= gate["gamma"]):
                    accepted += 1
            entry["methods"][method] = {"accepted": accepted, "n": len(singleton_names),
                                        "far": accepted / len(singleton_names),
                                        "far_wilson95": old.wilson(accepted, len(singleton_names)),
                                        "multi_image_calibration_far": gate["calibration_far"]}
        result[label] = entry
    tb, tr = result[f"{alphas[0]:.2f}"]["thresholds"]["baseline"], result[f"{alphas[0]:.2f}"]["thresholds"]["raif1"]
    for name in singleton_names:
        item = scored[name]
        row = {"identity": name, "source": files[name][0], "detected": int(item is not None),
               "score_top1": "", "margin": "", "top1": "",
               "accepted_baseline": 0, "accepted_raif1": 0}
        if item is not None:
            row.update({"score_top1": f"{item['score']:.6f}", "margin": f"{item['margin']:.6f}",
                        "top1": item["top1"],
                        "accepted_baseline": int(item["score"] >= tb["tau"]),
                        "accepted_raif1": int(item["score"] >= tr["tau"] and item["margin"] >= tr["gamma"])})
        csv_rows.append(row)
    return result, csv_rows


def auroc_summary(rows: dict[str, dict]) -> dict:
    names = sorted(rows)
    score = np.array([rows[n]["score"] for n in names])
    margin = np.array([rows[n]["margin"] for n in names])
    positive = np.array([rows[n]["known"] and rows[n]["correct"] for n in names])
    return {"positive": int(positive.sum()), "negative": int((~positive).sum()),
            "s1": old.auroc(score, positive), "s1_plus_margin": old.auroc(score + margin, positive)}


def write_item_scores(path: Path, core_rows: dict[str, dict], expanded_rows: dict[str, dict]) -> None:
    fields = ["protocol", "identity", "known", "score_top1", "margin", "top1_correct",
              "score_fused", "margin_fused", "fused_correct"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for protocol, rows in (("core_610", core_rows), ("expanded_1680", expanded_rows)):
            for name in sorted(rows):
                r = rows[name]
                writer.writerow({"protocol": protocol, "identity": name, "known": int(r["known"]),
                                 "score_top1": f"{r['score']:.8f}", "margin": f"{r['margin']:.8f}",
                                 "top1_correct": int(r["correct"]),
                                 "score_fused": f"{r.get('score_fused', float('nan')):.8f}" if "score_fused" in r else "",
                                 "margin_fused": f"{r.get('margin_fused', float('nan')):.8f}" if "margin_fused" in r else "",
                                 "fused_correct": int(r["correct_fused"]) if "correct_fused" in r else ""})


def main() -> None:
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("reading", args.parquet, flush=True)
    filenames, files, image_rows = build_inventory(args.parquet)
    cats = {name: len(fs) for name, fs in files.items()}
    print("rows", len(filenames), "identities", len(cats), flush=True)
    if len(filenames) != 13233 or len(cats) != 5749:
        raise AssertionError("unexpected LFW inventory")
    core_names = [n for n, c in cats.items() if c >= 4]
    expanded_names = [n for n, c in cats.items() if c >= 2]
    singleton_names = [n for n, c in cats.items() if c == 1]
    assert (len(core_names), len(expanded_names), len(singleton_names)) == (610, 1680, 4069)
    core_roles, expanded_roles = assign_roles(core_names), assign_roles(expanded_names)
    assert sum(core_roles.values()) == 305 and sum(expanded_roles.values()) == 840
    needed = needed_images(files)
    print("needed embedding images", len(needed), flush=True)
    em, det_scores, failed, embed_info = extract_needed(image_rows, needed, args.parquet, out)
    assert not failed, f"detection/extraction failures need reporting before primary analysis: {sorted(failed)[:10]}"
    assert len(embed_info["cache"]) and len(em) == len(needed)

    core_rows, core_excluded = build_core_rows(core_roles, files, em)
    expanded_rows, expanded_excluded, gallery_names, gallery = build_expanded_rows(expanded_roles, files, em)
    assert not core_excluded and not expanded_excluded
    assert len(core_rows) == 610 and len(expanded_rows) == 1680 and len(gallery_names) == 840
    print("core rows", len(core_rows), "expanded rows", len(expanded_rows),
          "gallery", len(gallery_names), flush=True)

    core_pop, core_thresholds = evaluate_core(core_rows, files, args.repeats, args.seed, ALPHAS)
    expanded_pop, expanded_thresholds = evaluate_expanded(expanded_rows, args.repeats, args.seed, ALPHAS)
    print("summarizing", flush=True)

    results = {
        "protocol": {"frozen_at": "2026-12-17 Asia/Shanghai", "prereg": "docs/02_软件与算法/prereg_glassid_expanded.md",
                     "script": "src/scripts/study_expanded.py", "salt": SALT, "seed": args.seed,
                     "repeats": args.repeats, "folds": FOLDS, "bootstrap": args.bootstrap,
                     "alpha_primary": 0.05, "alphas": list(ALPHAS),
                     "parquet_sha256": sha256(args.parquet), "parquet_rows": len(filenames),
                     "parquet_identities": len(cats), "embedding": {**embed_info,
                         "embedded": len(em), "failed": sorted(failed), "unique_scores": len(det_scores)},
                     "populations": {"core_610": {"n": len(core_names), "known": sum(core_roles.values()),
                                                   "unknown": len(core_names) - sum(core_roles.values())},
                                      "expanded_1680": {"n": len(expanded_names), "known": sum(expanded_roles.values()),
                                                        "unknown": len(expanded_names) - sum(expanded_roles.values()),
                                                        "fresh_2_to_3": sum(cats[n] in (2, 3) for n in expanded_names)},
                                      "singletons": {"n": len(singleton_names)}},
                     "core_gallery_n": 305, "expanded_gallery_n": len(gallery_names)},
        "core_610": {}, "expanded_1680": {}, "singleton_stress": {},
    }
    for alpha in ALPHAS:
        label = f"{alpha:.2f}"
        results["core_610"][label] = full_summary(
            core_pop, CORE_METHODS, args.bootstrap, args.seed,
            contrast_pairs=[("raif1", "baseline"), ("raif2", "baseline"),
                            ("always_fused", "baseline"), ("raif2", "always_fused")], alpha=label)
        results["expanded_1680"][label] = full_summary(
            expanded_pop, EXPANDED_METHODS, args.bootstrap, args.seed,
            contrast_pairs=[("raif1", "baseline")], alpha=label)
        fresh_names = [n for n in expanded_names if cats[n] in (2, 3)]
        fresh = subset_pop(expanded_pop, fresh_names)
        results["expanded_1680"][label]["fresh_2_to_3_subgroup"] = {
            "n": len(fresh_names), "known": int(fresh["known"].sum()),
            "unknown": int((~fresh["known"]).sum()),
            "methods": summarize_outcomes(fresh["outcomes"][label], fresh["known"], EXPANDED_METHODS,
                                          args.bootstrap, args.seed),
        }
    results["expanded_1680"]["auroc"] = auroc_summary(expanded_rows)
    stress_raw, stress_csv = singleton_stress(singleton_names, files, em, gallery_names, gallery,
                                               expanded_rows, ALPHAS)
    results["singleton_stress"] = stress_raw
    results["thresholds"] = {"core_610": core_thresholds, "expanded_1680": expanded_thresholds}

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "singletons.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stress_csv[0]))
        writer.writeheader()
        writer.writerows(stress_csv)
    write_per_identity(out / "per_identity.csv", [("core_610", core_pop), ("expanded_1680", expanded_pop)], ALPHAS)
    write_item_scores(out / "item_scores.csv", core_rows, expanded_rows)
    # Concise completion record for background monitoring.
    summary = {"elapsed_seconds": round(time.time() - started, 2),
               "embedding": {**embed_info, "embedded": len(em)}, "repeats": args.repeats,
               "bootstrap": args.bootstrap,
               "core_610_alpha_0.05": results["core_610"]["0.05"],
               "expanded_1680_alpha_0.05": results["expanded_1680"]["0.05"],
               "singleton_stress_alpha_0.05": results["singleton_stress"]["0.05"]}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "DONE.json").write_text(json.dumps({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "elapsed_seconds": round(time.time() - started, 2)},
                                              ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "in", round(time.time() - started, 2), "seconds", flush=True)
    print(json.dumps({a: {m: results["core_610"][a]["methods"][m]["tar"]["mean"] for m in CORE_METHODS}
                      for a in results["core_610"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
