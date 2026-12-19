"""GlassID reliability study on a person-disjoint LFW split.

The protocol and endpoints are frozen in docs/02_软件与算法/prereg_glassid.md. This script
caches embeddings so calibration and plotting do not rerun the backbone.

Usage:
    python src/scripts/study_reliability.py --parquet data/lfw_full.parquet
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from face_demo.aligner import align_face  # noqa: E402
from face_demo.detector import FaceDetector  # noqa: E402
from face_demo.embedder import FaceEmbedder  # noqa: E402

SEED = 20261217
SALT = "GlassID-2026|"
ALPHA = 0.05
MIN_IMAGES = 4
BOOTSTRAPS = 2000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, default=PROJECT_ROOT / "data" / "lfw_full.parquet")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "reliability")
    p.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def identity_key(name: str) -> str:
    return hashlib.sha256((SALT + name).encode("utf-8")).hexdigest()


def decode(d: dict) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(d["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)


def build_plan(cats: dict[str, int]) -> tuple[dict[str, dict], dict]:
    eligible = sorted((name for name, n in cats.items() if n >= MIN_IMAGES), key=identity_key)
    cut = len(eligible) // 2
    plan: dict[str, dict] = {}
    for split, names in (("calibration", eligible[:cut]), ("test", eligible[cut:])):
        for i, name in enumerate(names):
            known = i % 2 == 0
            plan[name] = {"split": split, "known": known, "hash": identity_key(name)}
    return plan, Counter(p["known"] for p in plan.values() if p["split"] == "test")


def extract_observations(image_rows: dict[str, dict], files_by_id: dict[str, list[str]],
                         needed: list[str], out_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, float], list[str]]:
    cache = out_dir / "lfw480_embeddings.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if list(data["files"]) == needed:
            print("loaded embedding cache", cache)
            scores = dict(zip(data["files"].tolist(), data["scores"].tolist()))
            return dict(zip(data["files"].tolist(), data["embeddings"])), scores, data["failed"].tolist()

    det = FaceDetector()
    emb = FaceEmbedder()
    embeddings: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    failed: list[str] = []
    t0 = time.perf_counter()
    for i, fname in enumerate(needed, 1):
        img = cv2.imdecode(np.frombuffer(image_rows[fname]["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        faces = det.detect(img) if img is not None else []
        if not faces:
            failed.append(fname)
            continue
        f = max(faces, key=lambda x: int(x["bbox"][2]) * int(x["bbox"][3]))
        embeddings[fname] = emb.embed(align_face(img, f["landmarks"]))
        scores[fname] = float(f["score"])
        if i % 200 == 0 or i == len(needed):
            print(f"embedded {i}/{len(needed)} elapsed={time.perf_counter()-t0:.1f}s")
    np.savez_compressed(
        cache, files=np.array(list(embeddings)), embeddings=np.stack(list(embeddings.values())),
        scores=np.array([scores[f] for f in embeddings]), failed=np.array(failed, dtype=str))
    return embeddings, scores, failed


def frame_record(plan: dict[str, dict], embeddings: dict[str, np.ndarray], scores: dict[str, float],
                 files: dict[str, list[str]]) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    rows, identities = [], []
    protos: dict[str, np.ndarray] = {}
    for split in ("calibration", "test"):
        known = [n for n in plan if plan[n]["split"] == split and plan[n]["known"]]
        for name in sorted(known):
            refs = [embeddings[f] for f in files[name][:2] if f in embeddings]
            if len(refs) == 2:
                protos[name] = normalize(np.mean(refs, axis=0))
        gallery_names = sorted(protos)
        gallery = np.stack([protos[n] for n in gallery_names])
        for name in sorted(n for n in plan if plan[n]["split"] == split):
            known_row = plan[name]["known"]
            qfiles = files[name][2:4]
            if len(qfiles) != 2 or any(f not in embeddings for f in qfiles):
                continue
            obs = []
            for k, fname in enumerate(qfiles):
                e = normalize(embeddings[fname])
                s = gallery @ e
                order = np.argsort(s)[::-1]
                obs.append({"embedding": e, "top1": gallery_names[order[0]],
                            "score_top1": float(s[order[0]]), "score_top2": float(s[order[1]]),
                            "margin": float(s[order[0]] - s[order[1]]),
                            "correct": bool(known_row and gallery_names[order[0]] == name)})
                rows.append({
                    "split": split, "identity": name, "class": "known" if known_row else "unknown",
                    "frame": k, "source": fname, "detector_score": scores.get(fname, float("nan")),
                    "top1": gallery_names[order[0]], "top1_is_identity": int(known_row and gallery_names[order[0]] == name),
                    "score_top1": f"{s[order[0]]:.6f}", "score_top2": f"{s[order[1]]:.6f}",
                    "margin": f"{s[order[0]] - s[order[1]]:.6f}"})
            fused = normalize(np.mean([o["embedding"] for o in obs], axis=0))
            s = gallery @ fused
            order = np.argsort(s)[::-1]
            identities.append({
                "split": split, "identity": name, "class": "known" if known_row else "unknown",
                "f0_top1": obs[0]["top1"], "f0_score_top1": obs[0]["score_top1"],
                "f0_score_top2": obs[0]["score_top2"], "f0_margin": obs[0]["margin"],
                "f0_correct": obs[0]["correct"],
                "fused_top1": gallery_names[order[0]], "fused_score_top1": float(s[order[0]]),
                "fused_score_top2": float(s[order[1]]), "fused_margin": float(s[order[0]] - s[order[1]]),
                "fused_correct": bool(known_row and gallery_names[order[0]] == name),
            })
    return rows, identities, protos


def choose_gate(df: list[dict], alpha: float, *, feature: str = "f0") -> dict:
    """Choose rounded thresholds on calibration only; maximize accepted known identities."""
    known = [r for r in df if r["class"] == "known"]
    unknown = [r for r in df if r["class"] == "unknown"]
    s = np.array([r[f"{feature}_score_top1"] for r in df])
    m = np.array([r[f"{feature}_margin"] for r in df])
    is_known = np.array([r["class"] == "known" for r in df])
    correct = np.array([r[f"{feature}_correct"] for r in df])
    is_unknown = ~is_known
    sg = np.round(np.arange(0.05, 0.901, 0.005), 3)
    gg = np.round(np.arange(0.0, 0.401, 0.005), 3)
    best = None
    # Include the single-threshold baseline as gamma=0. Every constraint is on calibration.
    for tau in sg:
        for gamma in gg:
            acc = (s >= tau) & (m >= gamma)
            far = float(acc[is_unknown].mean()) if is_unknown.any() else 0.0
            if far > alpha + 1e-12:
                continue
            tar = int((acc & is_known & correct).sum())
            candidate = (tar, -far, tau, gamma, acc)
            if best is None or (candidate[0], candidate[1], -candidate[2], -candidate[3]) > (
                    best[0], best[1], -best[2], -best[3]):
                best = candidate
    # Baseline: identical grid, margin gate fixed at 0.
    base = None
    for tau in sg:
        acc = (s >= tau) & (m >= 0.0)
        far = float(acc[is_unknown].mean()) if is_unknown.any() else 0.0
        if far > alpha + 1e-12:
            continue
        tar = int((acc & is_known & correct).sum())
        if base is None or (tar, -far, tau) > (base[0], base[1], base[2]):
            base = (tar, -far, tau)
    assert best is not None and base is not None
    return {"alpha": alpha, "tar_count": int(best[0]), "far": -float(best[1]), "tau": float(best[2]),
            "gamma": float(best[3]), "baseline_tar_count": int(base[0]),
            "baseline_far": -float(base[1]), "baseline_tau": float(base[2]),
            "known_n": len(known), "unknown_n": len(unknown)}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * ((ph * (1 - ph) + z * z / (4 * n)) / n) ** 0.5 / den
    return [mid - half, mid + half]


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    sorted_s = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = (i + j + 1) / 2
        i = j
    npos, nneg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def summarize(df: list[dict], cal: dict, alpha_key: str) -> dict:
    c = cal[alpha_key]
    known = [r for r in df if r["class"] == "known"]
    unknown = [r for r in df if r["class"] == "unknown"]
    methods = {}
    base_acc = [(r["f0_score_top1"] >= c["baseline_tau"]) for r in df]
    gate1 = lambda r: (r["f0_score_top1"] >= c["tau"]) and (r["f0_margin"] >= c["gamma"])
    gate2 = lambda r: (r["fused_score_top1"] >= c["tau2"]) and (r["fused_margin"] >= c["gamma2"])
    acc = {
        "single_threshold": base_acc,
        "raif1": [gate1(r) for r in df],
        "raif2": [gate1(r) or gate2(r) for r in df],
        "always_fused_gate": [gate2(r) for r in df],
    }
    known_idx = [i for i, r in enumerate(df) if r["class"] == "known"]
    unk_idx = [i for i, r in enumerate(df) if r["class"] == "unknown"]
    for name, accepted in acc.items():
        def predicted_correct(r):
            if name in ("single_threshold", "raif1"):
                return r["f0_correct"]
            if name == "always_fused_gate" or not gate1(r):
                return r["fused_correct"]
            return r["f0_correct"]
        kc = sum(1 for a, r in zip(accepted, df)
                 if a and r["class"] == "known" and predicted_correct(r))
        kw = sum(1 for a, r in zip(accepted, df)
                 if a and r["class"] == "known" and not predicted_correct(r))
        ua = sum(1 for i in unk_idx if accepted[i])
        nk, nu = len(known), len(unknown)
        methods[name] = {
            "known_n": nk, "unknown_n": nu, "known_correct_accept": kc, "known_wrong_accept": kw,
            "known_abstain": nk - kc - kw, "tar": kc / nk, "tar_wilson95": wilson(kc, nk),
            "unknown_accept": ua, "far": ua / nu, "far_wilson95": wilson(ua, nu),
            "coverage": (kc + kw + ua) / (nk + nu),
            "precision": kc / (kc + kw + ua) if kc + kw + ua else None,
            "abstention": (nk + nu - kc - kw - ua) / (nk + nu),
        }
        if name == "raif2":
            accepted1 = sum(1 for i in known_idx if accepted[i] and gate1(df[i]))
            accepted2 = sum(1 for i in known_idx if accepted[i] and not gate1(df[i]))
            methods[name]["known_accept_frame1"] = accepted1
            methods[name]["known_accept_frame2_only"] = accepted2
            methods[name]["unknown_accept_frame1"] = sum(1 for i in unk_idx if accepted[i] and gate1(df[i]))
            methods[name]["unknown_accept_frame2_only"] = sum(1 for i in unk_idx if accepted[i] and not gate1(df[i]))
    # Paired identity-cluster bootstrap for hypothesis contrasts on the held-out test split.
    def diff_ci(rows, a, b):
        x = np.array([int(a(r)) - int(b(r)) for r in rows], dtype=float)
        return {"diff": float(x.mean()), "ci95": bootstrap_ci(x, BOOTSTRAPS, SEED)}
    krows = [r for r in df if r["class"] == "known"]
    urows = [r for r in df if r["class"] == "unknown"]
    res = {"methods": methods,
           "H1_fused_minus_single_top1": diff_ci(krows, lambda r: r["fused_correct"], lambda r: r["f0_correct"]),
           "H2_raif1_minus_baseline_TAR": diff_ci(krows, gate1, lambda r: r["f0_score_top1"] >= c["baseline_tau"]),
           "H2_raif1_minus_baseline_FAR": diff_ci(urows, gate1, lambda r: r["f0_score_top1"] >= c["baseline_tau"]),
           "H3_raif2_minus_baseline_TAR": diff_ci(krows, lambda r: gate1(r) or gate2(r), lambda r: r["f0_score_top1"] >= c["baseline_tau"]),
           "H3_raif2_minus_baseline_FAR": diff_ci(urows, lambda r: gate1(r) or gate2(r), lambda r: r["f0_score_top1"] >= c["baseline_tau"]),
           "H3_raif2_minus_always_fused_TAR": diff_ci(krows, lambda r: gate1(r) or gate2(r), gate2),
           "H3_raif2_minus_always_fused_FAR": diff_ci(urows, lambda r: gate1(r) or gate2(r), gate2)}
    # Threshold-free descriptive analysis (both query frames pooled).
    fr = frame_rows_for_auc(df)
    s = np.array([r["score_top1"] for r in fr])
    m = np.array([r["margin"] for r in fr])
    pos = np.array([r["identity"] == r["top1"] for r in fr])
    res["auroc_frames"] = {"positive": int(pos.sum()), "negative": int((~pos).sum()),
                           "s1": auroc(s, pos), "s1_plus_margin": auroc(s + m, pos)}
    h1 = res["H1_fused_minus_single_top1"]
    h2 = res["H2_raif1_minus_baseline_TAR"]
    h3 = res["H3_raif2_minus_baseline_TAR"]
    res["hypotheses"] = {
        "H1_supported": bool(h1["diff"] > 0 and h1["ci95"][0] > 0),
        "H2_supported": bool(methods["raif1"]["tar"] > methods["single_threshold"]["tar"] and
                             methods["raif1"]["far"] <= methods["single_threshold"]["far"]),
        "H3_supported": bool(methods["raif2"]["tar"] > methods["single_threshold"]["tar"] and
                             methods["raif2"]["far"] <= methods["single_threshold"]["far"]),
    }
    return res


def frame_rows_for_auc(rows: list[dict]) -> list[dict]:
    """Both query frames; positive means a known identity's top-1 is correct."""
    out = []
    for r in rows:
        out.append({"score_top1": r["f0_score_top1"], "margin": r["f0_margin"],
                    "top1": r["f0_top1"], "identity": r["identity"]})
        out.append({"score_top1": r["f1_score_top1"], "margin": r["f1_margin"],
                    "top1": r["f1_top1"], "identity": r["identity"]})
    return out


def main() -> None:
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    print("reading", args.parquet)
    table = pq.read_table(args.parquet)
    filenames = table.column("filename").to_pylist()
    cats = Counter(f.rsplit("_", 1)[0] for f in filenames)
    plan, balance = build_plan(cats)
    files_by_id = defaultdict(list)
    for fname in sorted(filenames):
        name = fname.rsplit("_", 1)[0]
        if name in plan:
            files_by_id[name].append(fname)
    needed = sorted({f for n in plan for f in files_by_id[n][:4]})
    image_rows = dict(zip(filenames, table.column("image").to_pylist()))
    emb, det_scores, failed = extract_observations(image_rows, files_by_id, needed, out)
    rows, ident, protos = frame_record(plan, emb, det_scores, files_by_id)

    # Add second-frame per-identity fields for threshold-free AUROC only.
    by_key = {(r["split"], r["identity"], r["frame"]): r for r in rows}
    for r in ident:
        f1 = by_key[(r["split"], r["identity"], 1)]
        r.update({"f1_top1": f1["top1"], "f1_score_top1": float(f1["score_top1"]),
                  "f1_margin": float(f1["margin"])})

    cal_rows = [r for r in ident if r["split"] == "calibration"]
    test_rows = [r for r in ident if r["split"] == "test"]
    calibrations = {}
    for alpha in (ALPHA, 0.01):
        key = f"alpha_{alpha:.2f}"
        single = choose_gate(cal_rows, alpha, feature="f0")
        fused = choose_gate(cal_rows, alpha, feature="fused")
        calibrations[key] = {"single": single, "fused": fused}
    # Flatten at runtime; keep separate calibration evidence in JSON.
    runtime = {}
    for alpha in (ALPHA, 0.01):
        k = f"alpha_{alpha:.2f}"
        runtime[k] = {**calibrations[k]["single"], "tau2": calibrations[k]["fused"]["tau"],
                      "gamma2": calibrations[k]["fused"]["gamma"]}
    results = {"protocol": {"seed": SEED, "salt": SALT, "min_images": MIN_IMAGES,
                            "n_identities": len(plan), "split_counts": dict(balance),
                            "calibration_identities": len({r['identity'] for r in cal_rows}),
                            "test_identities": len({r['identity'] for r in test_rows}),
                            "calibration_known": sum(r['class'] == 'known' for r in cal_rows),
                            "calibration_unknown": sum(r['class'] == 'unknown' for r in cal_rows),
                            "test_known": sum(r['class'] == 'known' for r in test_rows),
                            "test_unknown": sum(r['class'] == 'unknown' for r in test_rows),
                            "embedded": len(emb), "failed": failed,
                            "parquet_sha256": sha256(args.parquet)},
               "calibration": calibrations,
               "test": {k: summarize(test_rows, runtime, k) for k in runtime}}
    # Save atomic JSONs and CSV tables.
    for path, obj in ((out / "calibration.json", {"protocol": results["protocol"], "thresholds": runtime,
                                                    "details": calibrations}),
                      (out / "results.json", results), (out / "split.json", plan)):
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, records in (("per_frame.csv", rows), ("per_identity.csv", ident)):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    print(json.dumps({k: v["hypotheses"] for k, v in results["test"].items()}, indent=2))
    for k, v in results["test"].items():
        print(k, json.dumps(v["methods"], ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
