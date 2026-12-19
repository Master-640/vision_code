"""Audit the frozen face–voice multimodal fusion outputs from saved files."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs" / "multimodal_dynamic_fusion_20261218"
PREREG = ROOT / "docs" / "02_软件与算法" / "prereg_multimodal_dynamic_fusion_20261218.md"
from face_demo.multimodal_fusion import roc_auc  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def boolean(value: str) -> bool:
    return value.lower() == "true"


def main() -> None:
    checks: list[dict] = []
    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    frozen = json.loads((OUT / "frozen_parameters.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "split_manifest.json").read_text(encoding="utf-8"))
    summary = results["summary"]
    methods = summary["methods"]
    check("prereg hash matches results", results["prereg_sha256"] == sha(PREREG), results["prereg_sha256"])
    check("prereg hash matches frozen", frozen["prereg_sha256"] == sha(PREREG), frozen["prereg_sha256"])
    check("split hash matches frozen", frozen["split_manifest_sha256"] == sha(OUT / "split_manifest.json"), sha(OUT / "split_manifest.json"))
    check("frozen parameter hash matches results", results["frozen_parameters_sha256"] == sha(OUT / "frozen_parameters.json"), results["frozen_parameters_sha256"])

    role_sets = {name: set(values) for name, values in manifest["roles"].items()}
    union = set().union(*role_sets.values())
    check("role sets are disjoint", sum(len(value) for value in role_sets.values()) == len(union) == 91, str({k: len(v) for k, v in role_sets.items()}))
    expected_roles = {"cal_known": 16, "cal_unknown": 16, "test_known": 30, "test_unknown": 29}
    check("role counts match frozen design", {k: len(v) for k, v in role_sets.items()} == expected_roles, str({k: len(v) for k, v in role_sets.items()}))
    known_role_ids = {str(actor) for actor in role_sets["cal_known"] | role_sets["test_known"]}
    all_manifest_clips = []
    for actor in map(str, sorted(union)):
        enrollment = manifest["enrollments"].get(actor, [])
        probes = manifest["probes"][actor]
        expected_enrollment = 3 if actor in known_role_ids else 0
        check(f"enrollment enumeration {actor}", len(enrollment) == expected_enrollment, str(len(enrollment)))
        check(f"enrollment/probe disjoint {actor}", len(set(enrollment) & set(probes)) == 0, f"{len(enrollment)} vs {len(probes)}")
        all_manifest_clips.extend([x.removesuffix(".flv") for x in enrollment + probes])
    check("all 7442 clips assigned exactly once", len(all_manifest_clips) == len(set(all_manifest_clips)) == 7442, str(len(all_manifest_clips)))

    metadata = results["extraction"]
    observations = rows("observations.csv")
    check("observations rows", len(observations) == 7442 and len({r["clip_id"] for r in observations}) == 7442, str(len(observations)))
    check("extraction and observations agree", metadata["n_face_valid"] == sum(boolean(r["face_valid"]) for r in observations) == int(np.load(OUT / "embeddings.npz", allow_pickle=False)["face_valid"].sum()), str(metadata))
    check("voice extraction counts agree", metadata["n_voice_valid"] == sum(boolean(r["voice_valid"]) for r in observations), str(metadata["n_voice_valid"]))
    check("both extraction counts agree", metadata["n_both_valid"] == sum(boolean(r["face_valid"]) and boolean(r["voice_valid"]) for r in observations), str(metadata["n_both_valid"]))
    check("all methods evaluate the same both-valid test set", len({(m["n_known"], m["n_unknown"]) for m in methods.values()}) == 1, str({m: (d["n_known"], d["n_unknown"]) for m, d in methods.items()}))
    check("test denominators agree with counts", summary["test_counts"]["both_valid_known"] == methods["dynamic"]["n_known"] and summary["test_counts"]["both_valid_unknown"] == methods["dynamic"]["n_unknown"], str(summary["test_counts"]))

    per_query = rows("per_query_test.csv")
    for method, reported in frozen["calibration_metrics"].items():
        bound = frozen["thresholds"][method]["risk_bound"]
        n = reported["n_unknown"]
        expected_bound = n / (n + 1) * reported["far"] + 1 / (n + 1)
        check(f"{method} calibration FAR inside its CRC-bound definition",
              bound is not None and reported["far"] <= bound + 1e-12 and abs(bound - expected_bound) < 1e-12,
              f"far={reported['far']:.6f} bound={bound} expected={expected_bound:.12f}")
    for method, reported in methods.items():
        selected = [r for r in per_query if r["method"] == method]
        known = [r for r in selected if r["role"] == "known"]
        unknown = [r for r in selected if r["role"] == "unknown"]
        top1 = np.mean([r["top1_correct"] == "True" for r in known])
        correct_accept = np.mean([boolean(r["correct_accept"]) for r in known])
        far = np.mean([boolean(r["accepted"]) for r in unknown])
        check(f"{method} summary recomputes", abs(top1 - reported["top1"]) < 1e-12 and abs(correct_accept - reported["tar"]) < 1e-12 and abs(far - reported["far"]) < 1e-12, f"top1={top1:.6f} tar={correct_accept:.6f} far={far:.6f}")
        tau = reported["threshold"]
        expected_threshold = frozen["thresholds"][method]["threshold"]
        check(f"{method} frozen threshold matches", tau == expected_threshold, f"{tau} vs {expected_threshold}")
        if tau is not None:
            check(f"{method} accepts match score >= frozen threshold", all((boolean(r["accepted"]) == (float(r["score"]) >= tau)) for r in selected), f"tau={tau}")
        check(f"{method} correct acceptance equals top1 and accept", all(boolean(r["correct_accept"]) == (r["top1_correct"] == "True" and boolean(r["accepted"])) for r in known), method)
        check(f"{method} test rows count", len(known) == reported["n_known"] and len(unknown) == reported["n_unknown"], str(len(selected)))
    check("dynamic verdict uses frozen C1/C2/C3", summary["verdict"]["C1_top1_guardrail"] == (methods["dynamic"]["top1"] >= max(methods[m]["top1"] for m in methods if m != "dynamic")), str(summary["verdict"]))

    weights = rows("test_quality_weights.csv")
    check("weight rows are all both-valid test queries", len(weights) == methods["dynamic"]["n_known"] + methods["dynamic"]["n_unknown"], str(len(weights)))
    face_weights = np.asarray([float(r["face_weight_top1"]) for r in weights])
    voice_weights = np.asarray([float(r["voice_weight_top1"]) for r in weights])
    check("normalized weights finite and sum to one", bool(np.isfinite(face_weights).all() and np.isfinite(voice_weights).all() and np.allclose(face_weights + voice_weights, 1.0)), f"n={len(weights)}")
    reported_weight = summary["quality_diagnostics"]["dynamic_face_weight"]
    check("weight mean spread reported", abs(float(np.std(face_weights)) - reported_weight["std"]) < 1e-12, str(reported_weight))
    check("verdict C3 agrees with measured weight spread", summary["verdict"]["C3_weights_vary"] == (float(np.std(face_weights)) > 1e-6), str(summary["verdict"]))
    known_weight = [r for r in weights if r["role"] == "known"]
    for modality, method in (("face", "face_only"), ("voice", "voice_only")):
        known_queries = {r["clip_id"]: r for r in per_query if r["method"] == method and r["role"] == "known"}
        q = np.asarray([float(r[f"q_{modality}"]) for r in known_weight])
        y = np.asarray([known_queries[r["clip_id"]]["top1_correct"] == "True" for r in known_weight])
        auc = roc_auc(y, q)
        reported_auc = summary["quality_diagnostics"][f"{modality}_quality_auc"]
        same = (auc is None and reported_auc is None) or (auc is not None and reported_auc is not None and abs(auc - reported_auc) < 1e-12)
        check(f"{modality} quality AUC recomputes", same, f"{auc} vs {reported_auc}")
    det = rows("det_curves.csv")
    for method in methods:
        sequence = [(float(r["far"]), float(r["tar"])) for r in det if r["method"] == method]
        far = np.asarray([p[0] for p in sequence]); tar = np.asarray([p[1] for p in sequence])
        check(f"{method} DET monotone", bool(np.all(np.diff(far) >= -1e-12) and np.all(np.diff(tar) >= -1e-12)), f"n={len(sequence)}")
    check("comparison CIs saved", all("ci95" in value for value in summary["comparisons"].values()), str(list(summary["comparisons"])))
    old = json.loads((OUT / "preexisting_hashes.json").read_text(encoding="utf-8"))
    for entry in old:
        path = ROOT / entry["path"]
        check(f"old result unchanged {entry['path']}", path.exists() and sha(path) == entry["sha256"], entry["sha256"])

    passed = sum(c["passed"] for c in checks)
    report = {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"audit: {passed}/{len(checks)} checks passed", flush=True)
    if not report["all_passed"]:
        for item in checks:
            if not item["passed"]:
                print("FAIL:", item["name"], item["detail"], flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
