"""Independent consistency audit of the saved pruning-result artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from face_demo.model_pruning import prune_embedding_head, prunable_weight_names  # noqa: E402
import pruning_eval as pe  # noqa: E402
import quantization_eval as q  # noqa: E402

OUT = ROOT / "outputs" / "pruning_20261218"
checks = []


def check(name, condition, detail=""):
    checks.append({"name": name, "passed": bool(condition), "detail": str(detail)})
    if not condition:
        print("FAIL", name, detail, flush=True)


def close(a, b, tol=1e-8):
    numeric = (int, float, np.integer, np.floating)
    return isinstance(a, numeric) and isinstance(b, numeric) and abs(float(a) - float(b)) <= tol


def as_json(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def load_query_rows(path):
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["top1_correct"] = row["top1_correct"] == "True"
        for key in ("score_top1", "score_top2", "margin"):
            row[key] = float(row[key])
    return rows


def main():
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    prior = json.loads((q.OUT / "results.json").read_text(encoding="utf-8"))
    with (OUT / "structured_calibration_sweep.csv").open(encoding="utf-8") as handle:
        structured_csv = list(csv.DictReader(handle))
    with (OUT / "unstructured_sweep.csv").open(encoding="utf-8") as handle:
        unstructured_csv = list(csv.DictReader(handle))

    check("prereg hash unchanged", results["prereg"]["sha256"] == q.sha256(pe.PREREG),
          results["prereg"]["sha256"])
    plan, files_by_id, needed, digest = q.prepare_plan(q.PARQUET)
    cal_names = sorted(n for n, p in plan.items() if p["split"] == "calibration")
    test_names = sorted(n for n, p in plan.items() if p["split"] == "test")
    cal_files = sorted(f for n in cal_names for f in files_by_id[n][:4])
    test_files = sorted(f for n in test_names for f in files_by_id[n][:4])
    check("person-disjoint split", not (set(cal_names) & set(test_names)) and len(cal_names) == len(test_names) == 305)
    check("fixed split counts", len(cal_files) == len(test_files) == 1220 and len(needed) == 2440 and len(set(needed)) == 2440)
    check("parquet digest matches prior protocol", digest == results["protocol"]["parquet_sha256"] == prior["protocol"]["parquet_sha256"])
    fp_map = {name: prior_fp for name, prior_fp in zip(needed, np.load(q.OUT / "embeddings.npz")["fp32"].astype(np.float32))}
    fp32_cal_rows = q.top_rows(fp_map, plan, files_by_id, "calibration")
    fp32_cal_tau = q.choose_tau(fp32_cal_rows)
    fp32_cal_sum = q.summarize(fp32_cal_rows, fp32_cal_tau["tau"])
    fp32_test_rows = q.top_rows(fp_map, plan, files_by_id, "test")
    fp32_test_sum = q.summarize(fp32_test_rows, fp32_cal_tau["tau"])
    check("FP32 calibration reproduces prior results",
          fp32_cal_sum["closed_set_top1_correct"] == prior["metrics"]["fp32"]["calibration"]["closed_set_top1_correct"]
          and close(fp32_cal_sum["tar"], prior["metrics"]["fp32"]["calibration"]["tar"]))
    check("FP32 test reproduces prior results",
          fp32_test_sum["closed_set_top1_correct"] == prior["metrics"]["fp32"]["test"]["closed_set_top1_correct"]
          and close(fp32_test_sum["tar"], prior["metrics"]["fp32"]["test"]["tar"]))

    importance = np.load(OUT / "channel_importance.npz")
    hidden_energy, output_energy = importance["hidden_energy"], importance["output_energy"]
    hidden_order, output_order = importance["hidden_order"], importance["output_order"]
    check("channel energy shapes", hidden_energy.shape == (512,) and output_energy.shape == (64,))
    check("channel energy finite nonnegative", np.isfinite(hidden_energy).all() and np.isfinite(output_energy).all()
          and hidden_energy.min() >= 0 and output_energy.min() >= 0)
    check("hidden ranking is stable descending energy", np.array_equal(hidden_order, np.argsort(-hidden_energy, kind="stable")))
    check("output ranking is stable descending energy", np.array_equal(output_order, np.argsort(-output_energy, kind="stable")))
    check("channel energy used calibration files only",
          importance["calibration_files"].tolist() == cal_files and len(cal_files) == 1220)

    structured = results["structured"]["structured_calibration_sweep"]
    check("all 13 preregistered structured candidates present",
          [(r["hidden_channels"], r["output_channels"]) for r in structured] == pe.STRUCTURED)
    check("structured CSV count", len(structured_csv) == 13)
    source_model = onnx.load(str(q.EMB_MODEL))
    source_bytes = q.EMB_MODEL.stat().st_size
    for row in structured:
        cid = row["candidate_id"]
        path = ROOT / row["model_path"]
        check(f"{cid}: hash and bytes", path.exists() and q.sha256(path) == row["model_sha256"]
              and path.stat().st_size == row["model_size_bytes"])
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        inits = {t.name: t for t in model.graph.initializer}
        shape = lambda name: list(inits[name].dims)
        h, k = row["hidden_channels"], row["output_channels"]
        check(f"{cid}: dependent shapes", shape("659") == [h, 256, 1, 1] and shape("660") == [h]
              and shape("696") == [h, 1, 1] and shape("662") == [k, h, 1, 1]
              and shape("663") == [k] and shape("697") == [k, 1, 1] and shape("fc.weight") == [512, 49 * k])
        check(f"{cid}: parameter count", pe.parameter_count(model) == row["parameter_count"])
        check(f"{cid}: top1 drop arithmetic", close(row["top1_drop_pp"],
              (fp32_cal_sum["closed_set_top1"] - row["closed_set_top1"]) * 100, 1e-6))
        if row["tar_drop_pp"] is None:
            check(f"{cid}: infeasible threshold recorded as missing TAR", row["threshold_tau"] is None
                  and row["tar"] is None and row["calibration_threshold_status"] != "ok")
        else:
            check(f"{cid}: tar drop arithmetic", close(row["tar_drop_pp"],
                  (fp32_cal_sum["tar"] - row["tar"]) * 100, 1e-6))
        gate = (row["tar_drop_pp"] is not None and row["top1_drop_pp"] <= 1.0 + 1e-9
                and row["tar_drop_pp"] <= 1.0 + 1e-9)
        check(f"{cid}: calibration gate", gate == row["calibration_gate_pass"])
        rebuilt, _ = prune_embedding_head(
            source_model, np.sort(hidden_order[:h]), np.sort(output_order[:k]))
        rebuilt_sha = hashlib.sha256(rebuilt.SerializeToString()).hexdigest()
        check(f"{cid}: channel surgery reproduces saved model", rebuilt_sha == row["model_sha256"])
    qualified = [r for r in structured if r["calibration_gate_pass"]]
    expected = min(qualified, key=lambda r: (r["model_size_bytes"], r["candidate_order"])) if qualified else None
    check("selection follows frozen rule", selection["selected"] is None if expected is None
          else selection["selected"]["candidate_id"] == expected["candidate_id"])
    check("qualified list matches rule", selection["qualified_ids"] == [r["candidate_id"] for r in qualified])
    check("selected not None", expected is not None)

    if expected is not None:
        selected = expected
        selected_path = ROOT / selected["model_path"]
        h, k = selected["hidden_channels"], selected["output_channels"]
        keep_h, keep_k = np.sort(hidden_order[:h]), np.sort(output_order[:k])
        rebuilt, _ = prune_embedding_head(source_model, keep_h, keep_k)
        rebuilt_hash = hashlib.sha256(rebuilt.SerializeToString()).hexdigest()
        check("selected model deterministically reproduced from frozen ranking", rebuilt_hash == selected["model_sha256"])
        selected_eval = results["selected_evaluation"]
        cal_rows = load_query_rows(OUT / "per_query_pruned_calibration.csv")
        test_rows = load_query_rows(OUT / "per_query_pruned_test.csv")
        check("per-query CSV split sizes", len(cal_rows) == len(test_rows) == 610)
        check("selected calibration threshold recomputed", close(q.choose_tau(cal_rows)["tau"], selected["threshold_tau"]))
        check("selected calibration metrics recomputed",
              as_json(q.summarize(cal_rows, selected["threshold_tau"])) == selected_eval["calibration"]["summary"])
        check("selected test metrics recomputed",
              as_json(q.summarize(test_rows, selected["threshold_tau"])) == selected_eval["test"])
        check("selected test top1 drop arithmetic", close(selected_eval["test_top1_drop_pp"],
              (fp32_test_sum["closed_set_top1"] - selected_eval["test"]["closed_set_top1"]) * 100, 1e-6))
        check("selected size reduction arithmetic", close(selected["size_reduction_pct_vs_fp32"],
              (1 - selected["model_size_bytes"] / source_bytes) * 100, 1e-6))

        emb = np.load(OUT / "embeddings_selected.npz")
        check("selected embeddings order", emb["files"].tolist() == needed)
        check("selected embeddings shapes", emb["structured_fp32"].shape == (2440, 512) and emb["pruned_int8"].shape == (2440, 512))
        check("FP32 embeddings unchanged", np.array_equal(emb["fp32"], np.load(q.OUT / "embeddings.npz")["fp32"]))
        selected_map = {name: emb["structured_fp32"][i] for i, name in enumerate(needed)}
        emb_cal = q.summarize(q.top_rows(selected_map, plan, files_by_id, "calibration"), selected["threshold_tau"])
        emb_test = q.summarize(q.top_rows(selected_map, plan, files_by_id, "test"), selected["threshold_tau"])
        check("selected metrics recomputed from saved embeddings",
              as_json(emb_cal) == selected_eval["calibration"]["summary"] and as_json(emb_test) == selected_eval["test"])
        cos = np.clip(np.sum(emb["fp32"] * emb["structured_fp32"], axis=1), -1, 1)
        fid = selected_eval["embedding_fidelity_vs_fp32"]
        check("selected fidelity arithmetic", close(cos.mean(), fid["cosine_mean"], 1e-6) and close(cos.min(), fid["cosine_min"], 1e-6))

        pq = results["quantized_pruned"]
        check("pruned INT8 config source hash", pq["config"]["source_sha256"] == selected["model_sha256"])
        int8_path = OUT / pe.PRUNED_INT8
        check("pruned INT8 file hash", int8_path.exists() and q.sha256(int8_path) == pq["config"]["quantized_sha256"]
              and int8_path.stat().st_size == pq["config"]["quantized_size_bytes"])
        int8_cal_rows = load_query_rows(OUT / "per_query_pruned_int8_calibration.csv")
        int8_test_rows = load_query_rows(OUT / "per_query_pruned_int8_test.csv")
        check("pruned INT8 calibration recomputed",
              as_json(q.summarize(int8_cal_rows, pq["calibration"]["threshold_calibrated"]["tau"])) == pq["calibration"]["summary"])
        check("pruned INT8 test recomputed",
              as_json(q.summarize(int8_test_rows, pq["test"]["threshold_tau"])) == pq["test"])
        int8_map = {name: emb["pruned_int8"][i] for i, name in enumerate(needed)}
        check("pruned INT8 test recomputed from saved embeddings",
              as_json(q.summarize(q.top_rows(int8_map, plan, files_by_id, "test"), pq["test"]["threshold_tau"])) == pq["test"])
        check("pruned INT8 fidelity arithmetic", close(float(np.clip(np.sum(emb["structured_fp32"] * emb["pruned_int8"], axis=1), -1, 1).mean()),
              pq["embedding_fidelity_to_pruned_fp32"]["cosine_mean"], 1e-6))

    check("five unstructured sparsities", len(results["unstructured"]) == 5 and len(unstructured_csv) == 5)
    source_names = prunable_weight_names(source_model)
    source_init = {t.name: numpy_helper.to_array(t) for t in source_model.graph.initializer}
    total_weights = sum(source_init[n].size for n in source_names)
    for row in results["unstructured"]:
        path = ROOT / row["model_path"]
        model = onnx.load(str(path))
        inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        zeros = sum(int(np.count_nonzero(inits[n] == 0)) for n in source_names)
        check(f"{row['candidate_id']}: dense model file", path.exists() and q.sha256(path) == row["model_sha256"])
        check(f"{row['candidate_id']}: exact zero count", zeros == row["zero_count"] == round(total_weights * row["requested_sparsity"]))
        check(f"{row['candidate_id']}: zero fraction", close(zeros / total_weights, row["actual_zero_fraction"]))
        check(f"{row['candidate_id']}: dense file size unchanged", row["model_size_bytes"] == source_bytes)
        check(f"{row['candidate_id']}: descriptive top1 counts valid",
              0 <= row["test"]["closed_set_top1_correct"] <= 306 and 0 <= row["calibration"]["summary"]["closed_set_top1_correct"] <= 306)

    latency_path = OUT / "embed_latency_frames.csv"
    with latency_path.open(encoding="utf-8") as handle:
        latency_rows = list(csv.DictReader(handle))
    labels = ["fp32", "structured_fp32", "original_int8", "pruned_int8"]
    check("latency CSV header and rows", len(latency_rows) == 4000
          and set(r["model"] for r in latency_rows) == set(labels))
    for label in labels:
        values = [float(r["latency_ms"]) for r in latency_rows if r["model"] == label]
        stats = q.latency_stats(values)
        recorded = results["efficiency"]["models"][label]
        check(f"{label}: latency n", len(values) == stats["n"] == 1000)
        check(f"{label}: latency mean recomputed", close(stats["mean_ms"], recorded["mean_ms"], 1e-5))
        check(f"{label}: latency quantiles recomputed", close(stats["p50_ms"], recorded["p50_ms"], 1e-5)
              and close(stats["p95_ms"], recorded["p95_ms"], 1e-5))
    decision = results["decision"]
    expected_top1_drop = (fp32_test_sum["closed_set_top1"] - results["selected_evaluation"]["test"]["closed_set_top1"]) * 100
    check("decision top1 drop arithmetic", close(expected_top1_drop, decision["closed_set_top1_drop_pp"], 1e-6))
    check("quality gate matches prereg", decision["quality_gate_drop_le_1pp"] == (expected_top1_drop <= 1.0 + 1e-9))
    means = results["efficiency"]["models"]
    check("size gate arithmetic", decision["size_improved"] == (expected["model_size_bytes"] < source_bytes))
    check("latency gate arithmetic", decision["latency_improved"] == (means["structured_fp32"]["mean_ms"] < means["fp32"]["mean_ms"]))
    check("primary gates combine quality and efficiency",
          decision["passes_primary_gates"] == (decision["quality_gate_drop_le_1pp"] and decision["efficiency_gate_size_or_latency_improved"]))
    check("recommendation follows primary gates", decision["recommend_direct_replacement"] == decision["passes_primary_gates"])

    passed = sum(c["passed"] for c in checks)
    payload = {"all_passed": passed == len(checks), "checks_passed": passed, "checks_total": len(checks),
               "checks": checks}
    (OUT / "audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{passed}/{len(checks)} checks passed", flush=True)
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
