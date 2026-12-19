"""Independent count/bound audit of the frozen identity-decision extension."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "identity_decision_extension_20261218"
OLD = ROOT / "outputs" / "far_exploration_20261218_aligned"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


checks: dict[str, bool] = {}
details: dict[str, object] = {}


def check(name: str, condition: bool, detail=None) -> None:
    checks[name] = bool(condition)
    if detail is not None:
        details[name] = detail


def split_roles(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return ([r for r in rows if r["role"] == "known"], [r for r in rows if r["role"] == "unknown"])


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    queries = read_csv(OUT / "per_query_protocol_fp32_int8_adaface.csv")
    trajectories = read_csv(OUT / "per_identity_trajectory.csv")
    check("prereg_sha256_matches_run", sha(ROOT / "docs" / "02_软件与算法" / "prereg_identity_decision_extension_20261218.md")
          == results["metadata"]["prereg_sha256"])
    check("normalization_never_changed_top1", all(row["top1_norm_equals_raw"] == "True" for row in queries))

    for model in ("fp32", "int8"):
        rows = [r for r in queries if r["model"] == model]
        check(f"P1_{model}_denominators", len([r for r in rows if r["split"] == "test" and r["role"] == "known"]) == 428
              and len([r for r in rows if r["split"] == "test" and r["role"] == "unknown"]) == 424)
        for key, point in results["protocol_extension_P1"][model]["operating_points"].items():
            method, alpha_text = key.split("@")
            alpha = float(alpha_text)
            score_key = "raw_top1" if method.startswith("raw") else "z_top1"
            tau = point["threshold"]
            for split in ("calibration", "test"):
                part = [r for r in rows if r["split"] == split]
                known, unknown = split_roles(part)
                accepted_k = sum(tau is not None and float(r[score_key]) >= tau - 1e-12 for r in known)
                correct_k = sum(tau is not None and float(r[score_key]) >= tau - 1e-12 and r["top1_correct"] == "True" for r in known)
                accepted_u = sum(tau is not None and float(r[score_key]) >= tau - 1e-12 for r in unknown)
                got = point[split]
                ok = (got["correct_accept"] == correct_k and got["unknown_accept"] == accepted_u
                      and got["known_wrong_accept"] == accepted_k - correct_k)
                check(f"P1_{model}_{key}_{split}_counts", ok)
            if not method.endswith("crc"):
                continue
            grouped: dict[str, list[float]] = defaultdict(list)
            for r in rows:
                if r["split"] == "calibration" and r["role"] == "unknown":
                    grouped[r["identity"]].append(float(r[score_key]))
            identities = sorted(grouped)
            losses = [sum(score >= tau - 1e-12 for score in grouped[name]) / 4 for name in identities]
            n = len(losses)
            bound = n / (n + 1) * (sum(losses) / n) + 1 / (n + 1)
            check(f"P1_{model}_{key}_crc_bound", n == 106 and bound <= alpha + 1e-12
                  and abs(bound - point["calibration_risk_bound"]) < 1e-12, {"bound": bound, "alpha": alpha})
        gate = results["protocol_extension_P1"][model]["gate"]
        p = results["protocol_extension_P1"][model]["operating_points"]
        raw, norm = p["raw_empirical@0.05"]["test"], p["norm_crc@0.05"]["test"]
        check(f"P1_{model}_gate_matches_counts", gate["p1_supported_at_alpha_0.05"]
              == (norm["far"] <= raw["far"] and norm["tar"] >= raw["tar"] and gate["closed_top1_identical_every_query"]))

    old = json.loads((OLD / "results.json").read_text(encoding="utf-8"))
    old_fp32 = next(x for x in old["models"]["fp32"]["rules"] if x["id"] == "B0")
    new_fp32 = results["protocol_extension_P1"]["fp32"]["operating_points"]["raw_empirical@0.05"]
    check("FP32_raw_empirical_reproduces_old_B0", old_fp32["tau"] == new_fp32["threshold"]
          and old_fp32["test"]["tar"] == new_fp32["test"]["tar"]
          and old_fp32["test"]["far"] == new_fp32["test"]["far"],
          {"old_tau": old_fp32["tau"], "new_tau": new_fp32["threshold"]})

    for model in ("fp32", "int8"):
        rows = [r for r in trajectories if r["model"] == model]
        check(f"A1_{model}_has_213_identities_and_valid_evidence", len(rows) == 426
              and all(int(r["valid_count"]) > 0 for r in rows))
        test_rows = [r for r in rows if r["split"] == "test"]
        for key in ("T_B0", "T_B2", "T_B4_equal", "A1_final", "A1_equal_final"):
            attr = {"A1_final": "A1_final_correct", "A1_equal_final": "A1_equal_final_correct"}.get(key, f"{key}_correct")
            count = sum(r[attr] == "True" for r in test_rows if r["role"] == "known")
            closed_key = "A1_weighted_final" if key == "A1_final" else key
            if key == "A1_equal_final":
                closed_key = "A1_equal_final"
            check(f"A1_{model}_closed_{key}", count == results["trajectory_A1"][model]["closed_top1"][closed_key]["correct"])
        for key, point in results["trajectory_A1"][model]["operating_points"].items():
            label, alpha_text = key.split("@")
            alpha = float(alpha_text)
            tau = point["threshold"]
            is_seq = label.startswith("A1")
            for split in ("test", "calibration"):
                part = [r for r in rows if r["split"] == split]
                known, unknown = split_roles(part)
                def outcome(r: dict) -> tuple[bool, bool, int]:
                    if not is_seq:
                        accepted = tau is not None and float(r[f"{label}_z"]) >= tau - 1e-12
                        budget = {"T_B0": 1, "T_B2": 2, "T_B4_equal": 4}[label]
                        return accepted, accepted and r[f"{label}_correct"] == "True", budget
                    prefix = "A1_equal" if label == "A1_equal" else "A1"
                    for t in range(1, 5):
                        raw = r[f"{prefix}_t{t}_z"]
                        if raw != "" and tau is not None and float(raw) >= tau - 1e-12:
                            return True, r[f"{prefix}_t{t}_correct"] == "True", t
                    return False, False, 4
                kc = kw = ua = kf = uf = 0
                for r in known:
                    acc, cor, frames = outcome(r)
                    kc += int(acc and cor)
                    kw += int(acc and not cor)
                    kf += frames
                for r in unknown:
                    acc, _, frames = outcome(r)
                    ua += int(acc)
                    uf += frames
                got = point[split]
                ok = (got["correct_accept"] == kc and got["known_wrong_accept"] == kw
                      and got["unknown_accept"] == ua
                      and abs(got["overall_mean_frames"] - (kf + uf) / (len(known) + len(unknown))) < 1e-12)
                check(f"A1_{model}_{key}_{split}_counts_and_frames", ok)
            if point.get("calibration_risk_bound") is not None:
                losses = []
                for r in rows:
                    if r["split"] == "calibration" and r["role"] == "unknown":
                        if not is_seq:
                            losses.append(float(float(r[f"{label}_z"]) >= tau - 1e-12))
                        else:
                            prefix = "A1_equal" if label == "A1_equal" else "A1"
                            values = [float(r[f"{prefix}_t{t}_z"]) for t in range(1, 5) if r[f"{prefix}_t{t}_z"] != ""]
                            losses.append(float(max(values) >= tau - 1e-12))
                n = len(losses)
                bound = n / (n + 1) * (sum(losses) / n) + 1 / (n + 1)
                check(f"A1_{model}_{key}_crc_bound", n == 106 and bound <= alpha + 1e-12
                      and abs(bound - point["calibration_risk_bound"]) < 1e-12)
        gate = results["trajectory_A1"][model]["gate"]
        pts = results["trajectory_A1"][model]["operating_points"]
        close = results["trajectory_A1"][model]["closed_top1"]
        expected = (close["A1_weighted_final"]["rate"] >= close["legacy_single_all_queries"]["rate"]
                    and close["A1_weighted_final"]["rate"] >= close["T_B0"]["rate"]
                    and close["A1_weighted_final"]["rate"] >= close["T_B2"]["rate"]
                    and pts["A1@0.05"]["test"]["tar"] > pts["T_B2@0.05"]["test"]["tar"]
                    and pts["A1@0.05"]["test"]["far"] <= pts["T_B2@0.05"]["test"]["far"])
        check(f"A1_{model}_gate_matches_counts", gate["GO_at_alpha_0.05"] == expected)

    ada = [r for r in queries if r["model"] == "adaface" and r["split"] == "test" and r["role"] == "known"]
    base = [r for r in queries if r["model"] == "fp32" and r["split"] == "test" and r["role"] == "known"]
    ada_b = base_b = disc_a = disc_b = 0
    for a, b in zip(ada, base):
        ac, bc = a["top1_correct"] == "True", b["top1_correct"] == "True"
        ada_b += int(ac); base_b += int(bc)
        disc_a += int(ac and not bc); disc_b += int(bc and not ac)
    n = disc_a + disc_b
    p = sum(math.comb(n, k) for k in range(disc_a, n + 1)) / 2 ** n
    h2a = results["representation_A2"]["H2a"]
    check("A2_H2a_counts_and_mcnemar", (ada_b, base_b, disc_a, disc_b) ==
          (h2a["adaface_correct"], h2a["baseline_correct"], h2a["discordant_adaface_only"], h2a["discordant_baseline_only"])
          and abs(p - h2a["one_sided_exact_mcnemar_p"]) < 1e-15
          and h2a["pass"] == (ada_b > base_b and p < 0.05))
    h2b = results["representation_A2"]["H2b"]
    check("A2_H2b_matches_frozen_gate", h2b["adaface_test"]["tar"] > h2b["baseline_fp32_test"]["tar"]
          and h2b["adaface_test"]["far"] <= h2b["baseline_fp32_test"]["far"] and h2b["pass"])
    for model, item in results["representation_A2"]["latency_and_model_size"].items():
        check(f"latency_{model}_1000", item["n"] == 1000 and item["passes"] == 5
              and item["images_per_pass"] == 200 and item["median_ms"] > 0)
    report = {"checks_total": len(checks), "checks_passed": sum(checks.values()), "all_pass": all(checks.values()),
              "checks": checks, "details": details}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"checks_total": len(checks), "checks_passed": sum(checks.values()), "failed": [k for k, v in checks.items() if not v]},
                     ensure_ascii=False))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
