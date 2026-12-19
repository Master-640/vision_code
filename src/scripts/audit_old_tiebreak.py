"""Post-run sensitivity audit for the old fixed split's threshold tie rule.

The old preregistration said tied gates choose the stricter (larger) thresholds.
The old implementation maximised -tau/-gamma, i.e. selected the looser boundary.
This reads the already-frozen per-identity table and applies the preregistered
strict tie rule without touching the old run outputs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
import study_expanded as strict  # noqa: E402

ROWS = ROOT / "outputs" / "reliability" / "per_identity.csv"
CALIB = ROOT / "outputs" / "reliability" / "calibration.json"
OUT = ROOT / "outputs" / "expanded_lfw" / "old_tiebreak_sensitivity.json"


def main() -> None:
    rows = list(csv.DictReader(ROWS.open(encoding="utf-8")))
    for row in rows:
        for field in ("f0_score_top1", "f0_margin", "fused_score_top1", "fused_margin"):
            row[field] = float(row[field])
        for field in ("f0_correct", "fused_correct"):
            row[field] = row[field] == "True"
    recorded = json.loads(CALIB.read_text(encoding="utf-8"))
    payload = {"note": "Post-run sensitivity audit; old outputs and old script left unchanged.",
               "old_prereg_tie": "strict (larger tau, then larger gamma)",
               "old_implementation_tie": "looser (smaller tau, then smaller gamma)",
               "actual_run_thresholds": recorded["thresholds"], "strict_tie_sensitivity": {}}
    for alpha in (0.05, 0.01):
        cal = [r for r in rows if r["split"] == "calibration"]
        test = [r for r in rows if r["split"] == "test"]

        def arrays(rs):
            return {
                "known": np.array([r["class"] == "known" for r in rs]),
                "score": np.array([r["f0_score_top1"] for r in rs]),
                "margin": np.array([r["f0_margin"] for r in rs]),
                "correct": np.array([r["f0_correct"] for r in rs]),
                "score_f": np.array([r["fused_score_top1"] for r in rs]),
                "margin_f": np.array([r["fused_margin"] for r in rs]),
                "correct_f": np.array([r["fused_correct"] for r in rs]),
            }

        c, t = arrays(cal), arrays(test)
        tb = strict.select_gate(c["score"], c["margin"], c["known"], c["correct"], alpha, margin_gate=False)
        tr = strict.select_gate(c["score"], c["margin"], c["known"], c["correct"], alpha, margin_gate=True)
        tf = strict.select_gate(c["score_f"], c["margin_f"], c["known"], c["correct_f"], alpha, margin_gate=True)
        methods = {}
        for name in ("baseline", "raif1", "raif2", "always_fused"):
            if name == "baseline":
                accept = t["score"] >= tb["tau"]
                right = t["correct"]
            elif name == "raif1":
                accept = (t["score"] >= tr["tau"]) & (t["margin"] >= tr["gamma"])
                right = t["correct"]
            elif name == "raif2":
                g1 = (t["score"] >= tr["tau"]) & (t["margin"] >= tr["gamma"])
                g2 = (t["score_f"] >= tf["tau"]) & (t["margin_f"] >= tf["gamma"])
                accept = g1 | g2
                right = np.where(g1, t["correct"], t["correct_f"])
            else:
                accept = (t["score_f"] >= tf["tau"]) & (t["margin_f"] >= tf["gamma"])
                right = t["correct_f"]
            kc = int((accept & t["known"] & right).sum())
            kw = int((accept & t["known"] & ~right).sum())
            ua = int((accept & ~t["known"]).sum())
            nk, nu = int(t["known"].sum()), int((~t["known"]).sum())
            methods[name] = {"known_correct_accept": kc, "known_wrong_accept": kw, "unknown_accept": ua,
                             "tar": kc / nk, "far": ua / nu,
                             "precision": kc / (kc + kw + ua) if kc + kw + ua else None}
        payload["strict_tie_sensitivity"][f"alpha_{alpha:.2f}"] = {
            "thresholds": {"baseline": tb, "raif1": tr, "fused": tf}, "test": methods}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
