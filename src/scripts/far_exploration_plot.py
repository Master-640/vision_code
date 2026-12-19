"""Plot the preregistered AgeDB FAR/TAR exploration from saved CSV/JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "far_exploration_20261218_aligned"
GRID = tuple(round(0.05 + 0.005 * i, 3) for i in range(171))
MARKERS = {"B0": "o", "B1": "s", "B1b": "^", "B2": "D", "B3": "P"}


def read_rows(model: str) -> list[dict]:
    with (OUT / f"per_query_{model}_single.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["score_top1"] = float(row["score_top1"])
        row["top1_correct"] = row["top1_correct"] == "True"
    return rows


def sweep(rows: list[dict]) -> tuple[list[float], list[float]]:
    known = [r for r in rows if r["split"] == "test" and r["role"] == "known"]
    unknown = [r for r in rows if r["split"] == "test" and r["role"] == "unknown"]
    xs, ys = [], []
    for tau in GRID:
        xs.append(100 * sum(r["score_top1"] >= tau for r in unknown) / len(unknown))
        ys.append(100 * sum(r["score_top1"] >= tau and r["top1_correct"] for r in known) / len(known))
    return xs, ys


def main() -> None:
    data = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    for axis, model in zip(axes, ("fp32", "int8")):
        xs, ys = sweep(read_rows(model))
        line, = axis.plot(xs, ys, color="#7a8b99", linewidth=1.8,
                          label="single-frame threshold sweep")
        handles, labels = [line], [line.get_label()]
        for rule in data["models"][model]["rules"]:
            x = 100 * rule["test"]["far"]
            y = 100 * rule["test"]["tar"]
            handle = axis.scatter([x], [y], marker=MARKERS[rule["id"]], s=58, zorder=3,
                                  label=f"{rule['id']}  TAR {y:.1f}% / FAR {x:.2f}%")
            handles.append(handle)
            labels.append(handle.get_label())
        axis.set_title(f"{model.upper()} — AgeDB held-out identities (n=213)")
        axis.set_xlabel("FAR (%) — lower is better")
        axis.grid(alpha=0.25)
        axis.set_xlim(-0.25, 15)
        axis.set_ylim(70, 100)
        axis.legend(handles, labels, loc="lower right", fontsize=8, framealpha=0.95)
    axes[0].set_ylabel("TAR (%) — higher is better")
    fig.suptitle("FAR reduction exploration: single-frame threshold sweep and fixed candidate rules",
                 fontsize=12, y=0.98)
    fig.text(0.5, 0.005,
             "Labels show TAR / FAR. B0/B1/B1b: one-frame query; B2/B3: one two-frame unit per identity. "
             "Thresholds selected on calibration only.",
             ha="center", fontsize=8.4)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "far_exploration_age.png", dpi=240)
    fig.savefig(OUT / "far_exploration_age.pdf")
    print("wrote", OUT / "far_exploration_age.png")


if __name__ == "__main__":
    main()
