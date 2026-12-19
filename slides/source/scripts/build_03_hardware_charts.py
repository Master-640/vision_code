from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\code_in_vscode\vision_code")
OUTDIR = Path(__file__).resolve().parent

ORANGE = "#C95500"
TEAL = "#0B766F"
INK = "#073F43"
BODY = "#26383A"
MUTED = "#667A78"
GRID = "#E6DDD2"
FILL = "#FFF0DA"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def read_c2():
    data = {}
    with (ROOT / "outputs/imaging_p1_c2_20261219/summary.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            data[(row["model"], row["id"])] = row
    counts = {}
    for model in ("fp32", "int8"):
        counts[model] = {
            "locked": int(data[(model, "locked_e04_b08")]["tar_correct_accept"]),
            "B4": int(data[(model, "auto_e04_b08_L004")]["tar_correct_accept"]),
            "B8": int(data[(model, "auto_e04_b08_L008")]["tar_correct_accept"]),
            "B12": int(data[(model, "auto_e04_b08_L012")]["tar_correct_accept"]),
            "B16": int(data[(model, "auto_e04_b08_L016")]["tar_correct_accept"]),
            "inf": int(data[(model, "auto_e04_b08_L128")]["tar_correct_accept"]),
        }
        assert int(data[(model, "locked_e04_b08")]["detected_n"]) == 610
        assert int(data[(model, "auto_e04_b08_L128")]["detected_n"]) == 0
    return counts


def make_imaging_chart():
    c = read_c2()
    print("chart data", c)
    keys = ["locked", "B4", "B8", "B12", "B16", "inf"]
    fp = [c["fp32"][k] for k in keys]
    it = [c["int8"][k] for k in keys]
    assert fp == [291, 300, 294, 254, 204, 0]
    assert it == [252, 293, 283, 226, 162, 0]

    fig, ax = plt.subplots(figsize=(8.10, 2.80), dpi=260)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.205)
    xs = np.arange(6)
    labels = ["锁定\nL=8px", "B=4\nL=4px", "B=8\nL=8px", "B=12\nL=12px", "B=16\nL=16px", "B=∞\nL=128px"]
    ax.set_xlim(-0.45, 5.48)
    ax.set_ylim(0, 342)
    ax.axvspan(0.58, 1.42, color=FILL, zorder=0)
    ax.axhline(306, color="#DDD3C8", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.35, 314, "满量 306", color=MUTED, fontsize=8.0, va="bottom")
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)

    ax.plot(xs, fp, color=ORANGE, lw=2.45, marker="o", ms=7.0, mfc="white", mew=1.8, zorder=4)
    ax.plot(xs, it, color=TEAL, lw=2.45, marker="o", ms=7.0, mfc="white", mew=1.8, zorder=4)
    ax.scatter([xs[0]], [fp[0]], s=66, facecolors="white", edgecolors=ORANGE, linewidths=1.8, zorder=5)
    ax.scatter([xs[0]], [it[0]], s=66, facecolors="white", edgecolors=TEAL, linewidths=1.8, zorder=5)

    # Label only the chosen operating point; the other points are read from the y axis.
    ax.text(1, fp[1] + 16, str(fp[1]), color=ORANGE, fontsize=10.2, ha="center", va="bottom", weight="bold")
    ax.text(1, it[1] - 17, str(it[1]), color=TEAL, fontsize=10.2, ha="center", va="top", weight="bold")
    ax.set_xticks(xs, labels, fontsize=8.5, color=BODY)
    ax.get_xticklabels()[1].set_color("#9A4300")
    ax.get_xticklabels()[1].set_weight("bold")
    ax.get_xticklabels()[5].set_color("#A33D24")
    ax.set_yticks([0, 100, 200, 300])
    ax.tick_params(axis="y", labelsize=8.1, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylabel("TAR · 正确接受数 / 306", fontsize=9.2, color=BODY, labelpad=4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#B8C7C4")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.plot([], [], color=ORANGE, lw=2.3, marker="o", ms=5, label="FP32")
    ax.plot([], [], color=TEAL, lw=2.3, marker="o", ms=5, label="INT8")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9.1, handlelength=1.4,
              columnspacing=1.3, borderpad=0.2, labelcolor=BODY)
    ax.text(-0.025, 1.075, "e=4、b=8：同格锁曝光→只动曝光／增益分配", transform=ax.transAxes,
            fontsize=9.3, color=MUTED, ha="left", va="bottom")
    out = OUTDIR / "03_imaging_policy.png"
    fig.savefig(out, transparent=True, dpi=260)
    plt.close(fig)
    print("WROTE", out, out.stat().st_size)


def make_battery_chart():
    p = ROOT / "outputs/hardware_a2_coin_cell_20261218/direct_600s.csv"
    rec = {}
    with p.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["band"] == "nominal":
                rec[int(float(row["load_mw"]))] = row
    assert abs(float(rec[182]["time_to_stop_s"]) - 175.2) < 1e-6
    loads = [10, 20, 46, 182]
    labels = ["10 mW", "20 mW", "46 mW", "182 mW"]
    times = [float(rec[x]["time_to_stop_s"]) for x in loads]
    assert times[:3] == [600.0, 600.0, 600.0] and abs(times[3] - 175.2) < 1e-6

    fig, ax = plt.subplots(figsize=(5.25, 1.75), dpi=260)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.175, right=0.985, top=0.985, bottom=0.25)
    y = np.arange(len(loads))
    colors = ["#0B766F", "#0B766F", "#0B766F", "#D86500"]
    ax.barh(y, times, height=0.54, color=colors, zorder=3)
    ax.axvline(600, color="#8A9C98", lw=1.0, ls=(0, (3, 3)), zorder=2)
    for yy, t in zip(y, times):
        if t >= 600:
            ax.text(590, yy, "走满 600s", color="white", fontsize=8.2, va="center", ha="right", weight="bold")
        else:
            ax.text(t + 14, yy, "175.2s 触 2.0V", color="#A33D24", fontsize=8.2, va="center", ha="left", weight="bold")
    ax.set_yticks(y, labels, fontsize=8.33, color=BODY)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", labelsize=7.6, colors=MUTED, length=0)
    ax.set_xlim(0, 830)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xticks([0, 200, 400, 600])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#B8C7C4")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.set_xlabel("连续固定负载，到达 2.0V 截止或 600s 边界（秒）", fontsize=8.1, color=MUTED, labelpad=2)
    out = OUTDIR / "03_battery_continuous.png"
    fig.savefig(out, transparent=True, dpi=260)
    plt.close(fig)
    print("WROTE", out, out.stat().st_size)


if __name__ == "__main__":
    make_imaging_chart()
    make_battery_chart()
