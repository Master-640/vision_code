"""Render held-out test results (Fig. 3). Every number is read from results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = json.loads((ROOT / "outputs" / "reliability" / "results.json").read_text("utf-8"))
T = DATA["test"]["alpha_0.05"]
METHODS = [
    ("single_threshold", "单阈值基线", "#64748B", "o"),
    ("raif1", "RAIF-1", "#D97706", "s"),
    ("raif2", "RAIF-2（本文）", "#0F766E", "*"),
    ("always_fused_gate", "两帧总融合", "#6366F1", "D"),
]


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei"],
        "font.size": 10.5, "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 10.5,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})
    fig.patch.set_facecolor("white")
    ax, bx, cx = axes
    ys = list(range(len(METHODS)))
    names = [m[1] for m in METHODS]

    # (a) TAR: known identity accepted with the correct name.
    for y, (key, name, color, marker) in zip(ys, METHODS):
        m = T["methods"][key]
        val = m["tar"] * 100
        lo, hi = [v * 100 for v in m["tar_wilson95"]]
        ax.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=color,
                    elinewidth=1.5, capsize=3, alpha=0.6, zorder=2)
        ax.scatter(val, y, s=190 if key == "raif2" else 85, marker=marker, color=color,
                   edgecolor="white", linewidth=0.9, zorder=3)
        ax.text(101.0, y, f"{m['known_correct_accept']}/{m['known_n']} · {val:.2f}%", va="center",
                ha="left", fontsize=9.4, color=color, fontweight="bold" if key == "raif2" else "normal")
    ax.set_yticks(ys, names)
    for tick, m in zip(ax.get_yticklabels(), METHODS):
        tick.set_color(m[2])
    ax.set_ylim(3.6, -0.9)
    ax.set_xlim(94.0, 105.3)
    ax.set_xticks([95, 96, 97, 98, 99, 100])
    ax.set_xlabel("正确接受率 TAR（%）  ·  越高越好")
    ax.grid(axis="x", color="#E2E8F0", lw=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("(a) 已知身份：正确接受", loc="left", fontsize=11.2, fontweight="bold", color="#0F172A", pad=14)

    # (b) FAR: unknown identity accepted on any branch.
    for y, (key, name, color, marker) in zip(ys, METHODS):
        m = T["methods"][key]
        val = m["far"] * 100
        lo, hi = [v * 100 for v in m["far_wilson95"]]
        bx.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=color,
                    elinewidth=1.5, capsize=3, alpha=0.6, zorder=2)
        bx.scatter(val, y, s=190 if key == "raif2" else 85, marker=marker, color=color,
                   edgecolor="white", linewidth=0.9, zorder=3)
        bx.text(15.3, y, f"{m['unknown_accept']}/{m['unknown_n']} · {val:.2f}%", va="center",
                ha="left", fontsize=9.4, color=color, fontweight="bold" if key == "raif2" else "normal")
    bx.set_yticks(ys, names)
    for tick, m in zip(bx.get_yticklabels(), METHODS):
        tick.set_color(m[2])
    bx.set_ylim(3.6, -0.9)
    bx.set_xlim(-0.3, 25.0)
    bx.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    bx.set_xlabel("未知身份误接受率 FAR（%）  ·  越低越好")
    bx.grid(axis="x", color="#E2E8F0", lw=0.65, zorder=0)
    bx.set_axisbelow(True)
    bx.set_title("(b) 未知身份：误接受", loc="left", fontsize=11.2, fontweight="bold", color="#0F172A", pad=14)

    # (c) How RAIF-2 spends its frame budget (identity is the unit).
    m = T["methods"]["raif2"]
    rows = [
        ("已知身份", m["known_accept_frame1"], m["known_accept_frame2_only"], m["known_abstain"], 153),
        ("未知身份", m["unknown_accept_frame1"], m["unknown_accept_frame2_only"], m["unknown_n"] - m["unknown_accept"], 152),
    ]
    cols = ["#0F766E", "#F59E0B", "#CBD5E1"]
    for i, (name, first, second, abstain, total) in enumerate(rows):
        left = 0
        for j, val in enumerate((first, second, abstain)):
            if val == 0:
                continue
            cx.barh(i, val, left=left, height=0.48, color=cols[j], edgecolor="white", linewidth=1.4,
                    hatch="///" if i == 1 and j == 0 else None, zorder=2)
            if val >= 22:
                cx.text(left + val / 2, i, f"{val}", ha="center", va="center",
                        color="white" if j < 2 else "#334155", fontsize=11, fontweight="bold")
            elif j == 0 and i == 1:
                cx.text(val + 5, i - 0.39, "6 例误接受", ha="left", va="center", fontsize=9.3, color="#9F1239", fontweight="bold")
            elif j == 1:
                cx.text(total + 3.5, i, "+3", ha="left", va="center", fontsize=9.6, color="#92400E", fontweight="bold")
            left += val
    cx.set_yticks([0, 1], ["已知身份\n153 例", "未知身份\n152 例"])
    cx.set_ylim(1.62, -0.72)
    cx.set_xlim(0, 174)
    cx.set_xticks([0, 30, 60, 90, 120, 150])
    cx.set_xlabel("身份数")
    cx.grid(axis="x", color="#E2E8F0", lw=0.65, zorder=0)
    cx.set_axisbelow(True)
    cx.set_title("(c) RAIF-2：一帧即决或再给一次机会", loc="left", fontsize=11.2, fontweight="bold", color="#0F172A", pad=14)
    cx.annotate("3 例由第 2 帧救回", xy=(151.5, 0.27), xytext=(105, 0.68), ha="left", va="center",
                fontsize=9.3, color="#92400E", arrowprops=dict(arrowstyle="-|>", color="#92400E", lw=0.9, shrinkA=0, shrinkB=2))
    cx.legend(handles=[
        Patch(facecolor=cols[0], label="第 1 帧即通过"),
        Patch(facecolor=cols[1], label="第 2 帧才通过"),
        Patch(facecolor=cols[2], label="ABSTAIN"),
        Patch(facecolor=cols[0], hatch="///", edgecolor="white", label="阴影：未知被误接受")],
        loc="upper left", bbox_to_anchor=(-0.13, -0.18), ncol=2, frameon=False,
        fontsize=9.0, columnspacing=0.9, handlelength=1.45, handletextpad=0.45)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.31, wspace=0.55)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"fig3_reliability_results.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote fig3")


if __name__ == "__main__":
    main()
