"""Plot the preregistered expanded LFW evaluation (Fig. 4)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "outputs" / "expanded_lfw"
DATA = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
ROWS = list(csv.DictReader((OUT / "item_scores.csv").open(encoding="utf-8")))
COLORS = {"baseline": "#64748B", "raif1": "#D97706", "raif2": "#0F766E", "always_fused": "#6366F1"}
NAMES = {"baseline": "单阈值基线", "raif1": "RAIF-1", "raif2": "RAIF-2", "always_fused": "两帧总融合"}
MARKERS = {"baseline": "o", "raif1": "s", "raif2": "*", "always_fused": "D"}


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei"],
        "font.size": 10.5, "axes.labelsize": 10.8, "xtick.labelsize": 9.6, "ytick.labelsize": 10,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.8,
        "axes.titlecolor": "#0F172A", "text.color": "#0F172A",
    })


def plane(ax, section, title, xlim, ylim, offsets, note):
    methods = list(section["methods"])
    for method in methods:
        m = section["methods"][method]
        x, y = m["far"]["mean"] * 100, m["tar"]["mean"] * 100
        ex = [x - m["far"]["ci95"][0] * 100, m["far"]["ci95"][1] * 100 - x]
        ey = [y - m["tar"]["ci95"][0] * 100, m["tar"]["ci95"][1] * 100 - y]
        color = COLORS[method]
        ax.errorbar(x, y, xerr=[[ex[0]], [ex[1]]], yerr=[[ey[0]], [ey[1]]], fmt="none",
                    ecolor=color, elinewidth=1.35, capsize=3, alpha=0.55, zorder=2)
        size = 195 if method == "raif2" else 88
        ax.scatter(x, y, s=size, marker=MARKERS[method], color=color, edgecolor="white",
                   linewidth=0.9, zorder=3)
        dx, dy, ha = offsets[method]
        ax.annotate(f"{NAMES[method]}\n{y:.2f}% / {x:.2f}%", xy=(x, y), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=9.0, color=color,
                    fontweight="bold" if method == "raif2" else "normal",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.75, alpha=0.75) if abs(dx) + abs(dy) > 28 else None)
    ax.axvline(5.0, color="#94A3B8", lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.text(5.05, ylim[0] + 0.03 * (ylim[1] - ylim[0]), "校准目标 α=5%", color="#64748B", fontsize=8.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("未知身份误接受率 FAR（%，越左越安全）")
    ax.set_ylabel("已知身份正确接受率 TAR（%，越上越高）")
    ax.grid(True, color="#E2E8F0", lw=0.6, zorder=-2)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=13)


def main() -> None:
    style()
    fig = plt.figure(figsize=(13.8, 9.25), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.885, bottom=0.085, wspace=0.255, hspace=0.39)
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[0, 1])
    cx = fig.add_subplot(gs[1, 0])
    dx = fig.add_subplot(gs[1, 1])
    fig.suptitle("LFW 扩大复核：更多身份与重复校准没有把弱效应变成稳健支配", x=0.07, ha="left",
                 y=0.968, fontsize=15.3, fontweight="bold", color="#0F172A")
    fig.text(0.07, 0.932, "点旁数值为 TAR / FAR · 身份级均值 · 误差线为身份簇 bootstrap 95% CI · 主操作点 α = 0.05",
             ha="left", fontsize=9.3, color="#64748B")
    core = DATA["core_610"]["0.05"]
    expanded = DATA["expanded_1680"]["0.05"]
    plane(ax, core, "(a) 核心 610 人：5 折 × 20 次重复",
          (-0.25, 5.85), (96.95, 100.25),
          {"baseline": (15, -11, "left"), "raif1": (16, -34, "left"),
           "raif2": (-25, 12, "right"), "always_fused": (18, 8, "left")},
          "点旁数值：TAR / FAR\n同一组人物做重复校准，不是新样本")
    plane(bx, expanded, "(b) 扩大 1,680 人：一次性单帧开放集",
          (2.05, 6.05), (91.75, 96.15),
          {"baseline": (-12, 18, "right"), "raif1": (18, -19, "left")},
          "同一次留出预测上的描述性比较\n两组点几乎重合，未出现支配性提升")

    # (c) Descriptive threshold sweep on the fixed 1680 one-shot queries; never used to select gates.
    rows = [r for r in ROWS if r["protocol"] == "expanded_1680"]
    s = np.array([float(r["score_top1"]) for r in rows])
    known = np.array([int(r["known"]) == 1 for r in rows])
    correct = np.array([int(r["top1_correct"]) == 1 for r in rows])
    coverage, risk = [], []
    for tau in np.round(np.arange(0.25, 0.6001, 0.005), 3):
        accepted = s >= tau
        kc = int((accepted & known & correct).sum())
        kw = int((accepted & known & ~correct).sum())
        ua = int((accepted & ~known).sum())
        total = kc + kw + ua
        coverage.append(total / len(rows) * 100)
        risk.append((kw + ua) / total * 100 if total else 0.0)
    cx.plot(coverage, risk, color="#475569", lw=2.1, zorder=1, label="单阈值基线：扫描不同 τ")
    cx.fill_between(coverage, 0, risk, color="#94A3B8", alpha=0.10, zorder=0)
    for method, label in (("baseline", "基线 · 交叉校准均值"), ("raif1", "RAIF-1 · 交叉校准均值")):
        m = expanded["methods"][method]
        px, py = m["coverage"]["mean"] * 100, (1 - m["precision"]["mean"]) * 100
        if method == "baseline":
            cx.scatter(px, py, s=185, marker="o", facecolors="none", edgecolors=COLORS[method],
                       linewidths=1.7, zorder=4, label=label)
        else:
            cx.scatter(px, py, s=72, marker="s", color=COLORS[method], edgecolor="white",
                       linewidth=0.8, zorder=5, label=label)
    cx.annotate("α=0.05 操作点：\n基线 ○ 与 RAIF-1 ■\n几乎重合", xy=(49.56, 4.84), xytext=(32.0, 11.5),
                fontsize=8.7, color="#334155", arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    cx.set_xlim(30, 67)
    cx.set_ylim(0, 26)
    cx.set_xlabel("覆盖率（%，接受的身份比例）")
    cx.set_ylabel("选择性风险（%，越低越好）")
    cx.grid(True, color="#E2E8F0", lw=0.6, zorder=-2)
    cx.set_axisbelow(True)
    cx.set_title("(c) 阈值扫描：加间隔门后的操作点几乎不动", loc="left", fontsize=11.5, fontweight="bold", pad=13)
    cx.legend(loc="upper left", fontsize=8.3, frameon=False, handlelength=1.8, borderaxespad=0.2)

    # (d) Additional single-image unknown probes from the same corpus, shown separately.
    stress = DATA["singleton_stress"]
    groups = [("0.05", "baseline"), ("0.05", "raif1"), ("0.01", "baseline"), ("0.01", "raif1")]
    labels = ["α=.05\n基线", "α=.05\nRAIF-1", "α=.01\n基线", "α=.01\nRAIF-1"]
    xs = np.arange(len(groups))
    for x, (alpha, method) in zip(xs, groups):
        m = stress[alpha]["methods"][method]
        y = m["far"] * 100
        lo, hi = [v * 100 for v in m["far_wilson95"]]
        color = COLORS[method]
        dx.bar(x, y, width=0.56, color=color, alpha=0.86, edgecolor="white", zorder=2)
        dx.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor="#334155", lw=1.3, capsize=3, zorder=3)
        dx.text(x, hi + 0.12, f"{m['accepted']}/{m['n']}\n{y:.2f}%", ha="center", va="bottom",
                fontsize=8.9, color=color)
    dx.axhline(5, color="#64748B", lw=1.0, ls=(0, (4, 3)), zorder=0)
    dx.axhline(1, color="#94A3B8", lw=0.9, ls=(0, (3, 3)), zorder=0)
    dx.text(3.47, 5.06, "目标 5%", ha="right", va="bottom", fontsize=8.2, color="#64748B")
    dx.text(3.47, 1.03, "目标 1%", ha="right", va="bottom", fontsize=8.2, color="#64748B")
    dx.set_xticks(xs, labels)
    dx.set_ylim(0, 6.15)
    dx.set_ylabel("单张未知探针 FAR（%）")
    dx.grid(axis="y", color="#E2E8F0", lw=0.6, zorder=-2)
    dx.set_axisbelow(True)
    dx.set_title("(d) 单张未知压力集：4,069 人，零检测失败", loc="left", fontsize=11.5, fontweight="bold", pad=13)
    dx.text(0.01, 0.965, "压力测试，不参与主假设；误差线为 Wilson 95% CI", transform=dx.transAxes,
            ha="left", va="top", fontsize=8.5, color="#64748B")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"fig4_expanded_lfw.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote fig4_expanded_lfw")


if __name__ == "__main__":
    main()
