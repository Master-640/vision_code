"""Plot the preregistered prototype-cache measurement from saved JSON/CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "cache_prototype_20261218"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

UNCACHED = "#64748B"
CACHED = "#0F766E"


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    with (OUT / "per_query_medians.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    main_rows = [row for row in rows if row["gallery_n"] == "153"]

    fig, axes = plt.subplots(
        1, 3, figsize=(15.6, 4.8), gridspec_kw={"width_ratios": [1.15, 1.12, 0.8]}
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.18, wspace=0.29)
    fig.text(
        0.055, 0.95,
        "GlassID 原型库内存缓存原型：主工作负载 610/610 判定完全一致",
        fontsize=15, fontweight="bold", ha="left", va="top",
    )
    fig.text(
        0.055, 0.905,
        "给定已有 512 维查询嵌入，只计相似度查找；无缓存基线为每次查询重读全库",
        fontsize=9.5, color="#475569", ha="left", va="top",
    )

    ax = axes[0]
    sizes = [3, 153, 1680, 5749]
    uncached = [results["galleries"][str(n)]["uncached"]["median_of_query_medians_ms"] for n in sizes]
    cached = [results["galleries"][str(n)]["cached"]["median_of_query_medians_ms"] for n in sizes]
    ax.plot(sizes, uncached, "-o", color=UNCACHED, lw=2, ms=5.5, label="不缓存（原路径）")
    ax.plot(sizes, cached, "-o", color=CACHED, lw=2, ms=5.5, label="内存快照缓存")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes, ["3", "153", "1,680", "5,749"])
    ax.set_xlabel("原型库身份数 $N$（对数轴）")
    ax.set_ylabel("解析段时延中位数（ms，对数轴）")
    ax.set_title("A  全量读取开销被内存快照消除", loc="left", fontweight="bold")
    for n, u, c in zip(sizes, uncached, cached):
        ax.annotate(f"×{u / c:.2f}", (n, u), xytext=(0, 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color="#334155")
    ax.grid(True, which="both", alpha=0.15, linewidth=0.6)
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    for method, label, color in [
        ("uncached_median_ms", "不缓存", UNCACHED),
        ("cached_median_ms", "内存快照缓存", CACHED),
    ]:
        values = np.sort(np.asarray([float(row[method]) for row in main_rows]))
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y, color=color, lw=2.1, label=label)
        median = float(np.median(values))
        ax.axvline(median, color=color, lw=1, ls=":")
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("每条查询的 9 轮时延中位数（ms）")
    ax.set_ylabel("经验累计比例")
    ax.set_title("B  G153 主协议：逐查询时延 CDF", loc="left", fontweight="bold")
    ax.set_ylim(0, 1.01)
    ax.grid(True, which="major", alpha=0.2, linewidth=0.6)
    ax.legend(loc="lower right", frameon=False)
    ax.text(
        0.36, 0.18,
        "153 身份 · 610 查询\n中位：0.271 → 0.047 ms\n配对差 0.224 ms [0.223, 0.226]",
        transform=ax.transAxes, fontsize=8.3, color="#334155", va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )

    ax = axes[2]
    ends = results["full_pipeline"]
    methods = ["uncached", "cached"]
    labels = ["不缓存", "内存快照缓存"]
    colors = [UNCACHED, CACHED]
    medians = [ends[m]["median"] for m in methods]
    lows = [ends[m]["median"] - ends[m]["round_median_range_ms"][0] for m in methods]
    highs = [ends[m]["round_median_range_ms"][1] - ends[m]["median"] for m in methods]
    bars = ax.bar([0, 1], medians, color=colors, width=0.56, alpha=0.9)
    ax.errorbar([0, 1], medians, yerr=[lows, highs], fmt="none", ecolor="#1F2937",
                capsize=5, lw=1.3)
    for bar, value, method in zip(bars, medians, methods):
        top = ends[method]["round_median_range_ms"][1]
        ax.text(bar.get_x() + bar.get_width() / 2, top + 0.8, f"{value:.2f} ms",
                ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks([0, 1], labels)
    ax.set_ylim(0, max(56, max(ends[m]["round_median_range_ms"][1] for m in methods) + 15))
    ax.set_ylabel("端到端时延中位数（ms）")
    ax.set_title("C  端到端收益未建立", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.6)
    ax.text(
        0.04, 0.955,
        "3 身份，每版 600 帧\n缓存 35.84 vs 不缓存 34.03 ms\n误差线：轮中位范围",
        transform=ax.transAxes, va="top", fontsize=8.4, color="#334155",
    )
    fig.text(
        0.055, 0.035,
        "A/B：给定已提取嵌入，610 条查询 × 9 轮；A 标注为不缓存 / 缓存倍数。C：observe + identify，3 身份。",
        fontsize=8.3, color="#475569",
    )

    path = FIGS / "cache_prototype_results_20261218"
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    print(path.with_suffix(".png"))


if __name__ == "__main__":
    main()
