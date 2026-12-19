"""Plot the frozen low-frequency cache trace study from saved JSON/CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "low_frequency_cache_20261218"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

STYLES = {
    "none": ("#94A3B8", "无缓存", (0, (3, 2))),
    "lru": ("#2563EB", "LRU（近期最近）", "-"),
    "lfu": ("#0F766E", "LFU（累计高频）", "-"),
    "low_frequency": ("#C2410C", "低频优先（本算法）", "-"),
}
METHODS = ("none", "lru", "lfu", "low_frequency")


def cumulative_by_low_request(rows: list[dict], method: str) -> tuple[np.ndarray, np.ndarray]:
    events = [row for row in rows if row["method"] == method and row["frequency_group"] == "low"]
    hits = np.cumsum(np.asarray([int(row["hit"]) for row in events]))
    return np.arange(1, len(events) + 1), hits / np.arange(1, len(events) + 1) * 100


def cumulative_overall(rows: list[dict], method: str) -> tuple[np.ndarray, np.ndarray]:
    events = [row for row in rows if row["method"] == method]
    hits = np.cumsum(np.asarray([int(row["hit"]) for row in events]))
    return np.arange(1, len(events) + 1), hits / np.arange(1, len(events) + 1) * 100


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    with (OUT / "per_request.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.65))
    fig.subplots_adjust(left=0.06, right=0.975, top=0.72, bottom=0.20, wspace=0.21)
    fig.text(0.06, 0.935, "低频优先动态缓存：低频组命中率更高，整体命中率更低", fontsize=16.5,
             fontweight="bold", ha="left", va="top", color="#0F172A")
    fig.text(0.06, 0.875, "同一份合成访问序列、同一容量 C=8｜命中率是“少走一次慢路径”的代理，不是实测时延或真实用户体验",
             fontsize=10, ha="left", va="top", color="#475569")

    ax = axes[0]
    for method in METHODS:
        x, y = cumulative_by_low_request(rows, method)
        color, label, style = STYLES[method]
        ax.plot(x, y, color=color, lw=2.2, ls=style, label=label)
        final = y[-1]
        ax.annotate(f"{final:.1f}%", xy=(x[-1], final), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9.5, color=color, fontweight="bold" if method == "low_frequency" else None)
    ax.set_xlim(0, 202)
    ax.set_ylim(-2, 55)
    ax.set_xlabel("低频组请求序号（共 185 条）")
    ax.set_ylabel("截至当前的低频组累计命中率（%）")
    ax.set_title("A  预注册主读数：低频反复出现者得到的命中", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.7)

    ax = axes[1]
    for method in METHODS:
        x, y = cumulative_overall(rows, method)
        color, label, style = STYLES[method]
        ax.plot(x, y, color=color, lw=2.2, ls=style, label=label)
        final = y[-1]
        ax.annotate(f"{final:.1f}%", xy=(x[-1], final), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9.5, color=color)
    ax.set_xlim(0, 3250)
    ax.set_ylim(-2, 82)
    ax.set_xlabel("全部请求序号（共 3016 条）")
    ax.set_ylabel("截至当前的全体累计命中率（%）")
    ax.set_title("B  代价：平均命中率并非该策略的优化目标", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.7)
    ax.text(0.965, 0.42,
            "本算法把容量给最低频的反复出现者；\n高频熟人命中减少，LFU 的全体命中率更高。",
            transform=ax.transAxes, va="center", ha="right", fontsize=9.3, color="#334155",
            bbox={"facecolor": "white", "edgecolor": "#E2E8F0", "pad": 7, "alpha": 0.92})

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.052, 0.842), ncol=4,
               frameon=False, fontsize=10.2, handlelength=2.2, columnspacing=1.8)

    fig.text(0.06, 0.095,
             "数据：48 个匿名真实 512 维原型；32 个反复身份按 Zipf(1.1) 抽 3000 次，另插入 16 个只出现一次的临时身份。",
             fontsize=8.8, color="#334155")
    fig.text(0.06, 0.054,
             "算法：滚动窗口 512 次、出现至少 2 次才有资格；保留近期次数最低的 8 个身份，同次数最近优先。临时身份不占缓存。",
             fontsize=8.8, color="#334155")
    fig.text(0.06, 0.015,
             "结果仅描述这一固定合成序列及 20 个同分布种子的稳定性检查；不执行检测/匹配，不声称毫秒时延或真实满意度。",
             fontsize=8.3, color="#64748B")

    base = FIGS / "low_frequency_cache_results_20261218"
    fig.savefig(base.with_suffix(".png"), dpi=220)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)
    print(base.with_suffix(".png"))


if __name__ == "__main__":
    main()
