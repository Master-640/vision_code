"""Plot the descriptive C2 exposure/gain tradeoff curves from saved results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "imaging_p1_c2_20261219"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})
METRICS = ("closed_set_top1", "tar", "far")
LABELS = {"closed_set_top1": "闭环 Top-1（%）", "tar": "TAR（%）", "far": "FAR（%）"}
B_COLORS = {0: "#64748B", 4: "#2563EB", 8: "#C2410C"}
B_MARKERS = {0: "D", 4: "o", 8: "s"}


def rate_ci(row: dict, metric: str) -> tuple[float, float, float]:
    value = row[metric] * 100.0
    lo, hi = row[f"{metric}_wilson95"]
    return value, max(0.0, value - lo * 100.0), max(0.0, hi * 100.0 - value)


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    e_levels = sorted({c["params"]["deficit_stops"] for c in manifest["conditions"] if c["group"] != "clean"})
    b_levels = sorted({c["params"]["nominal_blur_px"] for c in manifest["conditions"] if c["group"] != "clean"})
    locked_for = {(p["deficit_stops"], p["nominal_blur_px"]): p["condition"]
                  for p in manifest["policies"] if p["policy"] == "locked"}
    for model in ("fp32", "int8"):
        sums = {s["id"]: s for s in results["summary"] if s["model"] == model}
        clean = sums["clean"]
        far_max = max([100.0 * sums[c["id"]]["far"] + 100.0 * (sums[c["id"]]["far_wilson95"][1] - sums[c["id"]]["far"])
                       for c in manifest["conditions"] if c["group"] != "clean"])
        fig, axes = plt.subplots(3, 3, figsize=(15.8, 10.8))
        fig.subplots_adjust(left=0.062, right=0.986, top=0.855, bottom=0.105, hspace=0.25, wspace=0.15)
        fig.text(0.062, 0.955, "P1-C2 曝光时间—增益分配：目标亮度补偿下的运动 / 噪声—识别边界",
                 fontsize=17.5, fontweight="bold", color="#0F172A", ha="left", va="top")
        fig.text(0.062, 0.916,
                 f"固定 610 张查询（known 306／unknown 304）｜{model.upper()} 阈值 {0.275 if model == 'fp32' else 0.305} 冻结"
                 "｜描述性曲线、不设通过线；检不出计失败",
                 fontsize=10.5, color="#475569", ha="left", va="top")
        for col, e in enumerate(e_levels):
            for row, metric in enumerate(METRICS):
                ax = axes[row, col]
                cv, _, _ = rate_ci(clean, metric)
                ax.axhline(cv, color="#64748B", ls=":", lw=1.05, alpha=0.85)
                for b in b_levels:
                    auto = sorted([(s["params"]["blur_length_px"], cid, s) for cid, s in sums.items()
                                   if s["group"] == "auto" and s["params"]["deficit_stops"] == e
                                   and s["params"]["nominal_blur_px"] == b], key=lambda t: t[0])
                    vals = [rate_ci(s, metric) for _, _, s in auto]
                    xx = [v[0] for v in auto]
                    ax.errorbar(xx, [v[0] for v in vals],
                                yerr=np.array([[v[1] for v in vals], [v[2] for v in vals]]),
                                fmt=B_MARKERS[b] + "-", color=B_COLORS[b], lw=1.55, ms=4.4,
                                capsize=1.9, elinewidth=0.75, label=f"b={b} px（自动上限族）")
                    lid = locked_for[(e, b)]
                    if lid not in {cid for _, cid, _ in auto}:
                        lv = rate_ci(sums[lid], metric)
                        ax.scatter([b], [lv[0]], marker="X", s=34, facecolors="none", edgecolors=B_COLORS[b],
                                   linewidths=1.0, zorder=4, label="locked x=1,g=1" if (row == 0 and col == 0 and b == b_levels[0]) else None)
                ax.set_xscale("symlog", linthresh=1.0, linscale=0.8, base=10)
                ax.set_xlim(0, 180)
                ax.set_xticks([0, 4, 8, 12, 16, 32, 64, 128])
                ax.set_xticklabels(["0", "4", "8", "12", "16", "32", "64", "128"])
                ax.xaxis.set_minor_locator(NullLocator())
                if row < 2:
                    ax.set_ylim(0, 104)
                else:
                    ax.set_ylim(0, max(15.0, far_max * 1.15))
                if row == 2:
                    ax.set_xlabel("实际曝光拖影全宽 L=b·x（px）")
                if col == 0:
                    ax.set_ylabel(LABELS[metric])
                if row == 0:
                    ax.set_title(f"e={e} 档（相对光量 $2^{{-{e}}}$）", loc="left", fontweight="bold")
                ax.grid(alpha=0.16, lw=0.7)
                if row == 0 and col == 0:
                    ax.scatter([], [], marker="X", s=34, facecolors="none", edgecolors="#334155",
                               linewidths=1.0, label="locked x=1,g=1")
                    handles, labels = ax.get_legend_handles_labels()
                    # Keep only one legend entry per b/locked style; aliased lines are self-explanatory.
                    seen, hh, ll = set(), [], []
                    for h, l in zip(handles, labels):
                        if l not in seen:
                            seen.add(l)
                            hh.append(h)
                            ll.append(l)
                    ax.legend(hh, ll, loc="lower left", frameon=False, fontsize=7.8, handlelength=1.8)
        fig.text(0.062, 0.044,
                 "自动点：$x=\\min(2^e,\\,B/b)$（b=0 或 B=∞ 时 x=2^e），$g=2^e/x$；同一 b 的折线按结果拖影 L 从小到大连接，"
                 "展开的是上限 B∈{4,8,12,16,∞} 的连续取舍，不是多个相机实测。",
                 fontsize=9.2, color="#475569", ha="left")
        fig.text(0.062, 0.018,
                 "点＝固定分母计数率，误差棒＝Wilson 95%；灰色点线＝clean 原图。"
                 "着色只区分参考曝光拖影 b（px）；空心×＝未补偿锁定 x=1,g=1。"
                 "LFW 250×250 数字条件仿真，oracle 目标亮度，不是自动曝光固件或相机实测。",
                 fontsize=9.2, color="#475569", ha="left")
        suffix = "" if model == "fp32" else "_int8"
        name = f"imaging_p1_c2_results_20261219{suffix}"
        for ext in ("png", "pdf", "svg"):
            fig.savefig(FIGS / f"{name}.{ext}", dpi=200 if ext == "png" else None)
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
