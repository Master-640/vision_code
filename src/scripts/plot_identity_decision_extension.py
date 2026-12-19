"""Plot the preregistered identity-decision extension from saved CSV/JSON only."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs" / "identity_decision_extension_20261218"
from face_demo.protocol_extension import NORM_GRID  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 8.5,
})

RAW = "#64748B"
TEAL = "#0F766E"
BLUE = "#2563EB"
ORANGE = "#D97706"
PURPLE = "#7C3AED"
RED = "#BE123C"
GREEN = "#15803D"


def read_csv(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional(value: str) -> float | None:
    return None if value == "" else float(value)


def p1_curve(rows: list[dict], score_key: str, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    known = [row for row in rows if row["split"] == "test" and row["role"] == "known"]
    unknown = [row for row in rows if row["split"] == "test" and row["role"] == "unknown"]
    ks = np.asarray([float(row[score_key]) for row in known])
    kc = np.asarray([row["top1_correct"] == "True" for row in known])
    us = np.asarray([float(row[score_key]) for row in unknown])
    x = np.asarray([np.mean(us >= tau) * 100 for tau in taus])
    y = np.asarray([np.mean((ks >= tau) & kc) * 100 for tau in taus])
    return x, y


def seq_curve(rows: list[dict], prefix: str, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    known = [row for row in rows if row["split"] == "test" and row["role"] == "known"]
    unknown = [row for row in rows if row["split"] == "test" and row["role"] == "unknown"]
    x, y = [], []
    for tau in taus:
        fa = 0
        for row in unknown:
            if any((z := optional(row[f"{prefix}_t{t}_z"])) is not None and z >= tau for t in range(1, 5)):
                fa += 1
        kc = 0
        for row in known:
            for t in range(1, 5):
                z = optional(row[f"{prefix}_t{t}_z"])
                if z is not None and z >= tau:
                    kc += int(row[f"{prefix}_t{t}_correct"] == "True")
                    break
        x.append(fa / len(unknown) * 100)
        y.append(kc / len(known) * 100)
    return np.asarray(x), np.asarray(y)


def fixed_curve(rows: list[dict], base: str, taus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    known = [row for row in rows if row["split"] == "test" and row["role"] == "known"]
    unknown = [row for row in rows if row["split"] == "test" and row["role"] == "unknown"]
    x = np.asarray([np.mean([float(row[f"{base}_z"]) >= tau for row in unknown]) * 100 for tau in taus])
    y = np.asarray([np.mean([float(row[f"{base}_z"]) >= tau and row[f"{base}_correct"] == "True" for row in known]) * 100
                    for tau in taus])
    return x, y


def title_with_status(ax, title: str, status: str, color: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold", pad=36)
    ax.text(0.0, 1.012, status, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.0, color=color, linespacing=1.32)


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    queries = read_csv("per_query_protocol_fp32_int8_adaface.csv")
    trajectories = read_csv("per_identity_trajectory.csv")
    by_model = lambda rows, model: [r for r in rows if r["model"] == model]
    fig = plt.figure(figsize=(16.6, 12.4))
    gs = GridSpec(2, 2, figure=fig, left=0.06, right=0.975, top=0.86, bottom=0.10, hspace=0.48, wspace=0.20)
    raw_taus = np.round(np.linspace(0.05, 0.95, 181), 4)
    norm_taus = np.unique(np.round(np.concatenate([np.linspace(-2, 40, 421)]), 3))

    # A / B: shared protocol extension on both frozen encoders.
    for idx, (model, label) in enumerate((("fp32", "FP32"), ("int8", "INT8"))):
        ax = fig.add_subplot(gs[0, idx])
        rows = by_model(queries, model)
        xr, yr = p1_curve(rows, "raw_top1", raw_taus)
        xn, yn = p1_curve(rows, "z_top1", norm_taus)
        ax.plot(xr, yr, color=RAW, lw=1.9, label="Raw cosine｜test sweep")
        ax.plot(xn, yn, color=TEAL, lw=2.2, label="Cohort T-norm｜test sweep")
        points = results["protocol_extension_P1"][model]["operating_points"]
        styles = {
            "raw_empirical": (RAW, "o", "Raw-Empirical"),
            "norm_empirical": (TEAL, "s", "T-Norm Empirical"),
            "raw_crc": (RAW, "^", "Raw-CRC"),
            "norm_crc": (TEAL, "*", "T-Norm CRC"),
        }
        for method, (color, marker, name) in styles.items():
            p = points[f"{method}@0.05"]
            xx, yy = p["test"]["far"] * 100, p["test"]["tar"] * 100
            ax.scatter(xx, yy, s=95 if marker == "*" else 60, marker=marker, color=color,
                       edgecolor="#FFFFFF", linewidth=0.7, zorder=4, label=name + " @ α=.05")
        ax.set_xlabel("留出集 FAR（%，越低越好）")
        ax.set_ylabel("留出集 TAR（%，越高越好）")
        ax.set_xlim(-0.2, 22)
        ax.set_ylim(45, 101)
        ax.grid(alpha=0.23)
        ax.legend(loc="lower right", ncol=1, framealpha=0.94, borderpad=0.45)
        p = points["norm_crc@0.05"]
        base = points["raw_empirical@0.05"]
        status = ("P1 支持" if results["protocol_extension_P1"][model]["gate"]["p1_supported_at_alpha_0.05"]
                  else "P1 未过门槛")
        title_with_status(
            ax, f"P1 协议扩展｜{label} · 单帧 428 known / 424 unknown",
            f"{status}（门槛要求 TAR 不降）｜α=.05：T-Norm CRC TAR {p['test']['tar']*100:.1f}% / FAR {p['test']['far']*100:.1f}%；"
            f"Raw-Emp TAR {base['test']['tar']*100:.1f}% / FAR {base['test']['far']*100:.1f}%",
            GREEN if status == "P1 支持" else RED,
        )

    # C: trajectory-level multi-frame evidence.
    ax = fig.add_subplot(gs[1, 0])
    rows = by_model(trajectories, "fp32")
    taus = np.unique(np.concatenate([
        np.asarray([float(row[f"{prefix}_t{t}_z"]) for row in rows if row["split"] == "test"
                    for prefix in ("A1", "A1_equal")
                    for t in range(1, 5) if row[f"{prefix}_t{t}_z"] != ""])
    ]))
    for prefix, color, style, label, w in (
        ("A1", TEAL, "-", "A1 质量加权＋顺序停帧", 2.7),
        ("A1_equal", ORANGE, "--", "A1-Equal 等权顺序停帧（消融）", 1.9),
    ):
        xx, yy = seq_curve(rows, prefix, taus)
        ax.plot(xx, yy, color=color, ls=style, lw=w, label=label)
    xx, yy = fixed_curve(rows, "T_B2", taus)
    ax.plot(xx, yy, color=BLUE, lw=2.0, label="T-B2 固定前两帧均值")
    xx, yy = fixed_curve(rows, "T_B0", taus)
    ax.plot(xx, yy, color=RAW, ls=":", lw=1.6, label="T-B0 仅首帧")
    points = results["trajectory_A1"]["fp32"]["operating_points"]
    for key, color, marker in (("A1@0.05", TEAL, "*"), ("A1_equal@0.05", ORANGE, "s"),
                               ("T_B2@0.05", BLUE, "D"), ("T_B0@0.05", RAW, "o")):
        p = points[key]
        ax.scatter(p["test"]["far"] * 100, p["test"]["tar"] * 100, marker=marker, s=130 if marker == "*" else 78,
                   color=color, edgecolor="#FFFFFF", lw=0.8, zorder=5)
    ax.set_xlabel("轨迹级 FAR（%，106 个 unknown；越低越好）")
    ax.set_ylabel("轨迹级 TAR（%，107 个 known；越高越好）")
    ax.set_xlim(-0.5, 25)
    ax.set_ylim(20, 102)
    ax.grid(alpha=0.23)
    ax.legend(loc="lower right", framealpha=0.94)
    top1 = results["trajectory_A1"]["fp32"]["closed_top1"]
    p = points["A1@0.05"]
    eq = points["A1_equal@0.05"]
    quality_flag = "质量加权归因过线" if summary["A1_fp32_quality_weight_supported"] else "质量加权归因未过（等权消融同向）"
    title_with_status(
        ax, "A1 创新算法｜轨迹级多帧证据 · FP32 · 一身份一轨迹",
        f"点门槛 {'GO' if summary['A1_fp32_GO'] else 'STOP'}｜最终 Top-1：A1 {top1['A1_weighted_final']['correct']}/{top1['A1_weighted_final']['n']}，"
        f"T-B2 {top1['T_B2']['correct']}/{top1['T_B2']['n']}，T-B4-equal {top1['T_B4_equal']['correct']}/{top1['T_B4_equal']['n']}\n"
        f"α=.05：TAR {p['test']['tar']*100:.1f}% / FAR {p['test']['far']*100:.1f}% / 均值 {p['test']['overall_mean_frames']:.2f} 帧；"
        f"A1-Equal TAR {eq['test']['tar']*100:.1f}% / FAR {eq['test']['far']*100:.1f}%；{quality_flag}",
        ORANGE if summary["A1_fp32_GO"] and not summary["A1_fp32_quality_weight_supported"] else (GREEN if summary["A1_fp32_GO"] else RED),
    )

    # D: representation replacement.
    ax = fig.add_subplot(gs[1, 1])
    styles = (("fp32", RAW, "-", "MobileFaceNet FP32", "norm_crc", "P1"),
              ("int8", "#94A3B8", "--", "MobileFaceNet INT8", "norm_crc", "P1"),
              ("adaface", PURPLE, "-", "AdaFace IR-50 MS1MV2", "norm_crc", "A2"))
    for model, color, ls, label, method, section in styles:
        rows = by_model(queries, model)
        xs, ys = p1_curve(rows, "z_top1", norm_taus)
        ax.plot(xs, ys, color=color, ls=ls, lw=2.2 if model == "adaface" else 1.9, label=label + "｜T-norm sweep")
        if model == "adaface":
            p = results["representation_A2"]["encoder_protocol"]["adaface"]["operating_points"][f"{method}@0.05"]
        else:
            p = results["protocol_extension_P1"][model]["operating_points"][f"{method}@0.05"]
        ax.scatter(p["test"]["far"] * 100, p["test"]["tar"] * 100, color=color, marker="*", s=155,
                   edgecolor="#FFFFFF", lw=0.8, zorder=5)
    ax.set_xlabel("留出集 FAR（%，越低越好）")
    ax.set_ylabel("留出集 TAR（%，越高越好）")
    ax.set_xlim(-0.2, 22)
    ax.set_ylim(30, 101)
    ax.grid(alpha=0.23)
    ax.legend(loc="lower right", framealpha=0.94)
    h2a = results["representation_A2"]["H2a"]
    h2b = results["representation_A2"]["H2b"]
    latency = results["representation_A2"]["latency_and_model_size"]
    title_with_status(
        ax, "A2 创新算法｜冻结公开预训练表征 · 单帧",
        f"双门 {'PASS' if summary['A2_overall'] else '未过'}｜闭环 Top-1：AdaFace {h2a['adaface_correct']}/{h2a['n']} vs FP32 {h2a['baseline_correct']}/{h2a['n']}，"
        f"精确 McNemar p={h2a['one_sided_exact_mcnemar_p']:.2g}\n"
        f"α=.05：TAR {h2b['adaface_test']['tar']*100:.1f}% vs {h2b['baseline_fp32_test']['tar']*100:.1f}%；"
        f"FAR {h2b['adaface_test']['far']*100:.2f}% vs {h2b['baseline_fp32_test']['far']*100:.2f}%；"
        f"仅嵌入中位 {latency['adaface']['median_ms']:.1f} ms / {latency['adaface']['model_bytes']/2**20:.0f} MiB",
        GREEN if summary["A2_overall"] else ORANGE,
    )

    fig.suptitle("GlassID｜身份识别与决策：协议扩展与创新算法一次性 AgeDB 留出读数", fontsize=18, fontweight="bold", y=0.977)
    fig.text(0.5, 0.941,
             "426 人人物隔离：校准 213（107 known / 106 unknown）+ 留出 213（同数）；每 known 2 张建原型、4 张查询；阈值只在校准选择。",
             ha="center", fontsize=10.2, color="#334155")
    fig.text(0.5, 0.027,
             "边界：AgeDB 测试集在旧 B0–B3 已看过，本轮仅是一次预注册的探索读数，不是独立确认；"
             "P1 是查询级风险，A1 是每条 unknown 轨迹是否曾误接受，分母与风险含义不同，不能跨面板拼排名。",
             ha="center", fontsize=9.4, color="#475569")
    fig.savefig(OUT / "fig_identity_decision_extension_main.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT / "fig_identity_decision_extension_main.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_identity_decision_extension_main.svg", bbox_inches="tight")
    plt.close(fig)

    # Cost / ranking companion.
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    models = ["fp32", "int8", "adaface"]
    labels = ["MobileFaceNet\nFP32", "MobileFaceNet\nINT8", "AdaFace IR-50\nMS1MV2"]
    colors = [RAW, "#94A3B8", PURPLE]
    top1_counts = []
    for model in models:
        top1_counts.append(sum(row["top1_correct"] == "True" for row in by_model(queries, model)
                               if row["split"] == "test" and row["role"] == "known"))
    bars = axes[0].bar(labels, top1_counts, color=colors, width=0.68)
    axes[0].set_ylim(0, 450)
    axes[0].set_ylabel("留出集闭环 Top-1 正确数 / 428")
    axes[0].set_title("闭环 Top-1｜先看排序", loc="left", fontweight="bold")
    for bar, count in zip(bars, top1_counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, count + 6, f"{count}/428\n{count/428*100:.2f}%",
                     ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(range(3), labels)
    axes[0].grid(axis="y", alpha=0.2)

    med = [latency[model]["median_ms"] for model in models]
    bars = axes[1].bar(labels, med, color=colors, width=0.68)
    axes[1].set_ylabel("仅嵌入中位时延（ms，batch=1）")
    axes[1].set_title("CPU 嵌入成本｜不含检测/对齐", loc="left", fontweight="bold")
    for bar, value, model in zip(bars, med, models):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + max(med) * 0.018,
                     f"{value:.1f} ms\n{latency[model]['model_bytes']/2**20:.1f} MiB", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(med) * 1.23)
    axes[1].set_xticks(range(3), labels)
    axes[1].grid(axis="y", alpha=0.2)

    ax = axes[2]
    names = ["A1 质量加权", "A1-Equal", "T-B2 固定两帧"]
    ff = [results["trajectory_A1"]["fp32"]["operating_points"][f"{key}@0.05"]["test"]["overall_mean_frames"]
          for key in ("A1", "A1_equal", "T_B2")]
    bars = ax.barh(names[::-1], ff[::-1], color=[BLUE, ORANGE, TEAL], height=0.55)
    ax.set_xlim(0, 4.2)
    ax.set_xlabel("α=.05 时平均消耗帧数（上限 4）")
    ax.set_title("A1 顺序停帧成本", loc="left", fontweight="bold")
    for bar, value in zip(bars, ff[::-1]):
        ax.text(value + 0.07, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    fig.suptitle("GlassID 扩展｜Top-1、嵌入成本与轨迹停帧成本", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_identity_decision_extension_cost.png", dpi=240, bbox_inches="tight")
    fig.savefig(OUT / "fig_identity_decision_extension_cost.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_identity_decision_extension_cost.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_identity_decision_extension_main.png")
    print("wrote", OUT / "fig_identity_decision_extension_cost.png")


if __name__ == "__main__":
    main()
