"""Plot the saved, preregistered MobileFaceNet pruning evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pruning_20261218"
QOUT = ROOT / "outputs" / "quantization"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

STYLES = {
    "fp32": ("#475569", "FP32 原模型", "-"),
    "structured_fp32": ("#0F766E", "主候选：结构化裁剪 FP32", "-"),
    "original_int8": ("#D97706", "原始静态 INT8", "--"),
    "pruned_int8": ("#7C3AED", "裁剪后静态 INT8", "-."),
}
BENCH_LABELS = ["fp32", "structured_fp32", "original_int8", "pruned_int8"]


def main() -> None:
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    prior = json.loads((QOUT / "results.json").read_text(encoding="utf-8"))
    structured = r["structured"]["structured_calibration_sweep"]
    selected = r["structured"]["selected"]
    unstructured = r["unstructured"]
    eff = r["efficiency"]["models"]
    decision = r["decision"]
    fp_cal = r["baseline_fp32"]["calibration"]["summary"]["closed_set_top1"] * 100
    fp_test = r["baseline_fp32"]["test"]
    sel_test = r["selected_evaluation"]["test"]
    sel_cal = r["selected_evaluation"]["calibration"]["summary"]
    sel_h = selected["hidden_channels"]
    sel_k = selected["output_channels"]

    fig = plt.figure(figsize=(16.2, 10.6))
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.83, bottom=0.15,
                          hspace=0.42, wspace=0.25)
    fig.text(0.065, 0.953, "MobileFaceNet 后训练裁剪：结构化通道裁剪真正缩小模型，幅度置零不自动省空间",
             fontsize=17, fontweight="bold", ha="left", va="top", color="#0F172A")
    fig.text(0.065, 0.905,
             f"主候选：保留 H={sel_h}、输出通道 K64→{sel_k}，文件体积 −{decision['size_reduction_pct_vs_fp32']:.1f}%｜"
             f"留出测试 Top-1 {sel_test['closed_set_top1_correct']}/306 vs FP32 {fp_test['closed_set_top1_correct']}/306｜"
             f"嵌入均值时延 {decision['embedding_mean_latency_change_pct_vs_fp32']:+.1f}%",
             fontsize=10.8, ha="left", va="top", color="#334155")

    ax = fig.add_subplot(gs[0, 0])
    xs = [row["model_size_bytes"] / 1048576 for row in structured]
    ys = [row["closed_set_top1"] * 100 for row in structured]
    fixed_h = sorted([row for row in structured if row["hidden_channels"] == 512],
                     key=lambda row: row["model_size_bytes"])
    ax.plot([row["model_size_bytes"] / 1048576 for row in fixed_h],
            [row["closed_set_top1"] * 100 for row in fixed_h], color="#CBD5E1", lw=1.3, zorder=1)
    for row, x, y in zip(structured, xs, ys):
        is_fixed_h = row["hidden_channels"] == 512
        ax.scatter(x, y, marker="o" if is_fixed_h else "^", s=52 if is_fixed_h else 58,
                   color="#0F766E" if row["calibration_gate_pass"] else "#94A3B8",
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter([r["source_model"]["size_bytes"] / 1048576], [fp_cal], marker="s", s=75,
               color="#475569", zorder=4)
    ax.axhline(fp_cal - 1.0, color="#B45309", ls="--", lw=1.2)
    ax.text(0.015, fp_cal - 1.0 - 0.13, f"校准质量门：FP32 Top-1 − 1pp = {fp_cal - 1.0:.2f}%",
            transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=8.6, color="#B45309")
    ax.scatter([selected["model_size_bytes"] / 1048576], [selected["closed_set_top1"] * 100],
               marker="*", s=260, color="#BE123C", edgecolor="white", linewidth=0.8, zorder=5)
    ax.annotate(f"选中 H{sel_h}K{sel_k}\n{selected['model_size_bytes'] / 1048576:.2f} MiB，Top-1 {selected['closed_set_top1_correct']}/306",
                xy=(selected["model_size_bytes"] / 1048576, selected["closed_set_top1"] * 100),
                xytext=(-12, -38), textcoords="offset points", ha="right", va="top", fontsize=8.8,
                color="#881337", arrowprops={"arrowstyle": "->", "color": "#BE123C", "lw": 1.2})
    ax.annotate("FP32 基线", xy=(r["source_model"]["size_bytes"] / 1048576, fp_cal),
                xytext=(-6, 7), textcoords="offset points", ha="right", va="bottom", fontsize=8.8,
                color="#334155")
    ax.scatter([], [], color="#0F766E", label="合格（圆：H=512；三角：也裁 H）", s=44)
    ax.scatter([], [], color="#94A3B8", label="校准门未通过", s=44)
    ax.scatter([], [], color="#BE123C", marker="*", label="冻结规则选中", s=120)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2)
    ax.set_xlabel("ONNX 文件体积（MiB）")
    ax.set_ylabel("校准集闭环 Top-1（%）")
    ax.set_title("A  结构化 embedding-head 裁剪：13 个预注册候选的校准权衡", loc="left", fontweight="bold")
    ax.grid(True, alpha=0.18, lw=0.7)
    ax.set_ylim(min(min(ys), fp_cal - 1.0) - 0.8, max(max(ys), fp_cal) + 0.25)

    ax = fig.add_subplot(gs[0, 1])
    zx = [row["actual_zero_fraction"] * 100 for row in unstructured]
    cal_y = [row["calibration"]["summary"]["closed_set_top1"] * 100 for row in unstructured]
    test_y = [row["test"]["closed_set_top1"] * 100 for row in unstructured]
    ax.plot([0] + zx, [fp_cal] + cal_y, "-o", color="#0F766E", lw=1.8, ms=5.5, label="校准 Top-1")
    ax.plot([0] + zx, [fp_test["closed_set_top1"] * 100] + test_y, "--s", color="#BE123C", lw=1.8, ms=5.5,
            label="留出测试 Top-1（描述性）")
    for x, y in zip(zx, test_y):
        if y < 50:
            offset, align = ((8, 5), "left") if x < 80 else ((-5, 8), "right")
        else:
            offset, align = ((0, 7), "center")
        ax.annotate(f"{y:.1f}%", xy=(x, y), xytext=offset, textcoords="offset points",
                    ha=align, va="bottom", fontsize=8.1, color="#9F1239")
    ax.set_xlabel("Conv/Gemm 权重被置零的实际比例（%）")
    ax.set_ylabel("闭环 Top-1（%）")
    ax.set_xlim(-4, 96)
    ax.set_ylim(0, 113)
    ax.set_title("B  全局幅度裁剪（非结构化对照）：权重稀疏不等于体积或精度达标", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.18, lw=0.7)
    ax.legend(loc="lower left", frameon=False)

    ax = fig.add_subplot(gs[1, 0])
    with (OUT / "embed_latency_frames.csv").open(encoding="utf-8") as handle:
        latency_rows = list(csv.DictReader(handle))
    for label in BENCH_LABELS:
        vals = np.sort(np.asarray([float(row["latency_ms"]) for row in latency_rows if row["model"] == label]))
        color, name, style = STYLES[label]
        ax.step(vals, np.arange(1, len(vals) + 1) / len(vals) * 100, where="post", color=color,
                ls=style, lw=2.0, label=f"{name}（{eff[label]['mean_ms']:.1f} ms）")
    ax.set_xscale("log")
    ax.set_xlabel("单图嵌入时延（ms，对数轴）")
    ax.set_ylabel("经验 CDF（%）")
    ax.set_ylim(0, 101)
    ax.set_title("C  单图嵌入时延经验 CDF：每模型 1,000 次、交替分块计时", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.18, lw=0.7)
    ax.legend(loc="upper left", fontsize=8.3, frameon=False)

    ax = fig.add_subplot(gs[1, 1])
    model_order = ["fp32", "structured_fp32", "original_int8", "pruned_int8"]
    display = ["FP32\n原模型", f"结构化\n输出64→{sel_k}", "原始\nINT8", "裁剪→\nINT8"]
    metrics = [
        ("Top-1", [fp_test["closed_set_top1"], sel_test["closed_set_top1"],
                   prior["metrics"]["int8"]["test"]["closed_set_top1"], r["quantized_pruned"]["test"]["closed_set_top1"]]),
        ("TAR", [fp_test["tar"], sel_test["tar"],
                 prior["metrics"]["int8"]["test"]["tar"], r["quantized_pruned"]["test"]["tar"]]),
        ("FAR", [fp_test["far"], sel_test["far"],
                 prior["metrics"]["int8"]["test"]["far"], r["quantized_pruned"]["test"]["far"]]),
    ]
    colors = {"Top-1": "#0F766E", "TAR": "#2563EB", "FAR": "#BE123C"}
    width = 0.25
    x = np.arange(len(model_order))
    for j, (name, values) in enumerate(metrics):
        bars = ax.bar(x + (j - 1) * width, [v * 100 for v in values], width=width,
                      color=colors[name], label=name, alpha=0.92)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.3, f"{value * 100:.1f}",
                    ha="center", va="bottom", fontsize=7.5, color="#334155", rotation=90)
    ax.set_xticks(x, display)
    ax.set_ylim(0, 119)
    ax.set_ylabel("测试集比例（%）")
    ax.set_title("D  留出测试对照：306 known / 304 unknown，各模型用校准阈值", loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=8.8)
    ax.grid(True, axis="y", alpha=0.18, lw=0.7)

    fig.text(0.065, 0.092,
             "数据：固定人物隔离 LFW 划分，305 校准身份（1,220 图）仅用于通道能量、强度选择与阈值；305 测试身份（1,220 图）只在主候选冻结后评估一次。",
             fontsize=8.7, color="#334155")
    fig.text(0.065, 0.059,
             "规则：校准 Top-1 与 TAR 降幅均 ≤1pp 的候选中选体积最小者；主判据：测试 Top-1 降幅 ≤1pp，且体积或时延至少一项改善。非结构化幅度裁剪的稠密 ONNX 体积不变。",
             fontsize=8.7, color="#334155")
    fig.text(0.065, 0.024,
             "时延仅测已对齐 112×112 内存图的 MobileFaceNet 嵌入，不含检测/对齐/I/O；仅本机 CPU/ONNX Runtime 描述性结果，不声称 ARM/NPU、眼镜端或跨库泛化。",
             fontsize=8.45, color="#64748B")

    base = FIGS / "pruning_results_20261218"
    fig.savefig(base.with_suffix(".png"), dpi=220)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)
    print(base.with_suffix(".png"))


if __name__ == "__main__":
    main()
