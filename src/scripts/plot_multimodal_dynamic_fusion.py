"""Plot the frozen CREMA-D face–voice fusion evaluation from saved results only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "multimodal_dynamic_fusion_20261218"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.4,
})

COLORS = {
    "face_only": "#9CA3AF",
    "voice_only": "#64748B",
    "equal": "#D97706",
    "fixed_weight": "#2563EB",
    "dynamic": "#BE123C",
}
SHORT = {
    "face_only": "人脸单模态",
    "voice_only": "声纹单模态",
    "equal": "等权融合",
    "fixed_weight": "固定权重",
    "dynamic": "动态质量加权",
}
ORDER = ["face_only", "voice_only", "equal", "fixed_weight", "dynamic"]
LINESTYLES = {"face_only": ":", "voice_only": "--", "equal": "-.", "fixed_weight": "--", "dynamic": "-"}


def read_csv(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    summary = results["summary"]
    frozen = json.loads((OUT / "frozen_parameters.json").read_text(encoding="utf-8"))
    fixed_weight = float(frozen["fixed_weight"])
    labels = {m: (f"{SHORT[m]}（w={fixed_weight:.2f}）" if m == "fixed_weight" else SHORT[m]) for m in ORDER}
    det = read_csv("det_curves.csv")
    weights = read_csv("test_quality_weights.csv")
    os = float(summary["methods"]["dynamic"]["n_unknown"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    ax = axes[0, 0]
    for method in ORDER:
        points = [(float(r["far"]), float(r["tar"])) for r in det if r["method"] == method]
        far = np.asarray([p[0] * 100 for p in points])
        tar = np.asarray([p[1] * 100 for p in points])
        mask = far > 0
        ax.plot(far[mask], tar[mask], color=COLORS[method], lw=2.2 if method == "dynamic" else 1.7,
                ls=LINESTYLES[method], label=labels[method])
    ax.axvline(1.0, color="#7C3AED", ls="--", lw=1.2, alpha=0.8)
    ax.text(1.08, 2.0, "目标 FAR=1%", color="#7C3AED", fontsize=8.5, rotation=90, va="bottom")
    for method in ORDER:
        m = summary["methods"][method]
        if m["far"] > 0:
            ax.scatter([m["far"] * 100], [m["tar"] * 100], s=42, color=COLORS[method], edgecolor="white", linewidth=0.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(max(0.035, (1.0 / max(os, 1.0)) * 100 * 0.7), 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("测试 FAR（%，对数轴）")
    ax.set_ylabel("测试 TAR（%）")
    ax.set_title("(a) DET 曲线与 $\\alpha=0.01$ 主操作点")
    ax.grid(True, which="both", alpha=0.18)
    ax.legend(loc="lower right", ncol=1, frameon=False)
    ax.text(0.02, 0.80, "人脸 / 等权 / 固定 / 动态\n四条曲线在 TAR=100% 处重合", transform=ax.transAxes,
            fontsize=8.4, color="#334155")

    ax = axes[0, 1]
    x = np.arange(len(ORDER))
    width = 0.25
    metrics = [("top1", "闭环 Top-1"), ("tar", "TAR"), ("far", "FAR")]
    for j, (key, label) in enumerate(metrics):
        vals = [summary["methods"][m][key] * 100 for m in ORDER]
        bars = ax.bar(x + (j - 1) * width, vals, width=width, label=label, color=["#0F766E", "#D97706", "#BE123C"][j], alpha=0.88)
        for bar, value in zip(bars, vals):
            shown = f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, shown, ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m].replace("固定权重", f"固定权重\nw={fixed_weight:.2f}") for m in ORDER], fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("百分比（%）")
    ax.set_title("(b) 留出测试主读数（青=Top-1，橙=TAR，红=FAR）")
    ax.grid(axis="y", alpha=0.18)

    ax = axes[1, 0]
    face_weights = np.asarray([float(r["face_weight_top1"]) for r in weights])
    ax.hist(face_weights, bins=np.linspace(0, 1, 31), color="#2563EB", alpha=0.82, edgecolor="white")
    ax.axvline(float(np.median(face_weights)), color="#BE123C", lw=2.0)
    q10, q90 = np.percentile(face_weights, [10, 90])
    ax.set_xlim(0, 1)
    ax.set_xlabel("动态融合中该查询的归一化人脸权重 $w_f$")
    ax.set_ylabel("测试查询数")
    ax.set_title("(c) 质量权重的样本级变化（动态方法）")
    ax.text(0.02, 0.95,
            f"中位 {np.median(face_weights):.3f}\nP10–P90 {q10:.3f}–{q90:.3f}\n跨度 {np.max(face_weights)-np.min(face_weights):.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.grid(axis="y", alpha=0.18)

    ax = axes[1, 1]
    keys = ["face_quality_auc", "voice_quality_auc"]
    values = [summary["quality_diagnostics"].get(k) for k in keys]
    if values[1] is not None:
        ax.bar([0], [values[1]], width=0.42, color="#7C3AED", alpha=0.88)
        ax.axvline(0.5, color="#64748B", ls="--", lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0], ["声纹 $q_v$"])
        ax.text(0, values[1] + 0.02, f"{values[1]:.3f}", ha="center", va="bottom", fontsize=9)
    if values[0] is None:
        ax.text(0.3, 0.86, "人脸 $q_f$：单模态 top-1 全对，AUC 无定义", transform=ax.transAxes, fontsize=8.8, color="#475569")
    ax.set_xlabel("测试已知查询 AUC（对单模态 top-1 正确性）")
    ax.set_title("(d) 质量校准是否携带模态可靠性信息")
    ax.grid(axis="x", alpha=0.18)

    fig.suptitle("人脸–声纹动态质量加权融合｜CREMA-D 探索实验（修正后的留出诊断）", fontsize=15.5, y=0.995)
    known = summary["methods"]["dynamic"]["n_known"]
    unknown = summary["methods"]["dynamic"]["n_unknown"]
    fig.text(0.5, 0.015, f"测试共同分析集：{known} known / {unknown} unknown；FAR=0 的点不在对数轴上显示；虚线为预设 1% FAR 目标。",
             ha="center", fontsize=8.5, color="#475569")
    fig.text(0.5, 0.0, "首次阈值校准实现错误已作废（偏差记录 01）；本图为同一预注册的修正后探索重跑。",
             ha="center", fontsize=8.0, color="#9F1239")
    fig.tight_layout(rect=(0, 0.045, 1, 0.97), h_pad=2.0, w_pad=2.0)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_multimodal_dynamic_fusion_main.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_multimodal_dynamic_fusion_main.png")


if __name__ == "__main__":
    main()
