from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SRC = Path(r"D:\code_in_vscode\vision_code\outputs\imaging_p1_20261219\summary.csv")
OUT = Path(r"D:\code_in_vscode\vision_code\.test_tmp\sustech_template\02_robustness_three_axes.png")

INK = "#0B3B3E"
MUTED = "#637574"
FP32 = "#0B6B67"
INT8 = "#D97915"
GRID = "#DDE7E3"
NOTE = "#885100"
WARN_FILL = "#FFF3D9"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

with SRC.open(newline="", encoding="utf-8-sig") as f:
    ROWS = list(csv.DictReader(f))


def val(model: str, ident: str, col: str) -> float:
    hit = [r for r in ROWS if r["model"] == model and r["id"] == ident]
    assert len(hit) == 1, (model, ident, len(hit))
    return float(hit[0][col])


fig, axes = plt.subplots(1, 3, figsize=(12.04, 3.18), dpi=300)
fig.patch.set_alpha(0)
fig.subplots_adjust(left=0.042, right=0.992, top=0.79, bottom=0.195, wspace=0.25)

for ax in axes:
    ax.set_facecolor((1, 1, 1, 0))
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=8.5, colors=MUTED, length=3, width=0.8, pad=2.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AFC5C1")
        ax.spines[side].set_linewidth(0.8)


def panel_title(ax, head: str, sub: str) -> None:
    ax.text(0.0, 1.185, head, transform=ax.transAxes, fontsize=12.1, weight="bold",
            color=INK, ha="left", va="bottom")
    ax.text(0.0, 1.045, sub, transform=ax.transAxes, fontsize=8.55, color=MUTED,
            ha="left", va="bottom")


# A — equivalent resolution
ax = axes[0]
id_res = [
    ("res_s010", 12.2), ("res_s015", 18.3), ("res_s020", 24.4),
    ("res_s025", 30.5), ("res_s030", 36.6), ("res_s040", 48.8),
    ("res_s050", 61.0), ("res_s060", 73.2), ("res_s080", 97.6),
]
clean_h = val("fp32", "clean", "detected_bbox_h_median")
xs = [h for _, h in id_res] + [clean_h]
fp = [val("fp32", ident, "tar") * 100 for ident, _ in id_res] + [val("fp32", "clean", "tar") * 100]
it = [val("int8", ident, "tar") * 100 for ident, _ in id_res] + [val("int8", "clean", "tar") * 100]
ax.set_xscale("log")
ax.axvspan(18.3, 30.5, color=WARN_FILL, alpha=0.72, zorder=0, lw=0)
ax.plot(xs, fp, color=FP32, marker="o", ms=3.1, lw=1.9, label="FP32", zorder=4)
ax.plot(xs, it, color=INT8, marker="s", ms=2.8, lw=1.5, ls=(0, (3.2, 2.0)), label="INT8", zorder=4)
ax.set_xlim(11.4, 132)
ax.set_ylim(0, 104)
ax.set_xticks([12.2, 18.3, 24.4, 30.5, 36.6, 48.8, 61.0, 73.2, 97.6, 122.0])
ax.set_xticklabels(["12", "18", "24", "30", "37", "49", "61", "73", "98", "122"], fontsize=7.8)
ax.minorticks_off()
ax.set_xlabel("等效人脸框高（px）", fontsize=9.0, color=INK, labelpad=3)
ax.set_ylabel("TAR（%）", fontsize=9.0, color=INK, labelpad=3)
panel_title(ax, "A  等效分辨率", "约 30→18 px 开始明显转折；低分辨率下检出也下降")
ax.text(23.6, 26, "转折区", fontsize=8.4, color=NOTE, weight="bold", ha="center", va="bottom")
ax.annotate("36.6 px\n96.7%", xy=(36.6, 96.732), xytext=(44.0, 64.0), fontsize=7.9, color=INK,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#7D9892", lw=0.8))
ax.annotate("24.4 px\n84.6%", xy=(24.4, 84.6405), xytext=(14.2, 55.0), fontsize=7.9, color=INK,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#7D9892", lw=0.8))
ax.legend(handles=[
    Line2D([0], [0], color=FP32, lw=1.9, marker="o", markersize=3.4),
    Line2D([0], [0], color=INT8, lw=1.5, ls=(0, (3.2, 2.0)), marker="s", markersize=3.0),
], labels=["FP32（主口径）", "INT8"], loc="lower right", frameon=True, facecolor="white",
    framealpha=0.95, edgecolor="#DCE7E3", fontsize=8.0, borderpad=0.32,
    labelspacing=0.22, handlelength=1.85)


# B — illumination
ax = axes[1]
labels = ["干净", "单独弱光\ne=5", "逆光叠加\ne=4, g=30%"]
vals_fp = [99.0196, 96.0784, 28.1046]
vals_it = [98.3660, 89.2157, 10.7843]
pos = [0.0, 1.0, 2.0]
bw = 0.33
ax.bar([p - bw / 2 for p in pos], vals_fp, width=bw, color=FP32, zorder=3, label="FP32")
ax.bar([p + bw / 2 for p in pos], vals_it, width=bw, color=INT8, zorder=3, label="INT8")
for x, v in zip(pos, vals_fp):
    ax.text(x - bw / 2, v + 2.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.7, color=FP32, weight="bold")
for x, v in zip(pos, vals_it):
    ax.text(x + bw / 2, v + 2.1, f"{v:.1f}", ha="center", va="bottom", fontsize=7.7, color=INT8, weight="bold")
ax.set_xticks(pos)
ax.set_xticklabels(labels, fontsize=8.15, color=INK)
ax.tick_params(axis="x", length=0, pad=5)
ax.set_xlim(-0.55, 2.55)
ax.set_ylabel("TAR（%）", fontsize=9.0, color=INK, labelpad=3)
panel_title(ax, "B  弱光／逆光", "单独弱光尚稳；叠加眩光更早失效，INT8 退化更快")


# C — motion blur (horizontal sweep)
ax = axes[2]
motion_ids = [("clean", 0), ("motion_L02_A00", 2), ("motion_L04_A00", 4), ("motion_L08_A00", 8),
              ("motion_L12_A00", 12), ("motion_L16_A00", 16), ("motion_L24_A00", 24), ("motion_L32_A00", 32)]
mv = [v for _, v in motion_ids]
fp = [val("fp32", ident, "tar") * 100 for ident, _ in motion_ids]
it = [val("int8", ident, "tar") * 100 for ident, _ in motion_ids]
ax.axvspan(12, 32.5, color="#FDEEDF", alpha=0.65, zorder=0, lw=0)
ax.plot(mv, fp, color=FP32, marker="o", ms=3.1, lw=1.9, zorder=4)
ax.plot(mv, it, color=INT8, marker="s", ms=2.8, lw=1.5, ls=(0, (3.2, 2.0)), zorder=4)
ax.set_xlim(-1.4, 33.4)
ax.set_xticks([0, 4, 8, 12, 16, 24, 32])
ax.set_xlabel("水平运动拖影长度（px）", fontsize=9.0, color=INK, labelpad=3)
ax.set_ylabel("TAR（%）", fontsize=9.0, color=INK, labelpad=3)
panel_title(ax, "C  运动模糊（水平）", "8 px 以内仍较稳；12 px 后快速下降，24 px 仅 16.0%")
ax.annotate("8 px\n98.4%", xy=(8, fp[3]), xytext=(1.5, 68.0), fontsize=7.9, color=INK,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#7D9892", lw=0.8))
ax.annotate("12 px\n88.6%", xy=(12, fp[4]), xytext=(14.6, 88.0), fontsize=7.9, color=INK,
            ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#7D9892", lw=0.8))
ax.text(22.1, 54.0, "快速\n下降区", fontsize=8.4, color="#9A4C0C", weight="bold", ha="center", va="center")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, transparent=True, dpi=300)
print("WROTE", OUT, OUT.stat().st_size)
