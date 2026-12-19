"""Plot the descriptive P1 imaging-stress curves from saved results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "imaging_p1_20261219"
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
COLORS = {"closed_set_top1": "#2563EB", "tar": "#0F766E", "far": "#C2410C"}
LABELS = {"closed_set_top1": "闭环 Top-1（%）", "tar": "TAR（%）", "far": "FAR（%）"}


def rate_ci(row: dict, metric: str) -> tuple[float, float, float]:
    value = row[metric] * 100.0
    lo, hi = row[f"{metric}_wilson95"]
    return value, max(0.0, value - lo * 100.0), max(0.0, hi * 100.0 - value)


def get(summaries: dict, cid: str) -> dict:
    return summaries[cid]


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    for model in ("fp32", "int8"):
        summaries = {s["id"]: s for s in results["summary"] if s["model"] == model}
        clean = summaries["clean"]
        clean_h = float(np.median([q["clean_bbox_h"] for q in manifest["queries"]]))
        fig, axes = plt.subplots(3, 4, figsize=(18.6, 10.4))
        fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.095, hspace=0.25, wspace=0.16)
        fig.text(0.055, 0.955, "P1 成像退化数据：等效人脸／分辨率、弱光／逆光、运动模糊",
                 fontsize=17.5, fontweight="bold", color="#0F172A", ha="left", va="top")
        fig.text(0.055, 0.916,
                 f"固定留出 610 张查询（known 306／unknown 304）｜{model.upper()} 阈值 {0.275 if model == 'fp32' else 0.305} 冻结"
                 "｜描述性曲线、不设性能通过线；检不出计失败",
                 fontsize=10.5, color="#475569", ha="left", va="top")

        # Column 1: resolution (clean anchor + 9 lower scales).
        xs = [clean_h] + [get(summaries, c["id"])["nominal_target_face_h_median"]
                          for c in manifest["conditions"] if c["group"] == "resolution"]
        ids = ["clean"] + [c["id"] for c in manifest["conditions"] if c["group"] == "resolution"]
        order = np.argsort(xs)
        for row, metric in enumerate(("closed_set_top1", "tar", "far")):
            ax = axes[row, 0]
            vals = [rate_ci(get(summaries, cid), metric) for cid in ids]
            y = np.array([v[0] for v in vals])[order]
            ylo = np.array([v[1] for v in vals])[order]
            yhi = np.array([v[2] for v in vals])[order]
            x = np.array(xs)[order]
            ax.errorbar(x, y, yerr=np.vstack([ylo, yhi]), fmt="o-", color=COLORS[metric],
                        lw=1.9, ms=4.6, capsize=2.3, elinewidth=0.9)
            ax.set_xscale("log")
            ax.set_xticks([12.2, 18.3, 24.4, 36.6, 61.0, 97.6, 121.95])
            ax.set_xticklabels(["12", "18", "24", "37", "61", "98", "122"])
            ax.minorticks_off()
            ax.set_xlabel("等效人脸框高（px；干净框高×s）" if row == 2 else "")
            ax.set_ylabel(LABELS[metric])
            ax.set_title("A  分辨率：s=100%→10%" if row == 0 else "", loc="left", fontweight="bold")
            ax.grid(alpha=0.17, lw=0.7)
            if row == 0:
                ax.set_ylim(0, 104)
            elif row == 1:
                ax.set_ylim(0, 104)
            else:
                ax.set_ylim(0, max(12, max(y + yhi) * 1.2))

        # Column 2: low-light at fixed exposure (e=0 includes sensor noise; clean dotted).
        lows = [c for c in manifest["conditions"] if c["group"] == "lowlight"]
        x = np.array([c["params"]["stops"] for c in lows])
        for row, metric in enumerate(("closed_set_top1", "tar", "far")):
            ax = axes[row, 1]
            vals = [rate_ci(get(summaries, c["id"]), metric) for c in lows]
            y = np.array([v[0] for v in vals])
            ylo = np.array([v[1] for v in vals])
            yhi = np.array([v[2] for v in vals])
            cv, clo, chi = rate_ci(clean, metric)
            ax.axhline(cv, color="#64748B", ls=":", lw=1.15, label="clean 原图")
            ax.errorbar(x, y, yerr=np.vstack([ylo, yhi]), fmt="o-", color=COLORS[metric],
                        lw=1.9, ms=4.6, capsize=2.3, elinewidth=0.9)
            ax.set_xlabel("固定曝光欠曝 e（档）" if row == 2 else "")
            ax.set_title("B1  弱光：泊松＋读出噪声" if row == 0 else "", loc="left", fontweight="bold")
            ax.grid(alpha=0.17, lw=0.7)
            ax.set_xticks(x)
            if row in (0, 1):
                ax.set_ylim(0, 104)
            else:
                ax.set_ylim(0, max(12, max(y + yhi) * 1.2))
            if row == 0:
                ax.legend(loc="lower left", frameon=False)

        # Column 3: backlight grid, one line per deficit, x = glare percent.
        backs = [c for c in manifest["conditions"] if c["group"] == "backlight"]
        deficits = sorted({c["params"]["deficit_stops"] for c in backs})
        cmap = plt.get_cmap("YlOrBr")
        colors = [cmap(v) for v in np.linspace(0.38, 0.90, len(deficits))]
        for row, metric in enumerate(("closed_set_top1", "tar", "far")):
            ax = axes[row, 2]
            cv, _, _ = rate_ci(clean, metric)
            ax.axhline(cv, color="#64748B", ls=":", lw=1.15)
            for color, deficit in zip(colors, deficits):
                rows = sorted([c for c in backs if c["params"]["deficit_stops"] == deficit],
                              key=lambda c: c["params"]["glare"])
                xx = [c["params"]["glare"] * 100 for c in rows]
                vals = [rate_ci(get(summaries, c["id"]), metric) for c in rows]
                y = [v[0] for v in vals]
                ylo = [v[1] for v in vals]
                yhi = [v[2] for v in vals]
                ax.errorbar(xx, y, yerr=np.vstack([ylo, yhi]), fmt="o-", color=color, lw=1.6,
                            ms=4.2, capsize=2.0, elinewidth=0.8, label=f"欠曝 {deficit} 档")
            ax.set_xticks([10, 20, 30])
            ax.set_xlabel("眩光渗入比例 g（%）" if row == 2 else "")
            ax.set_title("B2  逆光：欠曝×右上眩光梯度" if row == 0 else "", loc="left", fontweight="bold")
            ax.grid(alpha=0.17, lw=0.7)
            if row in (0, 1):
                ax.set_ylim(0, 104)
            else:
                ax.set_ylim(0, 30)
            if row == 0:
                ax.legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.6)

        # Column 4: motion blur. Full horizontal curve; probes for 45/90 degrees.
        motion = [c for c in manifest["conditions"] if c["group"] == "motion"]
        horizontal = [c for c in motion if c["params"]["angle_deg"] == 0.0]
        for row, metric in enumerate(("closed_set_top1", "tar", "far")):
            ax = axes[row, 3]
            cv, _, _ = rate_ci(clean, metric)
            ax.axhline(cv, color="#64748B", ls=":", lw=1.15, label="clean 原图")
            ids0 = ["clean"] + [c["id"] for c in horizontal]
            x0 = [0] + [c["params"]["length"] for c in horizontal]
            vals = [rate_ci(get(summaries, cid), metric) for cid in ids0]
            ax.errorbar(x0, [v[0] for v in vals], yerr=np.vstack([[v[1] for v in vals], [v[2] for v in vals]]),
                        fmt="o-", color=COLORS[metric], lw=1.9, ms=4.6, capsize=2.3, elinewidth=0.9,
                        label="水平 0°")
            for angle, marker, color, label in ((45, "^", "#7C3AED", "斜向 45°"), (90, "s", "#0F766E", "竖向 90°")):
                subset = sorted([c for c in motion if c["params"]["angle_deg"] == float(angle)],
                                key=lambda c: c["params"]["length"])
                xx = [c["params"]["length"] for c in subset]
                vv = [rate_ci(get(summaries, c["id"]), metric) for c in subset]
                ax.errorbar(xx, [v[0] for v in vv], yerr=np.vstack([[v[1] for v in vv], [v[2] for v in vv]]),
                            fmt=marker + "--", color=color, lw=1.15, ms=4.5, capsize=2.0, elinewidth=0.8, label=label)
            ax.set_xlabel("拖影全宽 L（像素）" if row == 2 else "")
            ax.set_title("C  运动模糊：线性匀速 PSF" if row == 0 else "", loc="left", fontweight="bold")
            ax.grid(alpha=0.17, lw=0.7)
            ax.set_xticks([0, 2, 4, 8, 12, 16, 24, 32])
            if row in (0, 1):
                ax.set_ylim(0, 104)
            else:
                ax.set_ylim(0, 30)
            if row == 0:
                ax.legend(loc="lower left", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.5)

        fig.text(0.055, 0.020,
                 "点＝计数率，误差棒＝Wilson 95% CI；每档 n=306 known／304 unknown，缺失检出保留在分母。"
                 "LFW 250×250 数字退化，不是相机或米制距离实测；不设通过线。",
                 fontsize=9.5, color="#475569", ha="left")
        suffix = "" if model == "fp32" else "_int8"
        name = f"imaging_p1_results_20261219{suffix}"
        for ext in ("png", "pdf", "svg"):
            fig.savefig(FIGS / f"{name}.{ext}", dpi=200 if ext == "png" else None)
        plt.close(fig)
        print("wrote", name)

    # Compact image montage from actual stored stores; displayed small images are interpolated only by the viewer.
    chosen = [next(q["source"] for q in manifest["queries"] if q["role"] == "known"),
              next(q["source"] for q in manifest["queries"] if q["role"] == "unknown")]
    cols = [("clean", "clean"), ("res_s010", "分辨率 10%"), ("light_e5", "弱光 e=5档"),
            ("backlight_e4_g30", "逆光 e=4, g=30%"), ("motion_L32_A00", "运动 L=32 px")]
    fig, axes = plt.subplots(2, len(cols), figsize=(15.2, 6.3))
    fig.subplots_adjust(left=0.04, right=0.985, top=0.80, bottom=0.055, wspace=0.07, hspace=0.18)
    fig.suptitle("P1 三套退化数据样例（真实留出查询图；仅展示，不做样本选择）", fontsize=17, fontweight="bold", y=0.97)
    for ri, source in enumerate(chosen):
        for ci, (cid, lab) in enumerate(cols):
            ax = axes[ri, ci]
            z = np.load(OUT / "data" / f"{cid}.npz", allow_pickle=False)
            qi = [q["source"] for q in manifest["queries"]].index(source)
            im = z["images"][qi][:, :, ::-1]
            ax.imshow(im, interpolation="nearest", vmin=0, vmax=255)
            ax.set_axis_off()
            if ri == 0:
                ax.set_title(lab, fontsize=11.5)
            if ci == 0:
                ax.text(-0.08, 0.5, "known" if ri == 0 else "unknown", transform=ax.transAxes,
                        rotation=90, ha="center", va="center", fontsize=11, color="#334155")
            if cid == "res_s010":
                ax.text(0.03, 0.04, "25×25 原像素", transform=ax.transAxes, color="white", fontsize=8.5,
                        bbox={"facecolor": "black", "alpha": 0.55, "pad": 2})
    fig.text(0.5, 0.89, "网格是条件示例，不是主结果；每条件完整 n=610，全部由预注册生成器从原始 250×250 解码图产生",
             ha="center", fontsize=10, color="#475569")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"imaging_p1_examples_20261219.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote imaging_p1_examples_20261219")


if __name__ == "__main__":
    main()
