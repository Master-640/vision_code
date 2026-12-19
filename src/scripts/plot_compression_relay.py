"""Plot the descriptive compression-recognition-relay joint simulation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "compression_relay_20261219"
FIGS = ROOT / "figures"
NAME = "compression_relay_results_20261219"
COLORS = {"closed_set_top1": "#2563EB", "tar": "#0F766E", "far": "#C2410C"}
LABELS = {"closed_set_top1": "闭环 Top-1", "tar": "TAR", "far": "FAR"}
MARKERS = {"closed_set_top1": "o", "tar": "s", "far": "^"}


def ci_rates(row: dict, metric: str) -> tuple[float, float, float]:
    value = row[metric] * 100.0
    lo, hi = row[f"{metric}_wilson95"]
    return value, max(0.0, value - lo * 100.0), max(0.0, hi * 100.0 - value)


def main() -> None:
    result = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    summaries = {s["id"]: s for s in result["summary"]}
    jpeg_ids = ["jpeg_q95", "jpeg_q85", "jpeg_q70", "jpeg_q50", "jpeg_q35", "jpeg_q20", "jpeg_q10", "jpeg_q05"]
    quality_labels = ["Q95", "Q85", "Q70", "Q50", "Q35", "Q20", "Q10", "Q05"]
    x = list(range(len(jpeg_ids)))
    clean = summaries["clean"]
    png = summaries["png"]

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12.5, "axes.labelsize": 10.5, "legend.fontsize": 8.7,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
    })
    fig = plt.figure(figsize=(16.0, 9.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.07, 1.0], height_ratios=[1.0, 1.0],
                          left=0.064, right=0.978, top=0.825, bottom=0.165, hspace=0.39, wspace=0.20)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    fig.text(0.064, 0.958, "压缩—识别—中继联合仿真｜JPEG 质量、实际载荷与条件 BLE 时延",
             fontsize=19, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(0.064, 0.917,
             f"固定 610 张 LFW 查询（known 306／unknown 304）｜FP32 阈值 {result['protocol']['tau']} 冻结"
             f"｜clean 原图 Top-1 305/306、TAR 303/306、FAR 16/304；PNG 无损中继逐项一致",
             fontsize=10.6, color="#475569", ha="left", va="top")
    fig.text(0.064, 0.888,
             "每个点均为实际编码→HTTP 回环字节→解码→同一冻结识别链的结果；描述性曲线，不设通过线，不选推荐档",
             fontsize=10.0, color="#475569", ha="left", va="top")

    # A: recognition vs JPEG quality, with clean baseline.
    ax_a.set_title("A｜识别主指标随 JPEG 质量的变化", loc="left", fontweight="bold", pad=12)
    for metric in ("closed_set_top1", "tar", "far"):
        vals = [ci_rates(summaries[cid], metric) for cid in jpeg_ids]
        ax_a.errorbar(x, [v[0] for v in vals],
                      yerr=[[v[1] for v in vals], [v[2] for v in vals]],
                      color=COLORS[metric], marker=MARKERS[metric], ms=5.2, lw=2.0, capsize=2.6,
                      elinewidth=1.05, label=LABELS[metric])
        ax_a.axhline(clean[metric] * 100.0, color=COLORS[metric], ls=":", lw=1.05, alpha=0.88)
    ax_a.set_xticks(x, quality_labels)
    ax_a.set_xlim(-0.35, len(x) - 0.65)
    ax_a.set_ylim(0, 104)
    ax_a.set_xlabel("JPEG 质量档（高 → 低；Q 为 OpenCV IMWRITE_JPEG_QUALITY）")
    ax_a.set_ylabel("识别率（%）")
    ax_a.grid(alpha=0.16, lw=0.7)
    ax_a.legend(loc="center left", bbox_to_anchor=(0.02, 0.46), frameon=True, facecolor="white",
                edgecolor="#CBD5E1", framealpha=0.95, ncol=3, columnspacing=1.2, handlelength=2.0)
    # Direct labels only on endpoints (values available in summary.csv).
    for metric in ("closed_set_top1", "tar", "far"):
        y_last = summaries[jpeg_ids[-1]][metric] * 100.0
        ax_a.annotate(f"{y_last:.1f}%", (x[-1], y_last), xytext=(8, 0), textcoords="offset points",
                      color=COLORS[metric], fontsize=8.6, fontweight="bold", va="center")

    # B: payload cost and BLE conditional transaction time.
    ax_b.set_title("B｜每条实际载荷大小与 A2 条件 BLE 事务时延", loc="left", fontweight="bold", pad=11)
    bytes_med = [summaries[cid]["payload_bytes_median"] / 1000.0 for cid in jpeg_ids]
    bytes_lo = [summaries[cid]["payload_bytes_p05"] / 1000.0 for cid in jpeg_ids]
    bytes_hi = [summaries[cid]["payload_bytes_p95"] / 1000.0 for cid in jpeg_ids]
    ax_b.fill_between(x, bytes_lo, bytes_hi, color="#0284C7", alpha=0.14, label="实际字节 P05–P95")
    ax_b.plot(x, bytes_med, color="#0369A1", marker="o", ms=5.0, lw=2.0, label="实际字节中位")
    png_kb = png["payload_bytes_median"] / 1000.0
    ax_b.axhline(png_kb, color="#A16207", ls="--", lw=1.25, label=f"PNG 无损中位 {png_kb:.1f} kB")
    ax_b.set_yscale("log")
    ax_b.set_xticks(x, quality_labels)
    ax_b.set_xlim(-0.35, len(x) - 0.65)
    ax_b.set_ylim(1.5, max(130.0, png_kb * 1.45))
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_ylabel("实际载荷（kB／条，log）")
    ax_b.set_xlabel("JPEG 质量档")
    ax_b.grid(alpha=0.16, lw=0.7)
    ax_b.legend(loc="upper right", frameon=False, ncol=1, handlelength=1.8)
    for i in (0, len(jpeg_ids) - 1):
        ax_b.annotate(f"{bytes_med[i]:.1f} kB", (x[i], bytes_med[i]), xytext=(0, -17),
                      textcoords="offset points", ha="center", fontsize=8.4, color="#075985")

    # C: recognition versus conditional link cost; annotate the quality order.
    ax_c.set_title("C｜联合权衡：识别指标 vs BLE 条件事务中位时延", loc="left", fontweight="bold", pad=11)
    ble_ms = [summaries[cid]["ble_duration_ms_median"] for cid in jpeg_ids]
    for metric in ("closed_set_top1", "tar"):
        vals = [summaries[cid][metric] * 100.0 for cid in jpeg_ids]
        ax_c.plot(ble_ms, vals, color=COLORS[metric], marker=MARKERS[metric], ms=5.2, lw=2.0,
                  label=LABELS[metric], alpha=0.95)
    png_ble = png["ble_duration_ms_median"]
    ax_c.scatter([png_ble, png_ble], [png["closed_set_top1"] * 100.0, png["tar"] * 100.0],
                 marker="D", s=42, facecolors="white", edgecolors=["#2563EB", "#0F766E"],
                 linewidths=1.5, zorder=5)
    ax_c.annotate("PNG", (png_ble, png["closed_set_top1"] * 100.0), xytext=(-2, 9), textcoords="offset points",
                  ha="right", fontsize=8.6, color="#A16207")
    for i in (0, 3, 6, 7):
        ax_c.annotate(quality_labels[i], (ble_ms[i], summaries[jpeg_ids[i]]["closed_set_top1"] * 100.0),
                      xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color="#334155")
    ax_c.set_xscale("log")
    ax_c.set_xlim(min(ble_ms) * 0.82, png_ble * 1.20)
    ax_c.set_ylim(0, 108)
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_c.set_xlabel("BLE 条件事务中位时延（ms，log）")
    ax_c.set_ylabel("识别率（%）")
    ax_c.grid(alpha=0.16, lw=0.7)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.95, ncol=2, handlelength=2.0)

    fig.text(0.064, 0.090,
             "BLE：单帧、2M_DLE251、CI=15 ms、每事件 cap=6、p=0；使用每条实际载荷字节数代入 A2 事务模型，"
             "不是手机或射频测量。HTTP 为本机回环，只证明逐字节往返。",
             fontsize=9.3, color="#475569", ha="left")
    fig.text(0.064, 0.054,
             "边界：LFW 250×250 已裁剪 8-bit 查询图的再编码仿真；不是眼镜摄像头／ISP／真实手机；"
             "FAR 越低越好，区间重叠或跨 0 不作通过判定。",
             fontsize=9.3, color="#475569", ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"{NAME}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote", FIGS / f"{NAME}.png")


if __name__ == "__main__":
    main()
