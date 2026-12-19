"""Plot the frozen A2-2 CR2032 pulse, direct-supply and buffer results."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
import hardware_a2_coin_cell_simulation as coin  # noqa: E402

OUT = ROOT / "outputs" / "hardware_a2_coin_cell_20261218"
FIGS = ROOT / "figures"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.labelsize": 9.6, "legend.fontsize": 8.0,
    "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
})
INK, MUTED, ORANGE, TEAL, BLUE, RED = "#0F172A", "#475569", "#C2410C", "#0E7490", "#2563EB", "#B91C1C"


def rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    curve = rows("digitized_cr2032_curves.csv")
    q = np.array([float(r["q_mah"]) for r in curve])
    ocv = np.array([float(r["ocv_v"]) for r in curve])
    ir = np.array([float(r["ir_ohm"]) for r in curve])
    ccv = np.array([float(r["ccv_reported_v"]) for r in curve])
    ccv_pred = np.array([float(r["ccv_predicted_75ohm_v"]) for r in curve])
    envelope = rows("direct_envelope.csv")
    eq = np.array([float(r["q_mah"]) for r in envelope])
    pmax = np.array([float(r["pmax_nominal_mw"]) for r in envelope])
    pmax_lo = np.array([float(r["pmax_lower_band_mw"]) for r in envelope])
    pmax_hi = np.array([float(r["pmax_upper_band_mw"]) for r in envelope])
    pulse = rows("pulse_buffer_requirements.csv")
    sessions = rows("offload_session_grid.csv")
    trace = rows("buffer_trace_high_p95_30permin_eta08.csv")

    fig, axes = plt.subplots(3, 2, figsize=(16.0, 15.8))
    fig.patch.set_facecolor("#FBFCFE")
    fig.subplots_adjust(left=0.06, right=0.955, top=0.875, bottom=0.07, hspace=0.49, wspace=0.25)
    fig.text(0.06, 0.963, "GlassID 硬件 A2-2｜CR2032 脉冲供电与储能缓冲约束仿真（10 min 窗口）",
             fontsize=17, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.06, 0.934,
             "Energizer 典型手册曲线数字化 + 准静态串阻模型；条件边界，不是电芯实测、电化学模型或 1 W 供电验证",
             fontsize=10, color=MUTED, ha="left", va="top")

    # A: digitized input and consistency cross-check.
    ax = axes[0, 0]
    ax.set_facecolor("white")
    ax.plot(q, ocv, color=INK, lw=2.2, label="OCV（黑线）")
    ax.plot(q, ccv, color=BLUE, lw=2.0, label="图上 CCV（蓝线）")
    ax.plot(q, ccv_pred, color=ORANGE, lw=1.25, ls="--", label="OCV·75/(75+R) 预测")
    ax.set_xlim(0, 205); ax.set_ylim(1.55, 3.25)
    ax.set_xlabel("累计放出的容量 $q$（mAh）")
    ax.set_ylabel("电压（V）")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    ax2.plot(q, ir, color=TEAL, lw=1.8, label="IR（青线，右轴）")
    ax2.set_ylim(0, 65); ax2.set_ylabel("内阻（Ω）", color=TEAL); ax2.tick_params(axis="y", colors=TEAL)
    ax.set_title("A  手册第4页三条曲线数字化：电阻负载预测与 CCV 对得上", loc="left", fontweight="bold", pad=10)
    lines1, lab1 = ax.get_legend_handles_labels(); lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="lower left", frameon=False, ncol=2)
    ax.grid(True, alpha=0.14)

    # B: state-dependent direct power envelope.
    ax = axes[0, 1]; ax.set_facecolor("white")
    ax.fill_between(eq, pmax_lo, pmax_hi, color=ORANGE, alpha=0.20, linewidth=0, label="±1 px 误差带")
    ax.plot(eq, pmax, color=ORANGE, lw=2.3, label="$P_{\\max}(q)$ 标称")
    ax.set_yscale("log"); ax.set_xlim(0, 205); ax.set_ylim(18, 400)
    for p, name, col in ((182, "12 MP 182 mW", RED), (46, "Full HD 46 mW", TEAL)):
        ax.axhline(p, color=col, ls="--", lw=1.25)
        ax.text(203, p * 1.08, name, ha="right", va="bottom", fontsize=8.1, color=col)
    ax.set_xlabel("已放出容量 $q$（mAh，沿手册曲线）")
    ax.set_ylabel("端电压 $\\geq2.0$ V 时允许的恒功率（mW，对数轴）")
    ax.set_title("B  放电初始 OCV 低谷先压低可直供功率，之后随 IR 上升继续下降", loc="left", fontweight="bold", pad=10)
    ax.grid(True, which="both", alpha=0.14); ax.legend(loc="lower left", frameon=False)
    ax.text(0.47, 0.95, "新鲜 q=0：225.2 mW\n（A 轨以 3.0 V、10 Ω 得 200 mW）\n1 W 压力：新鲜也无实数解",
            transform=ax.transAxes, va="top", fontsize=8.0, color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2})

    # C: direct 600 s voltage trajectories for the 182 mW continuous stress.
    ax = axes[1, 0]; ax.set_facecolor("white")
    raw_curves, filled_curves = coin.extract_curves(coin.RENDER)
    resampled, _ = coin.resample_curves(raw_curves, filled_curves)
    getter = coin.make_curve_getter(resampled)
    for band, col, style, label in (("lower", "#FCA5A5", "--", "低性能带"), ("nominal", ORANGE, "-", "标称"), ("upper", TEAL, "--", "高性能带")):
        got, tr = coin.simulate_constant_600(182.0, getter, band, want_trace=True)
        t = [x["time_s"] for x in tr]; v = [x["v_terminal_v"] for x in tr]
        ax.plot(np.array(t) / 60.0, v, ls=style, lw=1.9 if band == "nominal" else 1.3, color=col, label=f"{label}：{got['time_to_stop_s']:.1f} s")
    ax.axhline(2.0, color=RED, lw=1.2, ls=":")
    ax.text(0.05, 2.02, "2.0 V 截止", color=RED, fontsize=8.1, va="bottom")
    ax.set_xlim(0, 3.25); ax.set_ylim(1.94, 2.62)
    ax.set_xlabel("连续带 182 mW 的时间（min）")
    ax.set_ylabel("端电压（V）")
    ax.set_title("C  连续 12 MP 采集功率 182 mW：约 2.9 min 后先破 2.0 V，走不满 10 min", loc="left", fontweight="bold", pad=10)
    ax.grid(True, alpha=0.14); ax.legend(loc="upper right", frameon=False)

    # D: single-pulse ideal-buffer capacitance, illustrative 3.3->3.0 rail.
    ax = axes[1, 1]; ax.set_facecolor("white")
    labels = ["FHD 1帧\n46 mW·33.3ms", "12MP 1帧\n182 mW·33.3ms", "1W 压力\n10 ms", "1W 压力\n100 ms", "1W 压力\n1 s"]
    vals = [float(r["capacitance_mF_3v3_to_3v0"]) for r in pulse]
    colors = [TEAL, TEAL, "#F59E0B", "#EA580C", RED]
    bars = ax.bar(range(5), vals, color=colors, width=0.62)
    ax.set_yscale("log"); ax.set_ylim(0.7, 4500)
    for b, v, r in zip(bars, vals, pulse):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.17, f"{v:.2f} mF\n{float(r['load_energy_mj']):.2f} mJ", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(range(5), labels); ax.tick_params(axis="x", labelsize=7.7)
    ax.set_ylabel("理想电容 $C$（mF，对数轴）")
    ax.set_title("D  单脉冲缓冲门槛：$\\eta=1$、理想电容、参考窗口 3.3→3.0 V", loc="left", fontweight="bold", pad=10)
    ax.grid(True, axis="y", which="both", alpha=0.14)
    ax.text(0.04, 0.97, "仅示意的允许轨压窗，不是本项目选定轨压；未计 ESR、漏电、纹波\n1 W 是 AR1-class 压力参照，不是 AR1 实测任务功率或时长",
            transform=ax.transAxes, va="top", fontsize=7.8, color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})

    # E: slow battery power for the 10-minute phone-offload sessions.
    ax = axes[2, 0]; ax.set_facecolor("white")
    rates = [1, 6, 30, 60]
    for case, ls, base_col in (("low", "--", BLUE), ("high", "-", ORANGE)):
        for eta, alpha in ((1.0, 0.50), (0.8, 0.75), (0.6, 1.0)):
            sel = sorted([r for r in sessions if r["event_case"] == case and r["workload"] == "p95" and float(r["eta"]) == eta],
                         key=lambda r: int(r["events_per_min"]))
            y = [float(r["battery_power_mw"]) for r in sel]
            ax.plot(rates, y, ls=ls, marker="o", ms=3.2, lw=1.7, color=base_col, alpha=alpha, label=f"{case} p95, η={eta:g}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(rates, [str(x) for x in rates]); ax.set_xlim(0.85, 78)
    ax.set_ylim(0.05, 180)
    ax.set_xlabel("按需事件频率（次/min）")
    ax.set_ylabel("电池连续慢供功率（mW，对数轴）")
    ax.set_title("E  10 min 中继会话：48/48 条件通过，最重工况电池只需 78.6 mW 慢供", loc="left", fontweight="bold", pad=10)
    ax.grid(True, which="both", alpha=0.13)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.2, columnspacing=0.8, handlelength=2.0)

    # F: buffer energy sawtooth for a representative high-p95 session.
    ax = axes[2, 1]; ax.set_facecolor("white")
    t = np.array([float(r["time_s"]) for r in trace[:300]])
    be = np.array([float(r["buffer_energy_mJ"]) for r in trace[:300]])
    ax.plot(t, be, color=TEAL, lw=1.7)
    ax.fill_between(t, 0, be, color=TEAL, alpha=0.12)
    ax.set_xlim(0, 29.9); ax.set_ylim(0, 65)
    ax.set_xlabel("时间（s，展示前 30 s；完整轨迹 600 s）")
    ax.set_ylabel("缓冲可用能量（mJ）")
    ax.set_title("F  缓冲能量轨迹：事件后归零，下一次事件前被电池慢充补满", loc="left", fontweight="bold", pad=10)
    ax.axhline(47.17, color=ORANGE, ls="--", lw=1.1)
    ax.text(29.7, 47.17 * 1.025, "一次高事件 P95 需 47.17 mJ", ha="right", va="bottom", fontsize=8.0, color=ORANGE)
    ax.grid(True, alpha=0.14)
    ax.text(0.035, 0.975, "高事件、P95、30 次/min、η=0.8\n缓冲容量门槛 $B_{\\min}=47.17$ mJ；电池慢供 29.48 mW\n理想能量级模型，非电路/ESR/纹波仿真",
            transform=ax.transAxes, va="top", fontsize=8.0, color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})

    fig.text(0.06, 0.019,
             "全部读数是 Energizer 典型曲线与显式假设的参数结果。图形未单独标注脉冲曲线温度；q>205 mAh 不外推；182 mW/1 W 的电池端为超出手册约30 mA范围的参数门槛。\n"
             "不能写成「CR2032 驱动的眼镜实测稳跑10min」或「AR1 实测功耗/时延」。可写成条件性通过/失败及需要实测的输入。",
             fontsize=8.2, color=MUTED, ha="left", va="bottom")
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"hardware_a2_coin_cell_20261218.{ext}", dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
