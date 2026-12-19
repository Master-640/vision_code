"""Plot the preregistered A-track hardware power/endurance constraint model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_power_simulation_20261218"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
})

CR2032 = "#C2410C"
CR2450 = "#0E7490"
INK = "#0F172A"
MUTED = "#475569"
BG = "#FBFCFE"


def _read_csv(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    envelope = _read_csv("events_envelope.csv")
    head = results["headline"]
    colors = {"CR2032": CR2032, "CR2450": CR2450}

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2))
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.058, right=0.982, top=0.855, bottom=0.095,
                        hspace=0.37, wspace=0.25)
    fig.text(
        0.058, 0.957,
        "GlassID 硬件 A 轨｜纽扣电池按需唤醒的功耗—续航约束仿真",
        fontsize=17, fontweight="bold", color=INK, ha="left", va="top",
    )
    fig.text(
        0.058, 0.916,
        "典型容量、21°C、理想转换下的条件包络；不是硬件实测，也不能据此宣称实物续航达标",
        fontsize=10, color=MUTED, ha="left", va="top",
    )

    # A: average power ceilings.
    ax = axes[0, 0]
    ax.set_facecolor("white")
    names = ["CR2032\n1000 h", "CR2450\n1000 h", "CR2032\n24 h", "CR2450\n24 h"]
    keys = [("CR2032", "1000"), ("CR2450", "1000"), ("CR2032", "24"), ("CR2450", "24")]
    vals = [head["average_power_budget_mw"][b][t] for b, t in keys]
    bar_colors = [colors[b] for b, _ in keys]
    bars = ax.bar(range(4), vals, color=bar_colors, width=0.62, alpha=0.9)
    bars[0].set_alpha(0.67)
    bars[1].set_alpha(0.67)
    ax.set_yscale("log")
    ax.set_ylim(0.45, 130)
    ax.set_xticks(range(4), names)
    ax.set_ylabel("允许平均功率 $\\bar P_B$（mW，对数轴）")
    ax.set_title("A  1000 h 的平均功率天花板远低于 24 h 口径", loc="left",
                 fontweight="bold", pad=11)
    ax.axhline(2.0, color="#B91C1C", ls="--", lw=1.2, zorder=0)
    ax.text(3.36, 2.25, "2 mW 常开唤醒参照上界", color="#991B1B", fontsize=8.2,
            ha="right", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.5})
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.14, f"{value:.3f}",
                ha="center", va="bottom", fontsize=9.2, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.6})
    ax.grid(True, axis="y", which="both", alpha=0.14, linewidth=0.6)
    ax.text(
        0.035, 0.955,
        "$\\phi=1.0$：典型容量全部可用时的乐观上界\n"
        "$\\phi=0.6$：预算降为 0.423 / 1.116 mW（1000 h）",
        transform=ax.transAxes, fontsize=8.2, color=MUTED, va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5},
    )

    # B: manual on-demand offload envelope versus idle power (1000 h, phi=1).
    ax = axes[0, 1]
    ax.set_facecolor("white")
    budgets = {"CR2032": 0.705, "CR2450": 1.86}
    for battery in ("CR2032", "CR2450"):
        rows = [r for r in envelope if r["battery"] == battery
                and r["target_hours"] == "1000" and r["phi"] == "1.0"]
        by_idle: dict[float, dict[str, int]] = {}
        for row in rows:
            by_idle.setdefault(float(row["idle_mw"]), {})[row["event_case"]] = int(
                row["max_events_per_day"]
            )
        feasible = sorted(
            (idle, values) for idle, values in by_idle.items()
            if values["offload_min"] > 0 and values["offload_max"] > 0
        )
        x = np.asarray([v[0] for v in feasible])
        low = np.asarray([v[1]["offload_min"] for v in feasible])
        high = np.asarray([v[1]["offload_max"] for v in feasible])
        ax.fill_between(x, high, low, color=colors[battery], alpha=0.17, linewidth=0)
        ax.plot(x, low, "-o", ms=3.2, lw=1.8, color=colors[battery],
                label=f"{battery} 中继事件包络")
        ax.plot(x, high, "--", lw=1.4, color=colors[battery], alpha=0.95)
        ax.axvline(budgets[battery], color=colors[battery], ls=":", lw=1.2, alpha=0.75)
        ax.text(budgets[battery] + 0.025, 0.16,
                f"{battery} 预算 {budgets[battery]:g} mW",
                rotation=90, ha="left", va="bottom", color=colors[battery], fontsize=8.2,
                transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlim(-0.04, 1.96)
    ax.set_ylim(100, 100000)
    ax.set_xlabel("剩余平均待机功耗 $P_{\\mathrm{idle}}$（mW）")
    ax.set_ylabel("最多事件数（次/日，对数轴）")
    ax.set_title("B  手机中继：待机功耗决定还剩多少事件空间", loc="left",
                 fontweight="bold", pad=11)
    for y_ref in (100, 1000):
        ax.axhline(y_ref, color="#64748B", ls=":", lw=0.8, alpha=0.65, zorder=0)
    ax.grid(True, which="major", alpha=0.13, linewidth=0.6)
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.035, 0.055,
        "阴影：单帧低功耗 → 两帧低压缩 → 两帧原始 RGB 的 $4.39$–$46.54$ mJ 中继事件能量\n"
        "人工触发；不计屏幕、音频、连接建立与手机/云能耗",
        transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5},
    )

    # C: generic event-energy break-even.
    ax = axes[1, 0]
    ax.set_facecolor("white")
    energies = np.logspace(np.log10(4.0), np.log10(10000.0), 400)
    for battery in ("CR2032", "CR2450"):
        budget_day_mj = head["average_power_budget_mw"][battery]["1000"] * 86400.0
        ns = budget_day_mj / energies
        ax.plot(energies, ns, lw=2.0, color=colors[battery], label=battery)
    e_min = head["offload_event_energy_mj"]["min"]
    e_max = head["offload_event_energy_mj"]["max"]
    ax.axvspan(e_min, e_max, color="#2563EB", alpha=0.18, label="手机中继：采集 + BLE")
    for y_ref in (100, 1000):
        ax.axhline(y_ref, color="#64748B", ls=":", lw=0.9, alpha=0.7, zorder=0)
        ax.text(4.25, y_ref * 1.12, f"{y_ref} 次/日", fontsize=7.8, color=MUTED,
                ha="left", va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.4})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4, 10000)
    ax.set_ylim(1, 100000)
    ax.set_xlabel("单次事件能量 $E_{\\mathrm{evt}}$（mJ，对数轴）")
    ax.set_ylabel("最多事件数（次/日，对数轴）")
    ax.set_title("C  片上推理还要从同一事件能量盈亏里扣计算", loc="left",
                 fontweight="bold", pad=11)
    ax.grid(True, which="both", alpha=0.13, linewidth=0.6)
    ax.legend(loc="upper right", frameon=False)
    ax.annotate("中继包络", xy=(18, head["average_power_budget_mw"]["CR2450"]["1000"] * 86400 / 18),
                xytext=(80, 60000), fontsize=8.2, color="#1D4ED8",
                arrowprops={"arrowstyle": "-|>", "color": "#1D4ED8", "lw": 1})
    ax.text(
        0.035, 0.06,
        "1000 h，$\\phi=1.0$，待机为零的上界；$N_{\\max}=\\bar P_B\\cdot86400/E_{\\mathrm{evt}}$\n"
        "中继包络不含 AR1 片上识别计算，后者没有公开实测值",
        transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5},
    )

    # D: fresh CR2032 constant-power terminal voltage screen.
    ax = axes[1, 1]
    ax.set_facecolor("white")
    voc = 3.0
    r = 10.0
    p_mw = np.logspace(np.log10(5.0), np.log10(225.0), 500)
    disc = voc**2 - 4.0 * (p_mw / 1000.0) * r
    ok = disc >= 0
    voltage = (voc + np.sqrt(np.clip(disc, 0, None))) / 2.0
    feasible = ok & (voltage >= 2.0)
    ax.plot(p_mw[feasible], voltage[feasible], color=INK, lw=2.2)
    borderline = ok & (voltage < 2.0)
    ax.plot(p_mw[borderline], voltage[borderline], color="#B91C1C", lw=2.0, ls="--")
    ax.axhline(2.0, color="#B91C1C", ls=":", lw=1.1)
    ax.axvline(200.0, color="#B91C1C", ls=":", lw=1.1)
    ax.fill_between([5.0, 200.0], 2.0, 3.02, color="#DCFCE7", alpha=0.5, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(5, 1200)
    ax.set_ylim(1.0, 3.08)
    ax.set_xlabel("恒功率负载（mW，对数轴）")
    ax.set_ylabel("电池端电压 $V_{\\mathrm{term}}$（V）")
    ax.set_title("D  峰值筛查：1 W 平台不能由新鲜 CR2032 直接供电", loc="left",
                 fontweight="bold", pad=11)
    for power in (10.0, 20.0):
        v_i = (voc + np.sqrt(voc**2 - 4.0 * (power / 1000.0) * r)) / 2.0
        ax.plot([power], [v_i], "o", color="#7C3AED", ms=4.5, zorder=4)
    v_mid = (voc + np.sqrt(voc**2 - 4.0 * (15.0 / 1000.0) * r)) / 2.0
    ax.annotate("BLE 10–20 mW", (15.0, v_mid), xytext=(6.3, 2.67), textcoords="data",
                fontsize=8.2, color=INK, ha="left", va="center",
                arrowprops={"arrowstyle": "-|>", "color": "#6D28D9", "lw": 0.8})
    for power, label, text_xy in [
        (46.0, "FHD RGB 46 mW", (56.0, 2.58)),
        (182.0, "12MP RGB 182 mW", (103.0, 2.34)),
    ]:
        v_i = (voc + np.sqrt(voc**2 - 4.0 * (power / 1000.0) * r)) / 2.0
        ax.plot([power], [v_i], "o", color=colors["CR2032"], ms=5.0, zorder=4)
        ax.annotate(label, (power, v_i), xytext=text_xy, textcoords="data",
                    fontsize=8.2, color=INK, ha="left", va="center",
                    arrowprops={"arrowstyle": "-|>", "color": "#64748B", "lw": 0.8})
    ax.axvline(1000.0, color="#B91C1C", ls="--", lw=1.2)
    ax.text(930, 2.82, "1 W 压力参照\n（非 AR1 实测）", color="#991B1B", fontsize=8.1,
            ha="right", va="top")
    ax.text(910, 1.20, "判别式 < 0\n直接供电不可行", color="#991B1B", fontsize=8.4,
            ha="right", va="bottom")
    ax.grid(True, which="both", alpha=0.13, linewidth=0.6)
    ax.text(
        0.035, 0.045,
        "新鲜电芯：$V_{\\mathrm{oc}}=3.0$ V，$R=10\\,\\Omega$，截止 $V_{\\min}=2.0$ V\n"
        "绿色区：$P\\leq200$ mW；虚线：压降已越过 2 V",
        transform=ax.transAxes, fontsize=8.1, color=MUTED, va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 2.5},
    )

    fig.text(
        0.058, 0.026,
        "来源：Energizer CR2032/CR2450 官方数据表与锂纽扣电池手册；Cai 等 CVPR 2026 补充材料；"
        "Qualcomm AR1 Gen 1 产品简报无实测功耗。完整参数、档位与边界见预注册与报告。",
        fontsize=8.2, color="#64748B", ha="left", va="bottom",
    )

    FIGS.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        path = FIGS / f"hardware_power_simulation_20261218.{suffix}"
        kwargs = {"dpi": 230} if suffix == "png" else {}
        fig.savefig(path, facecolor=fig.get_facecolor(), **kwargs)
    plt.close(fig)
    print(f"wrote {FIGS / 'hardware_power_simulation_20261218.png'}")


if __name__ == "__main__":
    main()
