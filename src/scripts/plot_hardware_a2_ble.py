"""Plot the frozen A2-1 BLE transaction sensitivity results."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "hardware_a2_ble_20261218"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
})
INK, MUTED, GRID = "#0F172A", "#475569", "#94A3B8"
BLUE, ORANGE, TEAL = "#2563EB", "#C2410C", "#0E7490"


def read(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def primary(rows: list[dict[str, str]], **where: str) -> list[dict[str, str]]:
    return [r for r in rows if r["kind"] == "primary" and all(r[k] == v for k, v in where.items())]


def main() -> None:
    rows = read("transaction_grid.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.2))
    fig.patch.set_facecolor("#FBFCFE")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.105, hspace=0.38, wspace=0.23)
    fig.text(0.06, 0.958, "GlassID 硬件 A2-1｜BLE 事务级时延与能耗约束仿真（10 min 使用窗口）",
             fontsize=17, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.06, 0.916, "公开协议参数下的条件边界；不是手机实测、蓝牙认证测试或 AR1 任务功耗，不把连接间隔等待算成射频耗电",
             fontsize=10, color=MUTED, ha="left", va="top")

    # A: protocol wall-clock vs connection interval, no loss, cap=6.
    ax = axes[0, 0]
    colors = {("50000", "1"): "#93C5FD", ("50000", "2"): BLUE,
              ("150528", "1"): "#FDBA74", ("150528", "2"): ORANGE}
    labels = {("50000", "1"): "50 kB×1", ("50000", "2"): "50 kB×2",
              ("150528", "1"): "150,528 B×1", ("150528", "2"): "150,528 B×2"}
    for payload, nf in [("50000", "1"), ("50000", "2"), ("150528", "1"), ("150528", "2")]:
        data = sorted(primary(rows, payload_bytes=payload, n_frames=nf, cap="6", loss_prob="0.0"),
                      key=lambda r: float(r["ci_ms"]))
        x = [float(r["ci_ms"]) for r in data]
        y = [float(r["mean_duration_ms"]) / 1000 for r in data]
        ax.plot(x, y, "-o", lw=2, ms=4.5, color=colors[(payload, nf)], label=labels[(payload, nf)])
        ax.text(61.5, y[-1], f"{y[-1]:.2f} s", color=colors[(payload, nf)], fontsize=8.2, va="center")
    ax.set_xlim(6, 71)
    ax.set_xticks([7.5, 15, 30, 60])
    ax.set_xlabel("连接间隔 $T_{\\mathrm{CI}}$（ms）")
    ax.set_ylabel("锚点到确认完成的墙钟时延（s，无丢包均值）")
    ax.set_title("A  墙钟等待由连接事件决定，而不仅是空口速率", loc="left", fontweight="bold", pad=11)
    ax.grid(True, alpha=0.15); ax.legend(loc="upper left", frameon=False)
    ax.text(0.03, 0.66, "2M PHY + DLE251，每事件最多 6 个数据包\n理想 1.4 Mbit/s 串行时间：0.286/0.571/0.860/1.720 s",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")

    # B: zero-loss active energy at 20 mW for the 150528x2 frame case, modes.
    ax = axes[0, 1]
    mode_order = ["2M_DLE251", "1M_DLE251", "2M_DLE27", "1M_DLE27"]
    mode_labels = ["2M\n+DLE251", "1M\n+DLE251", "2M\n+DLE27", "1M\n+DLE27"]
    vals = []
    for mode in mode_order:
        # Include the primary 2M DLE251 point (not duplicated in sensitivity CSV).
        if mode == "2M_DLE251":
            r = next(r for r in primary(rows, payload_bytes="150528", n_frames="2", cap="6", loss_prob="0.0", ci_ms="15.0"))
        else:
            r = next(r for r in rows if r["kind"] == "mode_sensitivity" and r["mode"] == mode
                     and r["payload_bytes"] == "150528" and r["n_frames"] == "2")
        vals.append(float(r["energy20_mean_mj"]))
    bars = ax.bar(range(4), vals, color=[TEAL, "#67E8F9", ORANGE, "#FDBA74"], width=0.62)
    ideal = 150_528 * 2 * 8 / 1.4e6 * 20
    ax.axhline(ideal, color=INK, ls="--", lw=1.1)
    ax.text(3.42, ideal * 1.09, f"A 轨理想 {ideal:.1f} mJ", ha="right", va="bottom", fontsize=8.1, color=INK)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.05, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4), mode_labels)
    ax.set_ylabel("2帧×150,528 B 的射频活动能量（mJ，20 mW）")
    ax.set_title("B  能量：2M+DLE251 接近理想；关闭 DLE 成倍放大", loc="left", fontweight="bold", pad=11)
    ax.set_ylim(0, max(vals) * 1.22); ax.grid(True, axis="y", alpha=0.15)
    ax.text(0.03, 0.96, "CI=15 ms，cap=6，无丢包；CI 等待不计能量", transform=ax.transAxes,
            fontsize=8.1, color=MUTED, va="top")

    # C: stochastic loss sensitivity for the representative two-frame payload.
    ax = axes[1, 0]
    data = sorted(primary(rows, payload_bytes="150528", n_frames="2", ci_ms="15.0", cap="6"),
                  key=lambda r: float(r["loss_prob"]))
    x = [f"{100*float(r['loss_prob']):g}%" for r in data]
    mean_s = [float(r["mean_duration_ms"]) / 1000 for r in data]
    p95_s = [float(r["p95_duration_ms"]) / 1000 for r in data]
    bars = ax.bar(range(4), mean_s, color=BLUE, alpha=0.78, width=0.58, label="256次均值")
    ax.plot(range(4), p95_s, "o-", color=ORANGE, ms=5, lw=1.8, label="P95")
    for i, (r, m, p) in enumerate(zip(data, mean_s, p95_s)):
        ax.text(i, max(m, p) + 0.028, f"{m:.3f}/{p:.3f} s\n重传 {float(r['mean_retransmissions']):.1f} 次",
                ha="center", va="bottom", fontsize=7.9, color=INK)
    ax.set_xticks(range(4), x)
    ax.set_ylim(2.55, max(p95_s) * 1.17)
    ax.set_xlabel("每个数据 PDU 尝试的独立丢包率")
    ax.set_ylabel("墙钟时延（s）")
    ax.set_title("C  5% 独立丢包仍只把时延推高约 5%（该 2M+DLE 场景）", loc="left", fontweight="bold", pad=11)
    ax.grid(True, axis="y", alpha=0.15); ax.legend(loc="upper left", frameon=False)

    # D: event service budget dominates in the optimistic zero-loss case.
    ax = axes[1, 1]
    data = sorted(primary(rows, payload_bytes="150528", n_frames="2", ci_ms="15.0", loss_prob="0.0"),
                  key=lambda r: ["1", "6", "unlimited"].index(r["cap"]))
    vals = [float(r["mean_duration_ms"]) / 1000 for r in data]
    bars = ax.bar(range(3), vals, color=[ORANGE, "#EA580C", TEAL], width=0.58)
    labels_d = ["每事件1包", "每事件最多6包", "不限包数\n（受CI约束）"]
    for bar, v, r in zip(bars, vals, data):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.04, f"{v:.2f} s\n{float(r['mean_events']):.0f}个事件",
                ha="center", va="bottom", fontsize=8.8)
    ax.set_yscale("log"); ax.set_ylim(1, 45)
    ax.set_xticks(range(3), labels_d)
    ax.set_xlabel("150,528 B×2，CI=15 ms，2M+DLE251，无丢包")
    ax.set_ylabel("墙钟时延（s，对数轴）")
    ax.set_title("D  「每连接事件最多几包」可比连接间隔更具决定性", loc="left", fontweight="bold", pad=11)
    ax.grid(True, axis="y", which="both", alpha=0.15)

    fig.text(0.06, 0.023,
             "读数单位：墙钟时延从连接事件锚点到最终确认；能量只按射频实际忙时×活动功率。图中全部是参数网格结果，不能外推为某款手机的实测时延或续航。\n"
             "预注册的「CI 增大绝不更快」方向预测被 unlimited/多包场景否定；本图按真实排程展示，偏差见审计与 addendum。",
             fontsize=8.3, color=MUTED, ha="left", va="bottom")
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"hardware_a2_ble_20261218.{ext}", dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
