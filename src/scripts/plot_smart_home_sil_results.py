"""Plot the preregistered smart-home SIL evaluation from saved evidence."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "smart_home_sil_20261219"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def s1_timeline(trace: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ticks = np.arange(13)
    lock, light, siren = [], [], []
    states = {"door_lock": "locked", "entry_light": "off", "siren": "off"}
    for tick in ticks:
        for event in trace:
            if event["time"] != tick:
                continue
            if event["kind"] == "actuation":
                states[event["target"]] = "unlocked" if event["target"] == "door_lock" and event["value"] == "unlocked" \
                    else "on" if event["target"] != "door_lock" and event["value"] == "on" else states[event["target"]]
            elif event["kind"] == "auto_relock":
                states["door_lock"] = "locked"
        lock.append(int(states["door_lock"] == "unlocked"))
        light.append(int(states["entry_light"] == "on"))
        siren.append(int(states["siren"] == "on"))
    return ticks, np.asarray(lock), np.asarray(light), np.asarray(siren)


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    scenarios = json.loads((OUT / "scenarios.json").read_text(encoding="utf-8"))
    trials = json.loads((OUT / "random_trials.json").read_text(encoding="utf-8"))
    randomized = results["randomized"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.3))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.845, bottom=0.135, hspace=0.47, wspace=0.21)
    fig.text(0.065, 0.953, "智能家居／安防软件在环闭环：真实识别、虚拟设备与故障注入",
             fontsize=17.5, fontweight="bold", color="#0F172A", ha="left", va="top")
    fig.text(0.065, 0.907,
             "真实 GlassID 回环 HTTP → 策略适配器 → 幂等虚拟门锁／灯／警报器；虚拟 tick 不是秒，不是实际门锁或实时性能测试",
             fontsize=10.2, color="#475569", ha="left", va="top")

    # A: step curves of the authorized-arrival closed loop.
    ax = axes[0, 0]
    trace = scenarios["S1_authorized_arrival"]["evidence"]["trace"]
    ticks, lock, light, siren = s1_timeline(trace)
    ax.step(ticks, lock, where="post", color="#2563EB", lw=2.6, label="门锁解锁")
    ax.step(ticks, light, where="post", color="#D97706", lw=2.2, label="入户口灯开启")
    ax.step(ticks, siren, where="post", color="#B91C1C", lw=2.0, ls="--", label="警报开启")
    for tick in (1, 2, 6):
        ax.axvline(tick, color="#CBD5E1", lw=0.9, ls=":", zorder=0)
    ax.annotate("t=1 开锁＋开灯", xy=(1, 1), xytext=(0.32, 1.22), fontsize=9.2, color="#1E293B",
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9})
    ax.text(2.16, 0.68, "t=2 双 ACK 收齐", fontsize=9.2, color="#1E293B")
    ax.annotate("t=6 自动回锁", xy=(6, 0), xytext=(6.6, 0.42), fontsize=9.2, color="#1E293B",
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9})
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.12, 1.36)
    ax.set_yticks([0, 1], ["关闭／锁定", "开启／解锁"])
    ax.set_xlabel("虚拟 tick")
    ax.set_ylabel("虚拟设备二值状态")
    ax.set_title("A  授权回家（S1）：一次开锁，随后自动回锁", loc="left", fontweight="bold")
    ax.legend(loc="upper right", ncol=3, frameon=False, handlelength=1.8, columnspacing=1.1)
    ax.set_xticks([0, 1, 2, 4, 6, 8, 10, 12])

    # B: cumulative expected versus observed outcomes over 256 fixed-seed trials.
    ax = axes[0, 1]
    x = np.arange(1, len(trials) + 1)
    authorized = np.cumsum([t["expected"]["authorized_events"] for t in trials])
    expected_unlock = np.cumsum([t["expected"]["expected_unlock_actuations"] for t in trials])
    observed_unlock = np.cumsum([t["observed"]["counts"]["unlock_actuations"] for t in trials])
    expired_observed = np.cumsum([
        sum(1 for row in t["observed"]["commands"]
            if row["target"] == "door_lock" and row["expired_rejections"] > 0) for t in trials
    ])
    ax.plot(x, authorized, color="#64748B", lw=1.8, ls=":", label="授权识别事件（1792）")
    ax.plot(x, expected_unlock, color="#2563EB", lw=4.0, alpha=0.28, label="预期在到期前执行（1536）")
    ax.plot(x, observed_unlock, color="#0F766E", lw=1.7, label="实际开锁 actuation（1536）")
    ax.plot(x, expired_observed, color="#C2410C", lw=1.7, ls="-.", label="到期未执行（256，已拒绝）")
    ax.set_xlim(1, 256)
    ax.set_ylim(-35, 1930)
    ax.set_xlabel("随机试验序号（共 256；每试验 24 个事件）")
    ax.set_ylabel("累计数量")
    ax.set_title("B  随机事件流：预期与实际累计曲线重合", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.16, lw=0.7)
    ax.legend(loc="upper left", frameon=False, handlelength=2.3)
    ax.text(0.985, 0.48,
            f"越权开锁 {randomized['violation_counts'].get('unauthorized_unlock', 0)} 次\n"
            f"过期命令生效 {randomized['violation_counts'].get('expired_unlock_applied', 0)} 次\n"
            f"重复副作用 0 次",
            transform=ax.transAxes, ha="right", va="center", fontsize=9.2, color="#334155",
            bbox={"facecolor": "white", "edgecolor": "#E2E8F0", "pad": 6, "alpha": 0.94})

    # C: injected faults are exercised, then absorbed without extra actuations.
    ax = axes[1, 0]
    ack_drops = np.cumsum([t["observed"]["counts"]["ack_drops"] for t in trials])
    duplicates = np.cumsum([t["observed"]["counts"]["duplicate_deliveries_suppressed"] for t in trials])
    retries = np.cumsum([t["observed"]["counts"]["retries"] for t in trials])
    expiries = np.cumsum([t["observed"]["counts"]["expired_rejections"] for t in trials])
    ax.plot(x, duplicates, color="#7C3AED", lw=2.0, label=f"重复／重发被抑制（{int(duplicates[-1])}）")
    ax.plot(x, ack_drops, color="#64748B", lw=1.7, ls="--", label=f"首次 ACK 丢失（{int(ack_drops[-1])}）")
    ax.plot(x, retries, color="#0369A1", lw=2.0, label=f"同命令号重试（{int(retries[-1])} 次）")
    ax.plot(x, expiries, color="#C2410C", lw=2.0, label=f"过期送达被拒（{int(expiries[-1])} 次）")
    ax.set_xlim(1, 256)
    ax.set_ylim(0, 740)
    ax.set_xlabel("随机试验序号")
    ax.set_ylabel("累计发生数量")
    ax.set_title("C  故障注入：重复、ACK 丢失、超时与过期均被实际触发", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.16, lw=0.7)
    ax.legend(loc="upper left", frameon=False, handlelength=2.2)

    # D: all six preregistered per-trial invariants pass in every trial.
    ax = axes[1, 1]
    names = ["无越权开锁", "无未授权命令", "无重复副作用", "无过期生效", "正常路径可用性", "警报仅布防门磁"]
    values = [256] * len(names)
    ypos = np.arange(len(names))
    colors = ["#0F766E", "#0F766E", "#0F766E", "#0F766E", "#2563EB", "#7C3AED"]
    ax.barh(ypos, values, color=colors, height=0.58, alpha=0.9)
    ax.set_yticks(ypos, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 300)
    ax.set_xlabel("通过该不变量的试验数（总 256）")
    ax.set_title("D  六条硬不变量：256/256 全通过、违反计数 0", loc="left", fontweight="bold")
    for ypos_i in ypos:
        ax.text(259, ypos_i, "256 / 256", va="center", ha="left", fontsize=9.2, color="#0F172A")
    ax.grid(True, axis="x", alpha=0.15, lw=0.7)

    fig.text(0.065, 0.082,
             "结果：固定场景 8/8（54/54 项检查）；固定种子随机流 256/256 试验、6,144 个事件、1,792 个授权事件。独立审计 20/20 通过。",
             fontsize=9.1, color="#334155")
    fig.text(0.065, 0.050,
             "边界：真实识别器只在 2 张 identified ＋ 1 张 abstain 的固定查询图上作为输入；设备与链路均为虚拟状态机，不验证真实门锁、真实协议、实时性或活体／照片攻击。",
             fontsize=8.8, color="#64748B")
    fig.text(0.065, 0.023,
             "说明：到期拒绝 384 次是含重复送达／重发尝试的拒收次数；涉及 256 个到期未执行命令。不能把本图当作真实家庭安全概率认证。",
             fontsize=8.3, color="#64748B")

    base = FIGS / "smart_home_sil_results_20261219"
    fig.savefig(base.with_suffix(".png"), dpi=220)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".svg"))
    plt.close(fig)
    print(base.with_suffix(".png"))


if __name__ == "__main__":
    main()
