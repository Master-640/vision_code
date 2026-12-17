"""Generate the three supplementary figures from the preregistered outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_RUNTIME = ROOT / "outputs" / "runtime_validation"
OUT_QUANT = ROOT / "outputs" / "quantization"
OUT_MTLS = ROOT / "outputs" / "tcp_mtls"
INK = "#0F172A"
MUTED = "#64748B"
TEAL = "#0F766E"
SLATE = "#64748B"
AMBER = "#B45309"
RED = "#B91C1C"
GRID = "#E2E8F0"


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei"],
        "font.size": 10.2, "axes.labelsize": 10.3, "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2, "savefig.dpi": 240, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.8, "text.color": INK,
        "axes.titlecolor": INK, "axes.labelcolor": INK,
    })


def panel_label(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11.3, fontweight="bold", pad=9)


def cdf(ax, values, color, label) -> None:
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x) * 100
    ax.plot(x, y, color=color, lw=1.8, label=label)


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def runtime_figure() -> None:
    latency = json.loads((OUT_RUNTIME / "latency" / "result.json").read_text(encoding="utf-8"))
    frames = load_csv(OUT_RUNTIME / "latency" / "latency_frames.csv")
    lat_values = np.array([float(r["latency_ms"]) for r in frames])
    soak_result_path = OUT_RUNTIME / "soak" / "result.json"
    soak_status = json.loads((OUT_RUNTIME / "soak" / "status.json").read_text(encoding="utf-8"))
    complete = soak_result_path.exists()
    soak_result = json.loads(soak_result_path.read_text(encoding="utf-8")) if complete else None
    interrupted_path = OUT_RUNTIME / "soak" / "interrupted_summary.json"
    interrupted = None if complete else (
        json.loads(interrupted_path.read_text(encoding="utf-8")) if interrupted_path.exists() else None)
    windows = load_csv(OUT_RUNTIME / "soak" / "windows.csv")
    elapsed_h = np.array([float(r["elapsed_s"]) / 3600 for r in windows])
    p50 = np.array([float(r["latency_p50_ms"]) for r in windows])
    p95 = np.array([float(r["latency_p95_ms"]) for r in windows])
    win_frames = np.array([int(r["frames"]) for r in windows])
    proc_cpu = np.array([float(r["process_machine_cpu_percent"]) for r in windows])
    sys_cpu = np.array([float(r["system_cpu_percent"]) for r in windows])
    rss = np.array([float(r["rss_mb"]) for r in windows])

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.9), gridspec_kw={"width_ratios": [1.02, 1.0], "wspace": 0.28, "hspace": 0.4})
    ax = axes[0, 0]
    cdf(ax, lat_values, TEAL, f"n={len(lat_values)}")
    ax.axvline(1000 / 30, color=AMBER, ls=(0, (4, 3)), lw=1.2)
    ax.text(1000 / 30 + 1.5, 8, "30 fps 单帧预算\n33.33 ms", color=AMBER, va="bottom", fontsize=8.5)
    s = latency["latency"]
    ax.axvline(s["p50_ms"], color=SLATE, ls=":", lw=1.0)
    ax.text(s["p50_ms"] + 1.8, 52, f"P50 {s['p50_ms']:.1f} ms", color=SLATE, fontsize=8.7)
    ax.text(0.98, 0.07,
            f"均值 {s['mean_ms']:.1f} ms · P95 {s['p95_ms']:.1f} ms\n"
            f"串行吞吐 {s['serial_fps_from_wall']:.2f} fps · {latency['outcomes']['identified_correct']}/{len(lat_values)} 正确",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=GRID, alpha=0.95))
    ax.set_xlabel("单帧时延（ms，BGR→检测/对齐/嵌入/判定）")
    ax.set_ylabel("经验累计比例（%）")
    ax.set_ylim(0, 102)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    panel_label(ax, "(a) 500 帧短测：时延经验 CDF")

    ax = axes[0, 1]
    x = np.arange(1, len(lat_values) + 1)
    ax.plot(x, lat_values, color="#94A3B8", lw=0.85, alpha=0.8, label="逐帧时延")
    roll = np.convolve(lat_values, np.ones(20) / 20, mode="valid")
    ax.plot(np.arange(20, len(lat_values) + 1), roll, color=TEAL, lw=1.8, label="20 帧滑动均值")
    ax.axhline(1000 / 30, color=AMBER, ls=(0, (4, 3)), lw=1.2, label="30 fps 预算 33.33 ms")
    ax.set_xlabel("短测帧序号（预热 20 帧后）")
    ax.set_ylabel("时延（ms）")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.1, frameon=False)
    panel_label(ax, "(b) 短测逐帧时延：均值超过 30 fps 单帧预算" if s["mean_ms"] > 1000 / 30 else "(b) 短测逐帧时延：均值低于 30 fps 单帧预算")

    ax = axes[1, 0]
    ax.plot(elapsed_h, p50, color=TEAL, lw=1.0, label="窗口 P50")
    ax.plot(elapsed_h, p95, color=AMBER, lw=0.8, alpha=0.8, label="窗口 P95")
    ax.axhline(1000 / 30, color=SLATE, ls=(0, (4, 3)), lw=1.0, label="33.33 ms")
    ax.set_xlim(0, max(24, elapsed_h[-1] + 0.05))
    ax.set_xlabel("长稳已运行时间（小时）")
    ax.set_ylabel("窗口时延（ms）")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.1, frameon=False)
    if complete:
        title = (f"(c) 长稳窗口时延：{soak_result['duration_seconds']/3600:.2f} h · "
                 f"{soak_result['total_frames']:,} 帧 · 异常 {soak_result['outcomes']['exceptions']}")
    elif interrupted:
        title = (f"(c) 22.7 分钟实测短稳：{interrupted['observed_hours']:.2f} h · {interrupted['total_frames']:,} 帧（用户确认本轮收口）")
    else:
        title = f"(c) 长稳进行中：已 {elapsed_h[-1]:.2f} h（非最终）"
    panel_label(ax, title)

    ax = axes[1, 1]
    ax.plot(elapsed_h, proc_cpu, color=TEAL, lw=0.9, label="进程 CPU / 整机（%）")
    ax.plot(elapsed_h, sys_cpu, color=SLATE, lw=0.75, alpha=0.78, label="整机 CPU（%）")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, max(24, elapsed_h[-1] + 0.05))
    ax.set_xlabel("长稳已运行时间（小时）")
    ax.set_ylabel("CPU（%）")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(elapsed_h, rss, color="#7C3AED", lw=1.2, alpha=0.9, label="进程 RSS")
    ax2.set_ylabel("进程 RSS（MB）", color="#7C3AED")
    ax2.tick_params(axis="y", colors="#7C3AED")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#7C3AED")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.7, frameon=False)
    panel_label(ax, "(d) 长稳资源：CPU 占用与内存漂移")
    if complete:
        res = soak_result["resources"]
        fig.text(0.5, 0.007,
                 f"注：进程 CPU / 整机 = psutil 进程 CPU% ÷ 12 逻辑核；长稳进程 RSS {res['rss_mb']['mean']:.1f} MB（峰值 {res['rss_mb']['max']:.1f} MB），"
                 f"整机内存均值 {res['system_memory_percent']['mean']:.1f}%（峰值 {res['system_memory_percent']['max']:.1f}%）。",
                 ha="center", fontsize=8.3, color=MUTED)
    elif interrupted:
        res = interrupted["resources"]
        fig.text(0.5, 0.007,
                 f"注：长稳在 {interrupted['observed_hours']:.2f} h 处被外部终止（{interrupted['total_frames']:,} 帧全部正确、无应用异常）；用户已确认本轮以该短稳口径收口，原申报 24 h 未测满；"
                 f"进程 RSS 均值 {res['rss_mb']['mean']:.1f} MB，整机内存均值 {res['system_memory_percent']['mean']:.1f}%。",
                 ha="center", fontsize=8.1, color=AMBER)
    else:
        fig.text(0.5, 0.007, "注：长稳仍在运行，本图为进行中的快照，不应当作 24 h 最终结果。", ha="center", fontsize=8.3, color=AMBER)
    fig.suptitle("GlassID PC 端端到端时延与长稳", x=0.065, ha="left", y=0.985, fontsize=15.2, fontweight="bold")
    fig.subplots_adjust(left=0.063, right=0.93, top=0.91, bottom=0.095)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_RUNTIME / f"runtime_validation.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", OUT_RUNTIME / "runtime_validation.png")


def quantization_figure() -> None:
    r = json.loads((OUT_QUANT / "results.json").read_text(encoding="utf-8"))
    f = r["metrics"]["fp32"]["test"]
    q = r["metrics"]["int8"]["test"]
    fp_lat = load_csv(OUT_QUANT / "embed_latency_frames.csv")
    fp_vals = [float(x["latency_ms"]) for x in fp_lat if x["model"] == "fp32"]
    q_vals = [float(x["latency_ms"]) for x in fp_lat if x["model"] == "int8"]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), gridspec_kw={"width_ratios": [1.1, 1.1, 0.78], "wspace": 0.35})
    ax = axes[0]
    labels = ["闭环 Top-1", "TAR", "FAR（越低越好）"]
    fpv = [f["closed_set_top1"] * 100, f["tar"] * 100, f["far"] * 100]
    qv = [q["closed_set_top1"] * 100, q["tar"] * 100, q["far"] * 100]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, fpv, w, color=SLATE, label="FP32")
    ax.bar(x + w / 2, qv, w, color=TEAL, label="静态 INT8 QDQ")
    for i, (a, b) in enumerate(zip(fpv, qv)):
        ax.text(i - w / 2, a + 1.3, f"{a:.2f}", ha="center", va="bottom", fontsize=8.2, color=SLATE)
        ax.text(i + w / 2, b + 1.3, f"{b:.2f}", ha="center", va="bottom", fontsize=8.2, color=TEAL)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("测试集比例（%）")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.0, frameon=False)
    panel_label(ax, "(a) 留出测试集：Top-1 持平，FAR 更低")

    ax = axes[1]
    cdf(ax, fp_vals, SLATE, "FP32")
    cdf(ax, q_vals, TEAL, "INT8 QDQ")
    ax.set_xscale("log")
    ax.set_xlabel("仅嵌入阶段单图时延（ms，对数轴）")
    ax.set_ylabel("经验累计比例（%）")
    ax.set_ylim(0, 102)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    e = r["efficiency"]
    ax.text(0.98, 0.05,
            f"FP32：P50 {e['fp32']['p50_ms']:.1f} / 均值 {e['fp32']['mean_ms']:.1f} ms\n"
            f"INT8：P50 {e['int8']['p50_ms']:.1f} / 均值 {e['int8']['mean_ms']:.1f} ms",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GRID))
    ax.legend(loc="upper left", fontsize=8.3, frameon=False)
    panel_label(ax, "(b) 同步嵌入时延：INT8 更慢")

    ax = axes[2]
    sizes = [r["quantization"]["source_size_bytes"] / 1048576,
             r["quantization"]["quantized_size_bytes"] / 1048576]
    colors = [SLATE, TEAL]
    ax.bar([0, 1], sizes, color=colors, width=0.6)
    for i, v in enumerate(sizes):
        ax.text(i, v + 0.25, f"{v:.2f} MiB", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1], ["FP32", "INT8"])
    ax.set_ylim(0, max(sizes) * 1.25)
    ax.set_ylabel("磁盘模型体积（MiB）")
    d = r["decision"]
    ax.text(0.5, 0.68, f"体积下降\n{d['size_reduction_pct']:.1f}%", transform=ax.transAxes,
            ha="center", va="center", color=TEAL, fontsize=13, fontweight="bold")
    panel_label(ax, "(c) 收益：体积")
    fig.suptitle(f"MobileFaceNet 静态 INT8 量化：闭环 Top-1 持平、体积缩小 {r['decision']['size_reduction_pct']:.1f}%，但 CPU 时延回退",
                 x=0.045, ha="left", y=0.985, fontsize=14.7, fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.16)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_QUANT / f"quantization_results.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", OUT_QUANT / "quantization_results.png")


def mtls_figure() -> None:
    r = json.loads((OUT_MTLS / "results.json").read_text(encoding="utf-8"))
    valid = r["valid_sessions"]
    handshake = [x["handshake_ms"] for x in valid]
    rtt = [x["roundtrip_ms"] for x in valid]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), gridspec_kw={"width_ratios": [1.2, 1.05, 0.88], "wspace": 0.38})
    ax = axes[0]
    cats = ["合法双向会话", "缺客户端证书", "客户端 CA 不受信", "明文 TCP", "密文翻转 1 bit"]
    ok = [r["valid_summary"]["passed"], *[r["negative_summary"]["by_kind"][k]["rejected"] for k in
          ("missing_client_cert", "untrusted_client_ca", "plaintext_tcp", "tampered_tls_application_data")]]
    totals = [r["valid_summary"]["n"], *[r["negative_summary"]["by_kind"][k]["n"] for k in
              ("missing_client_cert", "untrusted_client_ca", "plaintext_tcp", "tampered_tls_application_data")]]
    y = np.arange(len(cats))
    ax.barh(y, [a / b * 100 for a, b in zip(ok, totals)], color=[TEAL] + [SLATE] * 4, height=0.58)
    for i, (a, b) in enumerate(zip(ok, totals)):
        ax.text(a / b * 100 + 2, i, f"{a}/{b}", va="center", fontsize=9.3)
    ax.set_yticks(y, cats)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("达到预期结果的比例（%）")
    ax.set_xticks([0, 50, 100])
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    panel_label(ax, "(a) 正常接收 / 负例拒绝：全部符合预期")
    ax = axes[1]
    cdf(ax, handshake, TEAL, f"TCP 连接 + TLS 握手（n={len(handshake)}）")
    cdf(ax, rtt, AMBER, "PING→PONG 往返")
    ax.set_xlabel("单次会话时延（ms）")
    ax.set_ylabel("经验累计比例（%）")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 102)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    h = r["valid_summary"]["handshake_ms"]
    ax.text(0.98, 0.05, f"握手 P50 {h['p50_ms']:.2f} / P95 {h['p95_ms']:.2f} ms", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.4)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.16), fontsize=7.8, frameon=False)
    panel_label(ax, "(b) TLS 1.3 本机会话时延")
    ax = axes[2]
    ax.axis("off")
    echo = r["echo"]
    cards = [
        ("TLS", r["valid_summary"]["protocols"][0]),
        ("密码套件", r["valid_summary"]["ciphers"][0]),
        ("双向回显", f"{echo['payload_bytes_each_direction']/1048576:.0f} MiB × 2"),
        ("一致", "是" if echo["echo_equal"] else "否"),
        ("有效载荷吞吐", f"{echo['bidirectional_payload_mib_s']:.1f} MiB/s"),
    ]
    for i, (k, v) in enumerate(cards):
        y = 0.87 - i * 0.175
        ax.text(0.03, y, k, transform=ax.transAxes, fontsize=9.1, color=MUTED, va="center")
        ax.text(0.97, y - 0.065, v, transform=ax.transAxes, fontsize=11 if i != 1 else 9.5,
                color=TEAL if i != 4 else INK, ha="right", va="center", fontweight="bold")
        ax.plot([0.03, 0.97], [y - 0.085, y - 0.085], color=GRID, lw=0.8, transform=ax.transAxes)
    panel_label(ax, "(c) 审计数据")
    fig.suptitle("本机 TCP + TLS 1.3 双向认证：30/30 合法会话通过，20/20 负例被拒绝",
                 x=0.04, ha="left", y=0.985, fontsize=14.5, fontweight="bold")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.79, bottom=0.17)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_MTLS / f"mtls_results.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", OUT_MTLS / "mtls_results.png")


def main() -> None:
    style()
    runtime_figure()
    quantization_figure()
    mtls_figure()


if __name__ == "__main__":
    main()
