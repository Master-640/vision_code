from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyBboxPatch, Rectangle

KIT = Path.home() / ".dsh" / "skills" / "explainer-diagram-v2" / "scripts"
sys.path.insert(0, str(KIT))
from diagram_kit import Canvas  # noqa: E402


OUT = Path(r"D:\collections2026\大创善后\智能眼镜汇报_03硬件与仿真_设计蓝图.png")
W, H, DPI = 13.333, 7.5, 240

BG = "#FBF8F1"
WHITE = "#FFFFFF"
INK = "#073F43"
BODY = "#254145"
MUTED = "#627675"
SHADOW = "#DED7CA"

ORANGE = "#E16A00"
ORANGE_DARK = "#A64800"
ORANGE_FILL = "#FFF4E8"
ORANGE_BORDER = "#EFCBA7"

TEAL = "#0B766F"
TEAL_DARK = "#075A54"
TEAL_FILL = "#EAF5F1"
TEAL_BORDER = "#B7D8CF"

INDIGO = "#364B86"
INDIGO_DARK = "#293B6C"
INDIGO_FILL = "#EEF0FA"
INDIGO_BORDER = "#C9D2E8"

SLATE = "#315A6B"
SLATE_FILL = "#F0F6F8"
SLATE_BORDER = "#C6D6DE"

WARN = "#A33D24"


def rr(c, x, y, w, h, fc, ec="none", lw=1.0, r=0.14, z=2, alpha=1.0, ls="-"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, linestyle=ls,
    )
    c.ax.add_patch(patch)
    return patch


def txt(c, x, y, s, size, color=BODY, weight="normal", ha="left", va="top", z=10):
    return c.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, zorder=z)


def pill(c, x, y, w, h, fill, text, color, fs=8.6, ec="none", weight="bold"):
    rr(c, x, y, w, h, fill, ec, lw=1.0, r=0.085, z=5)
    txt(c, x + w / 2, y + h / 2, text, fs, color=color, weight=weight, ha="center", va="center", z=7)


def card(c, x, y, w, h, fill, border):
    rr(c, x + 0.025, y - 0.035, w, h, SHADOW, "none", z=0.6, alpha=0.55)
    rr(c, x, y, w, h, fill, border, lw=1.15, z=1)


c = Canvas(W, H, DPI, facecolor=BG)
c.ax.add_patch(Rectangle((0, H - 0.07), W, 0.07, fc=ORANGE, ec="none", zorder=20))
c.ax.add_patch(Rectangle((0, 0.02), 2.8, 0.035, fc="#F0B475", ec="none", zorder=20))

# ------------------------------------------------------------------ header
txt(c, 0.55, 7.135, "03  /  HARDWARE & SIMULATION  ·  内容设计蓝图 v1", 9.3, ORANGE_DARK, "bold")
txt(c, 12.78, 7.135, "供讨论  ·  暂不改当前 17 页汇报", 8.9, MUTED, ha="right")
txt(c, 0.55, 6.77, "03  硬件与仿真｜三件重点：成像闭环 · 通信供电 · ARM64 接入", 24.0, INK, "bold")
txt(c, 0.55, 6.235, "主张：不把未到货的眼镜写成已完成；先做成可复算的硬件证据，再用可替换接入层把应用指向雷鸟创新 X。", 9.45, MUTED)

# ------------------------------------------------------------- status ribbon
rr(c, 0.55, 5.62, 12.233, 0.42, INK, INK, r=0.12, z=2)
pill(c, 0.72, 5.695, 1.34, 0.28, ORANGE, "当前总账", WHITE, 8.7)
txt(c, 2.25, 5.83,
    "硬件 16 项：0 已完成  ·  9 部分完成〔8 条件仿真 + 1 虚拟目标〕 ·  7 未开始   |   全树 10 / 15 / 7",
    9.5, WHITE, "bold", va="center")
txt(c, 12.57, 5.83, "重点 ≠ 新增完成项", 8.2, "#C5D8D5", ha="right", va="center")

# ------------------------------------------------------------ three highlight cards
CW = (12.233 - 2 * 0.18) / 3
XS = [0.55, 0.55 + CW + 0.18, 0.55 + 2 * (CW + 0.18)]
CY, CH = 3.07, 2.36
CT = CY + CH

# ---- Highlight 01: imaging -> exposure/gain -> recognition
x = XS[0]
card(c, x, CY, CW, CH, ORANGE_FILL, ORANGE_BORDER)
pill(c, x + 0.22, CT - 0.40, 1.94, 0.255, "#FFE7D2", "重点 01 · 成像条件仿真", ORANGE_DARK, 8.3, ORANGE_BORDER)
txt(c, x + CW - 0.22, CT - 0.275, "硬件叶 HP01–03", 7.9, ORANGE_DARK, "bold", ha="right", va="center")
txt(c, x + 0.22, CT - 0.56, "成像闭环：把相机参数接到识别结果", 14.8, INK, "bold")
txt(c, x + 0.22, CT - 0.99, "三轴失效边界 → 曝光/增益策略，都落到真实识别链的 TAR / FAR。", 8.3, ORANGE_DARK)
txt(c, x + 0.22, CT - 1.31, "P1：39 条件 × 610 = 23,790 张；单独弱光能扛，逆光叠加先塌", 8.15, BODY)
txt(c, x + 0.22, CT - 1.55, "C2：32 条件；e=4, b=8 同格：FP32 TAR 291→300，INT8 252→293", 8.15, BODY)
txt(c, x + 0.22, CT - 1.79, "但 FAR 8→16 / 4→11；全押曝光到 128px 时检出 0/610", 8.15, WARN, "bold")
txt(c, x + 0.22, CT - 2.00, "边界：LFW 已裁 8-bit 图；e/b 不是 lux / 角速度；", 7.1, MUTED)
txt(c, x + 0.22, CT - 2.175, "目标亮度为干净均值 oracle；数字增益；非 AE 固件或相机实测。", 7.1, MUTED)

# ---- Highlight 02: BLE transaction + CR2032 + buffer
x = XS[1]
card(c, x, CY, CW, CH, TEAL_FILL, TEAL_BORDER)
pill(c, x + 0.22, CT - 0.40, 2.24, 0.255, "#D9EFE9", "重点 02 · 通信 / 供电条件仿真", TEAL_DARK, 8.0, TEAL_BORDER)
txt(c, x + CW - 0.22, CT - 0.275, "硬件叶 HP04–08", 7.9, TEAL_DARK, "bold", ha="right", va="center")
txt(c, x + 0.22, CT - 0.56, "通信—供电：一笔事务的三本账", 15.2, INK, "bold")
txt(c, x + 0.22, CT - 0.99, "墙钟等待 / 射频忙时 / 瞬时供电：三者不能用“平均功率”代替。", 8.25, TEAL_DARK)
txt(c, x + 0.22, CT - 1.31, "BLE 代表档：150,528 B×2 → 墙钟 3.0805s，射频忙时 1.7266s", 8.1, BODY)
txt(c, x + 0.22, CT - 1.55, "20mW → 34.53mJ；关 DLE → 207.54mJ（6.03×）；cap=1 → 18.50s", 8.0, BODY)
txt(c, x + 0.22, CT - 1.79, "CR2032：182mW 连续 175.2s 触 2.0V；按需+初满理想缓冲 48/48 通过", 7.95, WARN, "bold")
txt(c, x + 0.22, CT - 2.00, "边界：公开规范 / 手册曲线；不含 AR1、待机、屏幕、音频；", 7.1, MUTED)
txt(c, x + 0.22, CT - 2.175, "不是手机 / 电芯 / 眼镜实测，不能写成整机稳定 10min。", 7.1, MUTED)

# ---- Highlight 03: hardware access layer + ARM64 user-mode virtual target
x = XS[2]
card(c, x, CY, CW, CH, INDIGO_FILL, INDIGO_BORDER)
pill(c, x + 0.22, CT - 0.40, 2.42, 0.255, "#DFE5F5", "重点 03 · 硬件接入 / 虚拟目标", INDIGO_DARK, 8.0, INDIGO_BORDER)
txt(c, x + CW - 0.22, CT - 0.275, "硬件叶 HP09 · 虚拟目标", 7.9, INDIGO_DARK, "bold", ha="right", va="center")
txt(c, x + 0.22, CT - 0.56, "硬件接入层：同一条链搬上 aarch64", 15.2, INK, "bold")
txt(c, x + 0.22, CT - 0.99, "同代码、同权重、同输入：真实 aarch64 用户态目标上调通识别链。", 7.95, INDIGO_DARK)
txt(c, x + 0.22, CT - 1.31, "4 类可换接口：CameraSource / InferenceBackend / RelayPeer / PowerLog", 7.45, BODY)
txt(c, x + 0.22, CT - 1.55, "aarch64 ELF 的 Python / NumPy / OpenCV / ONNX Runtime 跑真实引擎", 7.55, BODY)
txt(c, x + 0.22, CT - 1.79, "3 帧一致；Δsim 3.09e-5，Δmargin 5.11e-5（<1e-4）；审计 70 项、0 问题", 7.35, WARN, "bold")
txt(c, x + 0.22, CT - 2.00, "边界：QEMU-user 虚拟目标，不是 Android / AR1 / 真机 / 真实 ARM 开发板。", 7.05, MUTED)
txt(c, x + 0.22, CT - 2.175, "目标 18/18、Windows 92/92；UVC/HTTP/功耗仅接口级或回环；QEMU 非性能基准。", 7.0, MUTED)

# ----------------------------------------------------------- bottom left: frozen setup register
BX, BY, BW, BH = 0.55, 0.53, 7.05, 2.30
rr(c, BX, BY, BW, BH, SLATE_FILL, SLATE_BORDER, lw=1.1, z=1)
txt(c, BX + 0.22, BY + BH - 0.20, "当前仿真 / 虚拟目标配置｜先冻结预注册，再跑真实链路或模型", 11.35, INK, "bold")
txt(c, BX + 0.22, BY + BH - 0.46, "六条证据线均已落盘；完整参数、原始输出与独立审计可查。", 8.0, MUTED)

rows = [
    ("成像退化 P1", ORANGE_DARK,
     "39 条件 × 610 = 23,790 张 · FP32/INT8 · 分辨率 / 弱光+噪声 / 逆光代理 / 水平 PSF"),
    ("曝光策略 C2", ORANGE_DARK,
     "32 条件 × 610 = 19,520 张 · e∈{0,2,4}，b∈{0,4,8}px，B∈{4,8,12,16,∞} · 4096e- 与 2e-读出噪声"),
    ("通信 BLE A2", TEAL_DARK,
     "204 场景 / 36,924 轨迹 · 2M+DLE251 × 连接间隔 × 每事件包数 × 丢包网格 · 20mW 忙时"),
    ("电池 CR2032 A2", TEAL_DARK,
     "206 点手册曲线 · 600s 窗口 · 48/48 按需会话 · 初满理想缓冲；182mW 连续压力单独失败"),
    ("系统 SIL PS06", INDIGO_DARK,
     "8 固定 + 256 随机 · 6,144 事件 · 真实识别/回环 HTTP 驱动幂等虚拟设备；虚拟 tick"),
    ("ARM64 虚拟目标", INDIGO_DARK,
     "Ubuntu 24.04.3 aarch64 rootfs · QEMU-user 8.2.2 · 18/18 目标测试 · 70 项审计 / 0 问题"),
]
y = BY + BH - 0.72
for lab, col, detail in rows:
    txt(c, BX + 0.22, y, lab, 8.0, col, "bold")
    txt(c, BX + 1.27, y, detail, 7.42, BODY)
    y -= 0.235

txt(c, BX + 0.22, BY + 0.145,
    "没有仿：真实相机 RAW/ISP、AE 固件、Wi-Fi 6 与射频、ESR/温升/纹波、AR1 与整机负载。",
    7.25, WARN, "bold")

# ----------------------------------------------------------- bottom right: application target + page map
RX = 7.78
RW = 12.783 - RX
rr(c, RX, BY, RW, BH, INDIGO_FILL, INDIGO_BORDER, lw=1.1, z=1)
pill(c, RX + 0.20, BY + BH - 0.37, 1.04, 0.255, INDIGO, "应用设想", WHITE, 8.1)
txt(c, RX + 1.38, BY + BH - 0.24, "拟选载体：雷鸟创新 X 系列（未采购）", 10.8, INK, "bold", va="center")
txt(c, RX + 0.20, BY + BH - 0.56,
    "公开资料（X3 Pro 示例；非本项目实测）：骁龙 AR1 Gen1 · 4GB+32GB · 12MP+VGA · Wi-Fi6/BLE5.2 · 245mAh",
    6.9, MUTED)
txt(c, RX + 0.20, BY + BH - 0.79,
    "应用链：眼镜取帧 / 显示 → 应用或中继 → GlassID → 识别 / 拒识 → 动作", 8.0, INDIGO_DARK, "bold")
txt(c, RX + 0.20, BY + BH - 1.00,
    "算力落点待定：现有定量模型仅覆盖中继；aarch64 可运行，但 QEMU 无性能结论；AR1 片上识别未测。",
    7.05, WARN, "bold")
txt(c, RX + 0.20, BY + BH - 1.13,
    "关键错位：A2 的 CR2032 / BLE 不是雷鸟 X 的 245mAh / Wi-Fi 6 仿真，不能外推。",
    7.05, WARN, "bold")

c.ax.plot([RX + 0.20, RX + RW - 0.20], [BY + 1.00, BY + 1.00], color=INDIGO_BORDER, lw=0.9, zorder=3)
txt(c, RX + 0.20, BY + 0.915, "拟用页序｜现 17 页 → 23 页（+6，保留 04 占位）", 9.0, INDIGO_DARK, "bold")
plans_left = [
    (14, "03 硬件与仿真（章节）"),
    (15, "总览：三条重点 + 16 项总账"),
    (16, "当前仿真配置（表）"),
    (17, "重点 01 成像：曝光 / 增益策略"),
]
plans_right = [
    (18, "重点 02 通信—供电联合边界"),
    (19, "重点 03 接入层 × ARM64"),
    (20, "走向雷鸟 X：应用闭环与路线"),
    (21, "硬件与仿真｜工作成果目录"),
]
for xx, plans in [(RX + 0.20, plans_left), (RX + 2.52, plans_right)]:
    yy = BY + 0.70
    for num, label in plans:
        txt(c, xx, yy, f"{num}", 7.5, ORANGE_DARK, "bold")
        txt(c, xx + 0.25, yy, label, 7.45, BODY)
        yy -= 0.17

# ------------------------------------------------------------------ footer
txt(c, 0.55, 0.25,
    "说明：这是 03 章节的内容设计蓝图 v1，不是最终上屏页；当前 17 页文件不改。硬件数字均为条件模型或虚拟目标内读数，非实物实测。依据：P1 / P1-C2 / A2 / SIL / ARM64 审计报告与硬件 16 叶目录。",
    7.1, MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
c.save(OUT, pad=0.0)
print("OUT", OUT, OUT.stat().st_size)
