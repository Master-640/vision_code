from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyBboxPatch, Rectangle

KIT = Path.home() / ".dsh" / "skills" / "explainer-diagram-v2" / "scripts"
sys.path.insert(0, str(KIT))
from diagram_kit import Canvas  # noqa: E402


OUT = Path(r"D:\collections2026\大创善后\智能眼镜汇报_02软件与算法_设计蓝图.png")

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

GOLD = "#9B6400"
GOLD_FILL = "#FFF9E9"
GOLD_BORDER = "#E3D09E"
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


def pill(c, x, y, w, h, fill, text, color, fs=8.7, ec="none", weight="bold"):
    rr(c, x, y, w, h, fill, ec=ec, lw=1.0, r=0.085, z=5)
    txt(c, x + w / 2, y + h / 2, text, fs, color=color, weight=weight, ha="center", va="center", z=7)


def card(c, x, y, w, h, fill, border):
    rr(c, x + 0.025, y - 0.035, w, h, SHADOW, "none", z=0.6, alpha=0.55)
    rr(c, x, y, w, h, fill, border, lw=1.15, z=1)


c = Canvas(W, H, DPI, facecolor=BG)
c.ax.add_patch(Rectangle((0, H - 0.07), W, 0.07, fc=ORANGE, ec="none", zorder=20))
c.ax.add_patch(Rectangle((0, 0.02), 2.8, 0.035, fc="#F0B475", ec="none", zorder=20))

# Header
txt(c, 0.55, 7.135, "02  /  SOFTWARE & ALGORITHMS  ·  内容设计蓝图", 9.3, ORANGE_DARK, "bold")
txt(c, 12.78, 7.135, "三条技术线  ·  一个效率专题  ·  建议版", 8.9, MUTED, ha="right")
txt(c, 0.55, 6.77, "02  软件与算法｜三条技术线 + 一条效率专题", 25.5, INK, "bold")
txt(c, 0.55, 6.20, "主线：自主设计主链 → 自建压力集 → 单原型库 + 可靠性判定 → 端侧 / 云端验证 → 量化效率",
    10.6, MUTED)

# Opening overview ribbon
rr(c, 0.55, 5.50, 12.233, 0.43, INK, INK, r=0.12, z=2)
pill(c, 0.72, 5.585, 1.42, 0.26, ORANGE, "02-0  开场总览", WHITE, 8.5)
txt(c, 2.32, 5.715, "目录 + 总体结果表：主链 / 鲁棒性 / 原型库与判定 / 端侧与云端 / 效率", 10.0, WHITE, va="center")
txt(c, 12.55, 5.715, "先总后分", 8.7, "#C5D8D5", ha="right", va="center")

# Three technical-line cards
CW = (12.233 - 2 * 0.18) / 3
XS = [0.55, 0.55 + CW + 0.18, 0.55 + 2 * (CW + 0.18)]
R1_Y, R1_H = 3.18, 2.15
R1_TOP = R1_Y + R1_H

# ---- Technical line 01: detection -> alignment -> embedding ----
x = XS[0]
card(c, x, R1_Y, CW, R1_H, ORANGE_FILL, ORANGE_BORDER)
pill(c, x + 0.22, 4.985, 2.32, 0.265, "#FFE7D2", "技术线 01 · 我们的核心成果", ORANGE_DARK, 8.7, ORANGE_BORDER)
txt(c, x + 0.22, 4.955, "检测—对齐—嵌入主链", 15.6, INK, "bold")
txt(c, x + 0.22, 4.575, "自主完成主链设计、对齐与嵌入实现、端到端验证", 9.0, BODY)

stages = [("YuNet 检测", 0.84), ("五点对齐", 0.80), ("MobileFaceNet", 0.97), ("512维", 0.46)]
sx = x + 0.22
sy = 3.91
sh = 0.41
for i, (label, bw) in enumerate(stages):
    last = i == len(stages) - 1
    rr(c, sx, sy, bw, sh, ORANGE_DARK if last else WHITE,
       ORANGE_DARK if last else ORANGE_BORDER, lw=1.0, r=0.08, z=4)
    txt(c, sx + bw / 2, sy + sh / 2, label, 8.6, WHITE if last else ORANGE_DARK,
        "bold", ha="center", va="center", z=7)
    if not last:
        c.arrow(sx + bw + 0.012, sy + sh / 2, sx + bw + 0.135, sy + sh / 2,
                color=ORANGE_DARK, lw=1.35, ms=10)
    sx += bw + 0.15

rr(c, x + 0.22, 3.32, CW - 0.44, 0.38, ORANGE_DARK, ORANGE_DARK, r=0.11, z=4)
txt(c, x + CW / 2, 3.51, "干净集检出 610/610  |  Top-1 99.67%  |  CPU 可运行", 9.25, WHITE,
    "bold", ha="center", va="center", z=7)

# ---- Technical line 02: robustness ----
x = XS[1]
card(c, x, R1_Y, CW, R1_H, TEAL_FILL, TEAL_BORDER)
pill(c, x + 0.22, 4.985, 2.30, 0.265, "#D9EFE9", "技术线 02 · 自建压力集与考察", TEAL_DARK, 8.6, TEAL_BORDER)
txt(c, x + 0.22, 4.955, "鲁棒性：量出失效边界", 15.6, INK, "bold")
txt(c, x + 0.22, 4.575, "FP32 TAR（干净 99.0%）：三类退化各看一个关键转折", 8.9, TEAL_DARK)

robust_rows = [
    ("分辨率", "36.6px：96.7%  →  24.4px：84.6%"),
    ("光照", "单独弱光 96.1%  →  逆光叠加 28.1%"),
    ("运动模糊", "水平拖影 8px：98.4%  →  12px：88.6%"),
]
for i, (lab, val) in enumerate(robust_rows):
    yy = 4.33 - i * 0.255
    txt(c, x + 0.24, yy, lab, 9.05, TEAL_DARK, "bold")
    txt(c, x + 1.08, yy, val, 9.0, BODY)

rr(c, x + 0.22, 3.30, CW - 0.44, 0.34, TEAL_DARK, TEAL_DARK, r=0.11, z=4)
txt(c, x + CW / 2, 3.47, "39 条件 · 23,790 张 · FP32/INT8 · 审计 48,834 项，0 问题",
    8.4, WHITE, "bold", ha="center", va="center", z=7)

# ---- Technical line 03: prototype registry + reliability gate ----
x = XS[2]
card(c, x, R1_Y, CW, R1_H, INDIGO_FILL, INDIGO_BORDER)
pill(c, x + 0.22, 4.985, 1.75, 0.265, "#DFE5F5", "技术线 03 · 自研核心", INDIGO_DARK, 8.7, INDIGO_BORDER)
txt(c, x + 0.22, 4.955, "原型身份库 + 可靠性判定", 15.2, INK, "bold")
txt(c, x + 0.22, 4.59, "自研核心：单原型增量库 + 可解释的拒识层", 9.0, INDIGO_DARK, "bold")

rr(c, x + 0.22, 4.07, CW - 0.44, 0.37, WHITE, INDIGO_BORDER, r=0.09, z=4)
pill(c, x + 0.29, 4.135, 0.53, 0.24, INDIGO_DARK, "存储", WHITE, 8.2)
txt(c, x + 0.94, 4.255, "每身份 1 个 512维原型；不存原图 / 原始嵌入", 8.45, BODY, va="center")

rr(c, x + 0.22, 3.64, CW - 0.44, 0.37, WHITE, INDIGO_BORDER, r=0.09, z=4)
pill(c, x + 0.29, 3.705, 0.53, 0.24, INDIGO_DARK, "判定", WHITE, 8.2)
txt(c, x + 0.94, 3.825, "s1 + m 双证据门：通过才报姓名，否则暂缓 / 弃权", 8.55, BODY, va="center")

txt(c, x + 0.22, 3.405, "自研层：单原型库 + s1, m 可靠性门 → 可拒识、可解释", 8.75, INDIGO_DARK, "bold")

# Bottom row: landing verification + efficiency
B_Y, B_H = 1.57, 1.48
B_TOP = B_Y + B_H
left_w = 5.80
right_x = 0.55 + left_w + 0.18
right_w = 12.233 - left_w - 0.18

# ---- 02-4 landing / compute ----
card(c, 0.55, B_Y, left_w, B_H, SLATE_FILL, SLATE_BORDER)
pill(c, 0.77, 2.71, 1.22, 0.26, SLATE, "02-4  落地验证", WHITE, 8.5)
txt(c, 2.13, 2.84, "Linux/WSL2 已跑通；A4000 完成批量复算", 12.2, INK, "bold", va="center")

# divider
c.ax.plot([0.55 + left_w / 2 + 0.07] * 2, [1.68, 2.57], color=SLATE_BORDER, lw=1.0, zorder=3)

lx = 0.78
rx = 0.55 + left_w / 2 + 0.22
txt(c, lx, 2.565, "本地跨系统  |  Linux/WSL2 x86_64 CPU", 9.2, SLATE, "bold")
txt(c, lx, 2.365, "64/64 测试  ·  Windows/Linux 13/13 一致", 8.75, BODY)
txt(c, lx, 2.18, "similarity / margin 绝对差 = 0.0", 8.75, BODY)
txt(c, lx, 1.995, "Android：未完成（暂无实现 / 运行证据）", 8.45, WARN, "bold")

txt(c, rx, 2.565, "云端复算  |  AutoDL RTX A4000 16 GB", 9.2, SLATE, "bold")
txt(c, rx, 2.365, "CPU 检测 / 对齐  ·  GPU 仅嵌入  ·  batch 256", 8.55, BODY)
txt(c, rx, 2.18, "FP32 39×610 查询  ·  全量 309.8 s", 8.55, BODY)
txt(c, rx, 2.00, "clean 锚点精确复现", 8.55, BODY)
txt(c, rx, 1.835, "CUDA INT8 数值不等价，被拒绝", 8.6, WARN, "bold")

# ---- 02-5 efficiency ----
card(c, right_x, B_Y, right_w, B_H, GOLD_FILL, GOLD_BORDER)
pill(c, right_x + 0.22, 2.71, 1.24, 0.26, "#F5E3AE", "02-5  效率专题", GOLD, 8.5, GOLD_BORDER)
txt(c, right_x + 1.60, 2.84, "体积与库内查找有收益，CPU 端到端提速未成立", 11.85, INK, "bold", va="center")

eff_cols = [
    [
        ("静态 INT8 量化", GOLD, 9.3, "bold"),
        ("体积 -73.0%", INK, 17.0, "bold"),
        ("12.99 -> 3.51 MiB", BODY, 8.7, "normal"),
        ("Top-1 99.67% 持平", BODY, 8.7, "normal"),
        ("CPU 嵌入均值 +117.8%", WARN, 8.45, "bold"),
    ],
    [
        ("结构化通道裁剪", GOLD, 9.3, "bold"),
        ("ONNX -18.05%", INK, 16.1, "bold"),
        ("参数 -18.07% · Top-1 持平", BODY, 8.45, "normal"),
        ("TAR -0.65pp · 均值仅 -2.78%", BODY, 8.25, "normal"),
        ("未证实稳健提速", WARN, 8.45, "bold"),
    ],
    [
        ("原型库只读快照", GOLD, 9.3, "bold"),
        ("解析段 -82.7%", INK, 16.1, "bold"),
        ("0.2711 -> 0.0469 ms（5.78×）", BODY, 8.35, "normal"),
        ("Evidence / Decision 一致", BODY, 8.35, "normal"),
        ("端到端提速未建立", WARN, 8.45, "bold"),
    ],
]
colw = (right_w - 0.46 - 0.24) / 3
for i, lines in enumerate(eff_cols):
    cx = right_x + 0.23 + i * (colw + 0.12)
    if i:
        c.ax.plot([cx - 0.09] * 2, [1.72, 2.62], color=GOLD_BORDER, lw=0.9, zorder=3)
    ys = [2.565, 2.385, 2.105, 1.95, 1.795]
    for (s, col, fs, wt), yy in zip(lines, ys):
        txt(c, cx, yy, s, fs, col, wt)

# Bottom thesis bar
rr(c, 0.55, 0.55, 12.233, 0.72, INK, INK, r=0.14, z=2)
pill(c, 0.73, 0.745, 1.18, 0.30, ORANGE, "全节主张", WHITE, 9.1)
txt(c, 2.08, 0.915,
    "我们的优势：自主设计检测—对齐—嵌入主链，自建鲁棒性考察，自研原型库与可靠性判定；成果可运行、可拒识、可压小、可复算。",
    10.45, WHITE, "bold", va="center")

# Footer note
txt(c, 0.55, 0.255,
    "说明：图为 02 部分的内容设计蓝图，不是最终上屏页。主链采用公开预训练权重，自主完成主链设计、集成与实现；数字来自本地审计报告。",
    7.6, MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
c.save(OUT, pad=0.0)
print("OUT", OUT, OUT.stat().st_size)
