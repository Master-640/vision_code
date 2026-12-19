from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch


KIT = Path.home() / ".dsh" / "skills" / "explainer-diagram-v2" / "scripts"
sys.path.insert(0, str(KIT))
from diagram_kit import Canvas  # noqa: E402


OUT = Path(r"D:\collections2026\大创善后\GlassID_项目框架图_示意.png")
W, H, DPI = 12.0, 5.0, 300

INK = "#003F43"
BODY = "#263C40"
MUTED = "#647574"
ORANGE = "#ED6C00"
ORANGE_DARK = "#AC4700"
TEAL = "#0B766F"
TEAL_DARK = "#075650"
INDIGO = "#364B86"
BG = "#FBF9F4"
WHITE = "#FFFFFF"


def rr(ax, x, y, w, h, fc, ec="none", lw=1.0, r=0.14, z=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def txt(c, x, y, s, size, color=BODY, weight="normal", ha="left", va="top", z=10, **kw):
    return c.text(x, y, s, size=size, color=color, weight=weight, ha=ha, va=va, zorder=z, **kw)


def draw_bust(ax, cx, cy, s=1.0, *, skin="#F0BF97", hair="#1D3440", shirt="#0B766F",
              glasses=False, style="short", blush=True):
    """Flat stylised participant illustration; s=1 is about 1.15 in tall."""
    # Soft contact shadow under each bust.
    ax.add_patch(Ellipse((cx, cy - 0.69 * s), 1.05 * s, 0.16 * s,
                         fc="#17363B", ec="none", alpha=0.07, zorder=2))

    if style == "bob":
        rr(ax, cx - 0.37 * s, cy - 0.36 * s, 0.74 * s, 0.67 * s, hair, r=0.25 * s, z=3)
    elif style == "bun":
        ax.add_patch(Circle((cx + 0.205 * s, cy + 0.335 * s), 0.118 * s,
                            fc=hair, ec="none", zorder=3))
    elif style == "ponytail":
        ax.add_patch(Ellipse((cx + 0.31 * s, cy - 0.08 * s), 0.20 * s, 0.50 * s,
                             angle=-12, fc=hair, ec="none", zorder=3))

    # Shoulders, neck, hair silhouette, ears, and face.
    rr(ax, cx - 0.515 * s, cy - 0.72 * s, 1.03 * s, 0.55 * s, shirt, r=0.225 * s, z=3)
    ax.add_patch(Ellipse((cx - 0.13 * s, cy - 0.51 * s), 0.06 * s, 0.15 * s,
                         angle=16, fc="#FFFFFF", ec="none", alpha=0.32, zorder=4))
    ax.add_patch(Ellipse((cx, cy - 0.20 * s), 0.27 * s, 0.25 * s, fc=skin, ec="none", zorder=4))
    ax.add_patch(Ellipse((cx, cy + 0.058 * s), 0.72 * s, 0.79 * s, fc=hair, ec="none", zorder=4))
    ax.add_patch(Circle((cx - 0.315 * s, cy - 0.015 * s), 0.056 * s, fc=skin, ec="none", zorder=5))
    ax.add_patch(Circle((cx + 0.315 * s, cy - 0.015 * s), 0.056 * s, fc=skin, ec="none", zorder=5))
    ax.add_patch(Ellipse((cx, cy - 0.008 * s), 0.62 * s, 0.73 * s, fc=skin, ec="none", zorder=5))

    # Small fringe and warm facial features.
    ax.add_patch(Ellipse((cx - 0.07 * s, cy + 0.302 * s), 0.41 * s, 0.14 * s,
                         angle=-5, fc=hair, ec="none", zorder=6))
    if blush:
        ax.add_patch(Circle((cx - 0.196 * s, cy - 0.082 * s), 0.048 * s,
                            fc="#E98572", ec="none", alpha=0.24, zorder=6))
        ax.add_patch(Circle((cx + 0.196 * s, cy - 0.082 * s), 0.048 * s,
                            fc="#E98572", ec="none", alpha=0.24, zorder=6))

    for sign in (-1, 1):
        ex, ey = cx + sign * 0.124 * s, cy + 0.058 * s
        ax.add_patch(Ellipse((ex, ey), 0.050 * s, 0.062 * s, fc="#263437", ec="none", zorder=7))
        ax.add_patch(Circle((ex - 0.009 * s, ey + 0.014 * s), 0.009 * s,
                            fc="#FFFFFF", ec="none", zorder=8))
        # Eyebrow: a short gentle arc.
        ax.plot([ex - 0.055 * s, ex + 0.050 * s], [ey + 0.087 * s, ey + 0.094 * s],
                color=hair, lw=0.9, solid_capstyle="round", zorder=7)

    ax.plot([cx - 0.014 * s, cx - 0.022 * s, cx + 0.006 * s],
            [cy - 0.005 * s, cy - 0.060 * s, cy - 0.062 * s],
            color="#CE8C6C", lw=0.9, solid_capstyle="round", zorder=7)
    ax.add_patch(Arc((cx, cy - 0.139 * s), 0.17 * s, 0.088 * s, theta1=195, theta2=345,
                     lw=1.15, color="#8B4439", zorder=7))

    if glasses:
        lens_fill = "#D4F2EE"
        frame = ORANGE_DARK
        for sx in (cx - 0.254 * s, cx + 0.018 * s):
            rr(ax, sx, cy - 0.045 * s, 0.236 * s, 0.153 * s, lens_fill, frame,
               lw=1.65, r=0.045 * s, z=9, alpha=0.82)
        ax.plot([cx - 0.018 * s, cx + 0.018 * s], [cy + 0.058 * s, cy + 0.058 * s],
                color=frame, lw=1.65, solid_capstyle="round", zorder=10)
        ax.plot([cx - 0.254 * s, cx - 0.307 * s], [cy + 0.062 * s, cy + 0.052 * s],
                color=frame, lw=1.45, solid_capstyle="round", zorder=10)
        ax.plot([cx + 0.254 * s, cx + 0.307 * s], [cy + 0.062 * s, cy + 0.052 * s],
                color=frame, lw=1.45, solid_capstyle="round", zorder=10)
        ax.plot([cx + 0.060 * s, cx + 0.118 * s], [cy + 0.075 * s, cy + 0.010 * s],
                color="#FFFFFF", lw=1.05, alpha=0.75, solid_capstyle="round", zorder=11)
        # Tiny side sensor makes the frames read as smart glasses.
        ax.add_patch(Circle((cx + 0.314 * s, cy + 0.071 * s), 0.024 * s,
                            fc=ORANGE, ec=WHITE, lw=0.45, zorder=11))


def draw_avatar(ax, cx, cy, r, *, skin, hair, shirt, style="short"):
    ax.add_patch(Circle((cx, cy), r, fc=shirt, ec="none", zorder=5, alpha=0.92))
    if style == "bob":
        rr(ax, cx - 0.56 * r, cy - 0.54 * r, 1.12 * r, 1.15 * r, hair,
           r=0.40 * r, z=6)
    elif style == "bun":
        ax.add_patch(Circle((cx + 0.40 * r, cy + 0.55 * r), 0.24 * r, fc=hair, ec="none", zorder=6))
    ax.add_patch(Ellipse((cx, cy - 0.36 * r), 1.45 * r, 0.75 * r, fc=shirt, ec="none", zorder=6))
    ax.add_patch(Ellipse((cx, cy + 0.12 * r), 1.04 * r, 1.05 * r, fc=hair, ec="none", zorder=7))
    ax.add_patch(Ellipse((cx, cy - 0.04 * r), 0.82 * r, 1.00 * r, fc=skin, ec="none", zorder=8))
    ax.add_patch(Ellipse((cx - 0.10 * r, cy + 0.38 * r), 0.60 * r, 0.26 * r,
                         angle=-6, fc=hair, ec="none", zorder=9))
    for sign in (-1, 1):
        ax.add_patch(Circle((cx + sign * 0.18 * r, cy + 0.00 * r), 0.037 * r,
                            fc="#253639", ec="none", zorder=10))
    ax.add_patch(Arc((cx, cy - 0.24 * r), 0.26 * r, 0.14 * r, theta1=195, theta2=345,
                     lw=0.8, color="#87453A", zorder=10))


def draw_check(ax, cx, cy, r, color="#FFFFFF", lw=1.7):
    ax.plot([cx - 0.45 * r, cx - 0.10 * r, cx + 0.50 * r],
            [cy + 0.01 * r, cy - 0.35 * r, cy + 0.38 * r],
            color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=12)


def draw_scan_corners(ax, cx, cy, half_w, half_h, length, color, lw=1.45, z=8):
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = cx + sx * half_w, cy + sy * half_h
            ax.plot([px - sx * length, px, px], [py, py, py - sy * length],
                    color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)


c = Canvas(W, H, dpi=DPI, facecolor=BG)
ax = c.ax
ax.set_facecolor(BG)
ax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle="square,pad=0", fc=BG, ec="none", zorder=-20))

# Header: the user-approved problem statement.
ax.add_patch(FancyBboxPatch((0.10, 4.095), 0.046, 0.735,
                            boxstyle="round,pad=0,rounding_size=0.022", fc=ORANGE, ec="none", zorder=5))
txt(c, 0.255, 4.825, "GLASSID  /  从看见一个人，到给出一个可靠回答",
    9.4, ORANGE_DARK, "bold", va="center")
txt(c, 0.255, 4.515,
    "在算力、功耗和内存受限的智能眼镜上，如何仅依靠少量本地注册样本",
    16.6, INK, "bold")
txt(c, 0.255, 4.155,
    "可靠识别身份，并在证据不足时主动暂缓或弃权，避免把不确定候选或陌生人误报为已注册用户？",
    16.6, INK, "bold")

# Three illustrated cards.
m, gap, top, bottom = 0.12, 0.22, 3.72, 0.55
cw = (W - 2 * m - 2 * gap) / 3
ch = top - bottom
xs = [m + i * (cw + gap) for i in range(3)]

cards = [
    dict(num="01", kicker="第一步 · 看见", title="眼镜先看到一个人",
         accent=ORANGE_DARK, tint="#FFF2E6", border="#F0D0B5", body="资源受限的眼镜端，先取到眼前的一帧。",
         out="输入｜眼睛看到的一帧画面"),
    dict(num="02", kicker="第二步 · 比对", title="本地提特征，查少量样本",
         accent=TEAL, tint="#E9F6F2", border="#B6DDD2", body="冻结模型提特征，只和本地少量注册样本比对。",
         out="产出｜候选身份与可靠性证据"),
    dict(num="03", kicker="第三步 · 决断", title="证据够，才报出名字",
         accent=INDIGO, tint="#EEF2FA", border="#C8D3E8", body="先过可靠性门槛；不够再补一帧或弃权。",
         out="输出｜姓名 / 暂缓 / 弃权"),
]

panels = []
for x, d in zip(xs, cards):
    accent, tint, border = d["accent"], d["tint"], d["border"]
    rr(ax, x + 0.015, bottom - 0.035, cw, ch, "#263D48", r=0.19, z=1, alpha=0.05)
    rr(ax, x, bottom, cw, ch, WHITE, "#E5DDD5", 0.9, r=0.18, z=1.5)
    rr(ax, x + 0.20, top - 0.083, cw - 0.40, 0.048, accent, r=0.022, z=2)
    rr(ax, x + 0.19, top - 0.455, 0.48, 0.27, accent, r=0.068, z=2)
    txt(c, x + 0.43, top - 0.320, d["num"], 9.3, WHITE, "bold", ha="center", va="center")
    txt(c, x + 0.78, top - 0.320, d["kicker"], 9.1, accent, "bold", va="center")
    txt(c, x + 0.20, top - 0.565, d["title"], 15.7, INK, "bold")
    ix, iy, iw, ih = x + 0.16, top - 2.43, cw - 0.32, 1.50
    rr(ax, ix, iy, iw, ih, tint, border, 0.9, r=0.115, z=2)
    txt(c, x + 0.215, iy - 0.135, d["body"], 10.0, "#31474D")
    oy, oh = 0.655, 0.285
    rr(ax, x + 0.17, oy, cw - 0.34, oh, tint, "none", r=0.085, z=2)
    ax.add_patch(Circle((x + 0.35, oy + oh / 2), 0.038, fc=accent, ec="none", zorder=3))
    txt(c, x + 0.46, oy + oh / 2, d["out"], 9.7, INK, "bold", va="center")
    panels.append((ix, iy, iw, ih))

# Connectors between stages.
for x in xs[:-1]:
    c.arrow(x + cw + 0.035, 2.01, x + cw + gap - 0.035, 2.01,
            color="#6F8587", lw=1.25, ms=8)

# ---- 01: glasses wearer looking at another person --------------------------
ix, iy, iw, ih = panels[0]
wx, vy = ix + 0.74, iy + 0.805
draw_bust(ax, wx, vy, 0.88, skin="#F2C49F", hair="#203843", shirt=TEAL,
          glasses=True, style="bun")
tx, ty = ix + 2.55, iy + 0.810
draw_scan_corners(ax, tx, ty + 0.015, 0.37, 0.385, 0.105, ORANGE_DARK, lw=1.45, z=3)
draw_bust(ax, tx, ty, 0.84, skin="#E9B48E", hair="#3A3033", shirt="#6B8DA0",
          glasses=False, style="short")
c.arrow(wx + 0.39, iy + 0.80, tx - 0.405, iy + 0.80, color=ORANGE_DARK, lw=1.25, ms=8)
txt(c, wx, iy + 0.080, "佩戴者（示意）", 8.4, ORANGE_DARK, "bold", ha="center", va="center")
txt(c, tx, iy + 0.080, "眼前的人", 8.4, ORANGE_DARK, "bold", ha="center", va="center")

# ---- 02: query face -> local memory with one prototype per identity -------
ix, iy, iw, ih = panels[1]
qx, qy = ix + 0.55, iy + 0.75
draw_scan_corners(ax, qx, qy + 0.015, 0.31, 0.35, 0.085, TEAL, lw=1.25, z=3)
draw_bust(ax, qx, qy, 0.70, skin="#E8B58F", hair="#352F32", shirt="#5B8790",
          glasses=False, style="short")
c.arrow(qx + 0.348, iy + 0.78, qx + 0.61, iy + 0.78, color=TEAL, lw=1.3, ms=8)
txt(c, qx + 0.48, iy + 0.985, "提特征", 7.6, TEAL_DARK, "bold", ha="center", va="center")

gx, gy, gw, gh = ix + 1.48, iy + 0.14, 1.77, 1.16
rr(ax, gx, gy, gw, gh, WHITE, TEAL, lw=1.05, r=0.12, z=3, alpha=0.92)
txt(c, gx + gw / 2, gy + gh - 0.135, "本地记忆库", 8.7, TEAL_DARK, "bold", ha="center", va="center")
av_y, av_r = gy + 0.53, 0.205
personas = [
    (gx + 0.31, "#E4AF8D", "#203843", "#D85B45", "short"),
    (gx + 0.885, "#F0C29E", "#342D39", "#7B6BB0", "bob"),
    (gx + 1.46, "#CF946F", "#252E35", "#D69440", "bun"),
]
for cx, skin, hair, shirt, style in personas:
    ax.add_patch(Circle((cx, av_y), av_r + 0.016, fc=WHITE, ec="none", zorder=4))
    draw_avatar(ax, cx, av_y, av_r, skin=skin, hair=hair, shirt=shirt, style=style)
txt(c, gx + gw / 2, gy + 0.125, "每人 1 个原型", 8.3, TEAL_DARK, "bold", ha="center", va="center")
txt(c, qx, iy + 0.118, "待识别的一帧", 8.4, TEAL_DARK, "bold", ha="center", va="center")

# ---- 03: three visual decisions --------------------------------------------
ix, iy, iw, ih = panels[2]
GREEN, AMBER, SLATE = "#167C4B", "#B06A00", "#596B76"
rows = [
    ("可靠 → 报出姓名（1 帧）", "#E8F7EC", "#A4D8B2", GREEN, "check"),
    ("不够可靠 → 暂缓，再取一帧", "#FFF6DD", "#E8C46B", AMBER, "pause"),
    ("仍不可靠 → 弃权，不报姓名", "#F1F5F7", "#C9D3DB", SLATE, "cross"),
]
row_h, row_gap = 0.345, 0.083
row_x, row_w = ix + 0.105, iw - 0.21
row_top = iy + ih - 0.10
for i, (label, fill, edge, col, symbol) in enumerate(rows):
    ry = row_top - (i + 1) * row_h - i * row_gap
    rr(ax, row_x, ry, row_w, row_h, fill, edge, lw=0.9, r=0.09, z=4)
    cx, cy, r = row_x + 0.235, ry + row_h / 2, 0.112
    ax.add_patch(Circle((cx, cy), r, fc=col, ec="none", zorder=6))
    if symbol == "check":
        draw_check(ax, cx, cy, r, color=WHITE, lw=1.45)
    elif symbol == "pause":
        for dx in (-0.038, 0.038):
            rr(ax, cx + dx - 0.015, cy - 0.050, 0.030, 0.100, WHITE, r=0.012, z=8)
    else:
        ax.plot([cx - 0.044, cx + 0.044], [cy - 0.044, cy + 0.044],
                color=WHITE, lw=1.5, solid_capstyle="round", zorder=8)
        ax.plot([cx - 0.044, cx + 0.044], [cy + 0.044, cy - 0.044],
                color=WHITE, lw=1.5, solid_capstyle="round", zorder=8)
    txt(c, row_x + 0.445, cy, label, 9.45, INK, "bold", va="center")

# Footer boundary note.
ax.add_patch(Circle((0.17, 0.30), 0.031, fc=ORANGE, ec="none", zorder=6))
txt(c, 0.24, 0.30,
    "口径：目标场景与人物为示意；当前证据为 PC 软件原型与条件仿真，智能眼镜实物尚未完成。",
    8.8, MUTED, va="center")

c.save(OUT, pad=0.0)
