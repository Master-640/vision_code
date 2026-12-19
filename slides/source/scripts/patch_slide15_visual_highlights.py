from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import build_sustech_template as B  # noqa: E402

SRC = WORK / "before_slide15_visual_highlights_20261219.pptx"
OUT = WORK / "draft_slide15_visual_highlights.pptx"

M, CW = B.M, B.CONTENT_W
ORANGE, ORANGE_DARK = B.ORANGE, B.ORANGE_DARK
INK, BODY, MUTED, WHITE = B.INK, B.BODY, B.MUTED, B.WHITE
TEAL = RGBColor(0x0B, 0x76, 0x6F)
TEAL_DARK = RGBColor(0x08, 0x68, 0x5C)
TEAL_FILL = RGBColor(0xEB, 0xF5, 0xF1)
TEAL_BORDER = RGBColor(0xB5, 0xD6, 0xCD)
INDIGO = RGBColor(0x3A, 0x4F, 0x8C)
INDIGO_DARK = RGBColor(0x2B, 0x3D, 0x6D)
INDIGO_FILL = RGBColor(0xF1, 0xF3, 0xFA)
INDIGO_BORDER = RGBColor(0xC9, 0xD2, 0xE8)
SLATE = RGBColor(0x4D, 0x62, 0x6D)
SLATE_FILL = RGBColor(0xEE, 0xF5, 0xF7)
SLATE_BORDER = RGBColor(0xC6, 0xD8, 0xDE)
LAVENDER = RGBColor(0xE8, 0xEC, 0xF7)
BASE_ORANGE = RGBColor(0xF7, 0xC5, 0x9E)
MISSED = RGBColor(0xE4, 0xDF, 0xD9)
LIGHT_LINE = RGBColor(0xE3, 0xE8, 0xE8)


def rect(s, x, y, w, h, fill, line=None, *, rounded=False, radius=0.10, lw=0.8):
    return B.add_rect(s, x, y, w, h, fill, line=line, line_width=lw,
                      rounded=rounded, radius=radius)


def shape(s, kind, x, y, w, h, fill, line=None, *, lw=0.8):
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:
        sh._element.remove(style)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
    return sh


def txt(s, x, y, w, h, text, *, size=11.0, color=BODY, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=B.BODY_FONT):
    return B.add_text(s, x, y, w, h, text, font=font, size=size, bold=bold,
                      color=color, align=align, anchor=anchor)


def multirun(s, x, y, w, h, runs, *, size=18.0, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.MIDDLE, spacing=1.15):
    box = B.new_textbox(s, x, y, w, h, anchor=anchor)
    p = B.paragraph(box.text_frame, first=True, align=align, line_spacing=spacing)
    for text, color, bold, run_size in runs:
        B.set_run(p.add_run(), text, size=run_size or size, bold=bold,
                  color=color)
    return box


def badge(s, x, y, w, h, text, fill, line, text_color, *, size=8.7):
    rect(s, x, y, w, h, fill, line, rounded=True, radius=0.48, lw=0.85)
    txt(s, x, y + 0.005, w, h - 0.01, text, size=size, color=text_color,
        bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def delete_content_shapes(slide):
    for sh in list(slide.shapes)[9:]:
        sh._element.getparent().remove(sh._element)


def draw_imaging(s, x, top):
    """One graphic = one query count: 306 tiles, 252 old passes + 41 rescued."""
    accent, accent_dark = ORANGE, ORANGE_DARK
    panel_y, panel_h = top + 0.87, 2.22
    px, pw = x + 0.20, 3.464
    rect(s, px, panel_y, pw, panel_h, WHITE, B.PEACH_BORDER, rounded=True,
         radius=0.08, lw=0.85)

    ex, ey = x + 0.34, panel_y + 0.11
    txt(s, ex, ey, 1.95, 0.20, "INT8 · 306 张查询图", size=9.4,
        color=accent_dark, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    # 18 × 17 = 306 tiles; order deliberately moves left-to-right in reading order.
    cols, rows = 18, 17
    cell, gap = 0.062, 0.036
    gx, gy = ex, panel_y + 0.42
    for i in range(cols * rows):
        c, r = i % cols, i // cols
        if i < 252:
            fill = BASE_ORANGE
        elif i < 293:
            fill = accent
        else:
            fill = MISSED
        rect(s, gx + c * (cell + gap), gy + r * (cell + gap),
             cell, cell, fill, rounded=True, radius=0.22, lw=0.4)

    # Right-hand callout: old → new, with the rescued count hero-sized.
    rx = x + 2.18
    txt(s, rx, panel_y + 0.115, 1.34, 0.20, "TAR", size=10.0,
        color=MUTED, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, rx - 0.015, panel_y + 0.29, 1.38, 0.66, "+41", size=38,
        color=accent, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, rx, panel_y + 0.985, 1.34, 0.29, "252 → 293", size=16.8,
        color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    # Tiny colour key, one swatch per count; no prose.
    keys = [("原有 252", BASE_ORANGE), ("新增 41", accent), ("漏检 13", MISSED)]
    for i, (label, color) in enumerate(keys):
        ky = panel_y + 1.385 + i * 0.215
        rect(s, rx + 0.01, ky + 0.045, 0.105, 0.105, color, rounded=True,
             radius=0.22, lw=0.25)
        txt(s, rx + 0.17, ky, 1.08, 0.19, label, size=8.8, color=BODY,
            anchor=MSO_ANCHOR.MIDDLE)


def draw_comm_power(s, x, top):
    """Two graphics: wall-clock split for BLE; a full 600 s battery bar."""
    accent, accent_dark = TEAL, TEAL_DARK
    panel_y, panel_h = top + 0.87, 2.22
    px, pw = x + 0.20, 3.464
    rect(s, px, panel_y, pw, panel_h, WHITE, TEAL_BORDER, rounded=True,
         radius=0.08, lw=0.85)
    ix, iw = x + 0.39, 3.085

    txt(s, ix, panel_y + 0.105, 1.55, 0.21, "BLE · 一笔事务", size=9.6,
        color=accent_dark, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, ix + 1.43, panel_y + 0.105, 1.655, 0.21, "墙钟 3.0805 s",
        size=9.6, color=accent_dark, bold=True, align=PP_ALIGN.RIGHT,
        anchor=MSO_ANCHOR.MIDDLE)

    total, busy = 3.0805, 1.7266
    bw = iw * busy / total
    ww = iw - bw
    by = panel_y + 0.385
    rect(s, ix, by, bw, 0.48, accent, rounded=True, radius=0.08, lw=0.4)
    rect(s, ix + bw, by, ww, 0.48, LAVENDER, rounded=True, radius=0.08, lw=0.4)
    # Square off the joint so the two parts read as one bar.
    rect(s, ix + bw - 0.025, by, 0.05, 0.48, accent, lw=0.4)
    txt(s, ix + bw - 0.03, by, 0.06, 0.48, "", size=1, color=WHITE)
    txt(s, ix - 0.015, by, bw + 0.035, 0.48, "射频忙时 1.7266 s", size=10.9,
        color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, ix + bw + 0.005, by, ww - 0.025, 0.48, "等待 1.3539 s", size=9.7,
        color=INDIGO_DARK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Energy is shown as the equation itself, with the result as the hero number.
    ey = panel_y + 0.91
    txt(s, ix, ey, 1.39, 0.38, "20mW × 1.7266s", size=11.5, color=MUTED,
        bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, ix + 1.39, ey - 0.025, 1.70, 0.43, "= 34.53 mJ", size=21.0,
        color=accent_dark, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    rect(s, ix, panel_y + 1.375, iw, 0.010, LIGHT_LINE)
    txt(s, ix, panel_y + 1.445, iw, 0.20, "CR2032 · 按需 + 初满理想缓冲",
        size=9.6, color=accent_dark, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    gy = panel_y + 1.735
    body_w, body_h = 2.075, 0.37
    rect(s, ix, gy, body_w, body_h, accent, rounded=True, radius=0.12, lw=0.6)
    rect(s, ix + body_w + 0.035, gy + 0.105, 0.080, 0.16, accent,
         rounded=True, radius=0.20, lw=0.4)
    txt(s, ix - 0.005, gy + 0.003, body_w + 0.01, body_h - 0.006, "600 s",
        size=12.0, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE)
    txt(s, ix + 2.20, gy - 0.035, 0.865, 0.44, "48/48", size=18.0,
        color=accent_dark, bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


def draw_chip(s, x, y, w, h, label, sublabel, *, main_fill, main_line,
              text_color, sub_color, pin_color):
    pin_w, pin_h, n = 0.070, 0.070, 6
    for i in range(n):
        px = x + 0.16 + i * ((w - 0.32 - pin_w) / (n - 1))
        rect(s, px, y - 0.055, pin_w, pin_h, pin_color, rounded=True,
             radius=0.15, lw=0.3)
        rect(s, px, y + h - 0.015, pin_w, pin_h, pin_color, rounded=True,
             radius=0.15, lw=0.3)
    sh = rect(s, x, y, w, h, main_fill, main_line, rounded=True, radius=0.14,
              lw=1.0)
    txt(s, x, y + 0.095, w, 0.34, label, size=15.2, color=text_color, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, x, y + h - 0.265, w, 0.19, sublabel, size=8.5, color=sub_color,
        bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return sh


def draw_arm64(s, x, top):
    """Same code/weights cross two ISA targets; three checks for three frames."""
    panel_y, panel_h = top + 0.87, 2.22
    px, pw = x + 0.20, 3.464
    rect(s, px, panel_y, pw, panel_h, WHITE, INDIGO_BORDER, rounded=True,
         radius=0.08, lw=0.85)

    chip_y, chip_h, chip_w = panel_y + 0.225, 0.76, 1.24
    left_x, right_x = x + 0.375, x + 2.245
    draw_chip(s, left_x, chip_y, chip_w, chip_h, "x86_64", "Windows",
              main_fill=SLATE_FILL, main_line=SLATE_BORDER, text_color=SLATE,
              sub_color=SLATE, pin_color=SLATE_BORDER)
    draw_chip(s, right_x, chip_y, chip_w, chip_h, "ARM64", "QEMU-user",
              main_fill=INDIGO_DARK, main_line=INDIGO_DARK, text_color=WHITE,
              sub_color=RGBColor(0xD7, 0xDE, 0xF2), pin_color=INDIGO)

    # Equals badge sits exactly in the gap between the two instruction sets.
    cx = x + 1.97
    shape(s, MSO_SHAPE.OVAL, cx - 0.17, chip_y + 0.205, 0.34, 0.34,
          LAVENDER, INDIGO_BORDER, lw=0.8)
    txt(s, cx - 0.17, chip_y + 0.188, 0.34, 0.37, "=", size=20, color=INDIGO_DARK,
        bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Three identical frame checks, then the 3/3 score.
    cy = panel_y + 1.245
    for i in range(3):
        dx = x + 0.49 + i * 0.53
        shape(s, MSO_SHAPE.OVAL, dx, cy, 0.37, 0.37, LAVENDER, INDIGO_BORDER, lw=0.8)
        txt(s, dx, cy - 0.02, 0.37, 0.40, "✓", size=15.5, color=INDIGO_DARK,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, x + 2.24, panel_y + 1.14, 1.18, 0.57, "3/3", size=36.0,
        color=INDIGO_DARK, bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, x + 0.40, panel_y + 1.745, 3.01, 0.24, "3 帧判定一致", size=12.5,
        color=INDIGO_DARK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def patch(src=SRC, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 23
    s = prs.slides[14]
    delete_content_shapes(s)
    assert len(s.shapes) == 9

    title = s.shapes[7]
    assert title.text == "硬件与仿真：三件重点，一本明白账"
    title.text_frame.paragraphs[0].runs[0].text = "硬件与仿真：三个亮点"
    tag = s.shapes[6]
    assert tag.text.replace(" ", "") == "PART03·总览"
    tag.text_frame.paragraphs[0].runs[0].text = "PART 03 · 亮点"

    top, h, gap = 1.985, 4.61, 0.22
    cw = (CW - 2 * gap) / 3
    xs = [M, M + cw + gap, M + 2 * (cw + gap)]
    cards = [
        (B.PEACH_FILL, B.PEACH_BORDER, ORANGE_DARK, ORANGE, "条件仿真"),
        (TEAL_FILL, TEAL_BORDER, TEAL_DARK, TEAL, "条件模型"),
        (INDIGO_FILL, INDIGO_BORDER, INDIGO_DARK, INDIGO_DARK, "虚拟目标"),
    ]
    titles = ["成像闭环", "通信—供电", "接入层\n× ARM64"]
    numbers = ["01", "02", "03"]
    for x, (fill, edge, dark, strong, boundary), label, no in zip(xs, cards, titles, numbers):
        rect(s, x, top, cw, h, fill, edge, rounded=True, radius=0.10, lw=1.0)
        shape(s, MSO_SHAPE.OVAL, x + 0.205, top + 0.185, 0.57, 0.57, strong)
        txt(s, x + 0.205, top + 0.190, 0.57, 0.56, no, size=15.4, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 0.88, top + 0.135, cw - 1.93, 0.67, label, size=19.4, color=INK,
            bold=True, anchor=MSO_ANCHOR.MIDDLE)
        badge(s, x + cw - 1.275, top + 0.265, 1.075, 0.31, boundary, fill, edge,
              dark, size=8.5)

    draw_imaging(s, xs[0], top)
    draw_comm_power(s, xs[1], top)
    draw_arm64(s, xs[2], top)

    # Exactly one sentence per highlight; only key figures get colour.
    sy, sh = top + 3.265, 1.12
    multirun(s, xs[0] + 0.245, sy, cw - 0.49, sh, [
        ("调好曝光—增益，\nINT8 多认回 ", INK, True, 18.2),
        ("41 张", ORANGE_DARK, True, 20.0),
        ("。", INK, True, 18.2),
    ], align=PP_ALIGN.CENTER, spacing=1.16)
    multirun(s, xs[1] + 0.225, sy, cw - 0.45, sh, [
        ("BLE 真正忙的只有 ", INK, True, 18.0),
        ("1.73 秒", TEAL_DARK, True, 19.2),
        ("；\nCR2032 按需供电，\n", INK, True, 18.0),
        ("48/48", TEAL_DARK, True, 19.2),
        (" 组跑满 ", INK, True, 18.0),
        ("600 秒", TEAL_DARK, True, 19.2),
        ("。", INK, True, 18.0),
    ], align=PP_ALIGN.CENTER, spacing=1.08)
    multirun(s, xs[2] + 0.235, sy, cw - 0.47, sh, [
        ("同代码、同权重、同输入，\n", INK, True, 17.2),
        ("x86 与 ", INK, True, 17.2),
        ("ARM64", INDIGO_DARK, True, 18.3),
        ("\n虚拟目标上 ", INK, True, 17.2),
        ("3 帧判定一致", INDIGO_DARK, True, 18.3),
        ("。", INK, True, 17.2),
    ], align=PP_ALIGN.CENTER, spacing=1.16)

    s.notes_slide.notes_text_frame.text = (
        "03 硬件与仿真｜只讲三个亮点。"
        "01 成像：固定模型与查询，只调曝光、数字增益和拖影上限；同一格 e=4、b=8 下，"
        "INT8 的 TAR 从 252/306 升到 293/306，多认回 41 张（+13.40pp）；FP32 从 291 到 300（+9 张）。"
        "代价是 FAR 同时升高（FP32 8→16/304，INT8 4→11/304），B=4 是事后点估计最高，不是普适最优；详见第17页。"
        "02 通信—供电：BLE 代表档为 2M+DLE251、CI15ms、cap6、20mW；一笔事务墙钟 3.0805s＝射频忙 1.7266s＋等待 1.3539s，"
        "20mW×1.7266s＝34.53mJ。CR2032 在按需＋初满理想缓冲的 48/48 个条件里走满 600s；"
        "182mW 连续负载会在175.2s 触 2.0V。不是手机、电芯或整机实测；详见第18页。"
        "03 接入层×ARM64：Windows x86_64 与 Ubuntu 24.04.3 aarch64 QEMU-user 8.2.2 用户态虚拟目标，"
        "同代码、同权重、同输入，3 帧判定一致；目标测试18/18、Windows全仓92/92、独立审计70项0问题；"
        "最大 Δsim 3.09e-5、Δmargin 5.11e-5。QEMU-user 不是 Android、AR1、真实 ARM 开发板或眼镜，也不作性能结论；详见第19页。"
        "以上均为条件仿真或虚拟目标中的亮点，不代表实物验收；细节与边界见第16–21页。"
    )
    prs.save(out)
    return out


if __name__ == "__main__":
    print(patch())
