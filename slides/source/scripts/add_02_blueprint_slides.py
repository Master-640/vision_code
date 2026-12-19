from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import build_sustech_template as B  # noqa: E402


SRC = WORK / "before_add_02_blueprint_pages_20261219.pptx"
OUT = WORK / "draft_02_blueprint_stage.pptx"
CHART = WORK / "02_robustness_three_axes.png"

WHITE = B.WHITE
INK = B.INK
BODY = B.BODY
MUTED = B.MUTED
ORANGE = B.ORANGE
ORANGE_DARK = B.ORANGE_DARK
PEACH_FILL = B.PEACH_FILL
PEACH_BORDER = B.PEACH_BORDER
M = B.M
CW = B.CONTENT_W

TEAL_DARK = RGBColor(0x08, 0x68, 0x5C)
TEAL_FILL = RGBColor(0xEB, 0xF5, 0xF1)
TEAL_BORDER = RGBColor(0xB5, 0xD6, 0xCD)
GREEN_FILL = RGBColor(0xE7, 0xF5, 0xEC)
GREEN_BORDER = RGBColor(0x9F, 0xCF, 0xB6)
INDIGO_DARK = RGBColor(0x2B, 0x3D, 0x6D)
INDIGO_FILL = RGBColor(0xF1, 0xF3, 0xFA)
INDIGO_BORDER = RGBColor(0xC9, 0xD2, 0xE8)
BLUE_DARK = RGBColor(0x2F, 0x5B, 0x82)
BLUE_FILL = RGBColor(0xEE, 0xF4, 0xF8)
BLUE_BORDER = RGBColor(0xC1, 0xD6, 0xE3)
GOLD_DARK = RGBColor(0x8B, 0x5B, 0x00)
GOLD_FILL = RGBColor(0xFF, 0xF9, 0xEA)
GOLD_BORDER = RGBColor(0xE3, 0xD0, 0x9B)
AMBER_FILL = RGBColor(0xFF, 0xF1, 0xD7)
AMBER_BORDER = RGBColor(0xE5, 0xC7, 0x8C)
WARN = RGBColor(0xA3, 0x3D, 0x24)
NEUTRAL_FILL = RGBColor(0xF3, 0xF6, 0xF7)
NEUTRAL_BORDER = RGBColor(0xD1, 0xDB, 0xDF)
SLATE = RGBColor(0x4D, 0x62, 0x6D)


def rect(slide, x, y, w, h, fill, line=None, *, rounded=True, radius=0.10, line_width=1.0):
    return B.add_rect(slide, x, y, w, h, fill, line=line, rounded=rounded,
                      radius=radius, line_width=line_width)


def txt(slide, x, y, w, h, text, *, size=12, color=BODY, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=B.BODY_FONT, spacing=1.0):
    return B.add_text(slide, x, y, w, h, text, font=font, size=size, bold=bold,
                      color=color, align=align, anchor=anchor, line_spacing=spacing)


def lines(slide, x, y, w, h, items, *, size=12, color=BODY, bold=False,
          align=PP_ALIGN.LEFT, spacing=1.0):
    box = B.add_lines(slide, x, y, w, h, items, size=size, bold=bold, color=color,
                      line_spacing=spacing)
    for p in box.text_frame.paragraphs:
        p.alignment = align
    return box


def right_arrow(slide, x, y, w, h, color=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color or ORANGE
    sh.line.fill.background()
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:
        sh._element.remove(style)
    return sh


def down_arrow(slide, x, y, w, h, color=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color or INDIGO_DARK
    sh.line.fill.background()
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:
        sh._element.remove(style)
    return sh


def note_bar(slide, y, h, label, text, *, fill, border, label_color, text_color,
             text_size=9.8, label_w=0.8, text_delta=0.94, accent=None):
    rect(slide, M, y, CW, h, fill, border, radius=0.13)
    rect(slide, M + 0.006, y + 0.105, 0.066, h - 0.21, accent or label_color, rounded=False, radius=0)
    txt(slide, M + 0.21, y, label_w, h, label, size=10.2, bold=True, color=label_color,
        anchor=MSO_ANCHOR.MIDDLE)
    txt(slide, M + text_delta, y + 0.025, CW - text_delta - 0.16, h - 0.05, text,
        size=text_size, color=text_color, bold=False, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)


# ---------------------------------------------------------------------------
# 8. Detection -> alignment -> embedding
# ---------------------------------------------------------------------------
def slide_main_chain(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(
        s, tag="PART 02 · 技术线 01",
        title="检测—对齐—嵌入：我们自主设计的感知主链",
        page_no=page_no, tag_w=2.43,
    )
    B.takeaway(
        s, 1.975, "核心成果",
        "自主设计并实现从检测、对齐到 512 维身份向量的完整主链；核心留出集检出 610/610、Top-1 99.67%。",
        h=0.56, label_w=1.15, text_x_delta=1.50, text_size=12.2,
    )

    top, h, gap = 2.78, 1.80, 0.32
    w = (CW - 3 * gap) / 4
    stages = [
        ("YuNet 检测", "输出：框 + 5 个关键点 + 置信度",
         ["YuNet 一次前向给出检测结果", "输入为任意尺寸 BGR 图像"]),
        ("五点对齐", "5 点相似变换 → 112×112",
         ["按五官关键点估计对齐变换", "相似变换失败时回退仿射"]),
        ("MobileFaceNet 嵌入", "MobileFaceNet → 512 维特征",
         ["冻结权重，不训练、不微调", "ONNX Runtime CPU 推理"]),
        ("L2 归一化", "L2 归一化 → 单位向量",
         ["模长归一到 1，可直接比较", "作为原型库与检索的统一输入"]),
    ]
    for i, (name, summary, detail) in enumerate(stages):
        x = M + i * (w + gap)
        rect(s, x, top, w, h, WHITE, PEACH_BORDER, radius=0.11)
        B.add_pill(s, x + 0.22, top + 0.19, 0.44, f"{i + 1:02d}", h=0.30, size=10.2, fill=ORANGE)
        txt(s, x + 0.76, top + 0.17, w - 0.95, 0.32, name, size=12.1, bold=True,
            color=INK, anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 0.22, top + 0.64, w - 0.44, 0.42, summary, size=10.0, bold=True,
            color=ORANGE_DARK)
        lines(s, x + 0.22, top + 1.10, w - 0.44, 0.57, detail, size=9.25, color=BODY, spacing=1.08)
        if i < 3:
            right_arrow(s, x + w + 0.075, top + 0.82, 0.17, 0.19)

    stats = [
        ("610/610", "核心留出集 clean 检出"),
        ("99.67%", "留出集 Top-1 · 305/306"),
        ("512 维", "L2 归一化 · 模长 = 1"),
        ("3.4M", "嵌入主干参数量 · FP32 12.99 MiB"),
    ]
    sy, sh = 4.98, 0.96
    for i, (value, label) in enumerate(stats):
        x = M + i * (w + gap)
        rect(s, x, sy, w, sh, RGBColor(0xFF, 0xFA, 0xF4), PEACH_BORDER, radius=0.12)
        rect(s, x + 0.20, sy + 0.22, 0.055, sh - 0.44, ORANGE, rounded=False, radius=0)
        txt(s, x + 0.37, sy + 0.10, w - 0.55, 0.40, value, size=21.4, bold=True, color=INK,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 0.37, sy + 0.56, w - 0.53, 0.25, label, size=8.65, color=MUTED)

    B.takeaway(
        s, 6.10, "设计归属",
        "我们完成主链选型、五点对齐与嵌入实现、统一输入输出和端到端验证；YuNet / MobileFaceNet 为公开预训练权重，冻结不微调。",
        h=0.58, label_w=1.02, text_x_delta=1.37, text_size=10.4,
    )
    s.notes_slide.notes_text_frame.text = (
        "02-技术线01：检测—对齐—嵌入主链。依据：README.md L15-L24、L34；"
        "YuNet输出框+5关键点+置信度，五点相似变换对齐112×112，MobileFaceNet输出512维L2归一化嵌入；"
        "clean检出610/610、闭环Top-1 305/306=99.67%；基线嵌入主干3.4M参数、FP32 ONNX 12.99 MiB，CPU ONNX Runtime可运行。"
        "设计归属：模型权重来自公开预训练；自主完成主链选型、五点对齐/嵌入实现、输入输出规范、统一接口与端到端验证。"
    )
    return s


# ---------------------------------------------------------------------------
# 9. Robustness
# ---------------------------------------------------------------------------
def slide_robustness(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(
        s, tag="PART 02 · 技术线 02",
        title="鲁棒性考察：量出模型的工作区与失效边界",
        page_no=page_no, tag_w=2.43,
    )
    B.takeaway(
        s, 1.975, "考察结论",
        "自建 39 个条件、23,790 张退化图；把干净集的 99.67% 扩展成三条可定位的工作区与失效边界。",
        h=0.55, label_w=1.15, text_x_delta=1.50, text_size=12.4,
    )
    iw, ih = Image.open(CHART).size
    pic_w = CW
    pic_h = pic_w * ih / iw
    s.shapes.add_picture(str(CHART), Inches(M), Inches(2.64), width=Inches(pic_w), height=Inches(pic_h))
    bottom_band_y = 2.64 + pic_h + 0.12
    B.takeaway(
        s, bottom_band_y, "可用边界",
        "FP32 在 36.6px 时 TAR 96.7%；单独弱光 96.1%；水平拖影 8px 为 98.4%。但 24.4px 降至 84.6%，逆光叠加仅 28.1%，12px 拖影 88.6%。",
        h=0.56, label_w=1.15, text_x_delta=1.50, text_size=10.5,
    )
    txt(s, M, bottom_band_y + 0.69, CW, 0.23,
        "数据：39 条件 × 610 = 23,790 张；FP32 / INT8 双口径；独立审计 48,834 项、0 问题。全部为数字条件退化仿真，非相机、米制距离或眼镜实测。",
        size=8.2, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "02-技术线02：鲁棒性考察（P1成像退化，描述性，不设性能通过线）。"
        "数据与数值：docs/imaging_p1_report_20261219.md；outputs/imaging_p1_20261219/summary.csv。"
        "39条件含clean：1 clean+9分辨率+6弱光+12逆光+11运动档，每条件610张，共23,790；FP32/INT8双口径；独立审计48,834项0问题。"
        "关键点：分辨率s=0.30/等效框高36.6px，检出610/610，FP32 TAR96.7%；s=0.20/24.4px，检出597，TAR84.6%；s=0.15/18.3px，检出439，TAR45.4%。"
        "弱光e=5：检出608，FP32 TAR96.1%、INT8 89.2%；逆光e=4,g=30%：检出306，FP32 TAR28.1%、INT8 10.8%。"
        "水平运动模糊8px：FP32 TAR98.4%；12px：88.6%；24px：16.0%。方向探针L=16px：0°/45°/90° TAR 69.9%/51.0%/35.0%。"
        "边界：数字退化条件仿真，不是实际照度、镜头、米制距离或眼镜实测；不当作通过/失败验收线。"
    )
    return s


# ---------------------------------------------------------------------------
# 10. Prototype library + reliability
# ---------------------------------------------------------------------------
def slide_prototype(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(
        s, tag="PART 02 · 技术线 03",
        title="原型身份库：每人只留一个原型，证据不足不报姓名",
        page_no=page_no, tag_w=2.43,
    )
    B.takeaway(
        s, 1.975, "自研核心",
        "用最高相似度 s1 和候选间隔 m = s1 − s2 双证据判定：证据够才输出姓名，不足则主动暂缓或弃权。",
        h=0.56, label_w=1.15, text_x_delta=1.50, text_size=12.5,
    )

    top, ph = 2.63, 3.36
    xl, wl = M, 5.82
    gap = 0.22
    xr = xl + wl + gap
    wr = M + CW - xr
    rect(s, xl, top, wl, ph, INDIGO_FILL, INDIGO_BORDER, radius=0.12)
    rect(s, xr, top, wr, ph, INDIGO_FILL, INDIGO_BORDER, radius=0.12)

    # Left: enrollment and storage
    txt(s, xl + 0.24, top + 0.16, wl - 0.48, 0.32,
        "A  注册与建库：从注册嵌入到 1 个原型", size=13.2, bold=True, color=INDIGO_DARK)
    fy, fh = top + 0.75, 0.72
    bw = (wl - 0.48 - 2 * 0.17) / 3
    flow = [
        ("逐张归一化", "e1, e2, ... → L2"),
        ("均值 + 再归一化", "p_i = Normalize(mean)"),
        ("SQLite：1 行/身份", "p_i（512 维）+ 计数"),
    ]
    for i, (head, sub) in enumerate(flow):
        bx = xl + 0.24 + i * (bw + 0.17)
        rect(s, bx, fy, bw, fh, WHITE, INDIGO_BORDER, radius=0.10)
        txt(s, bx + 0.05, fy + 0.10, bw - 0.10, 0.25, head, size=9.45, bold=True,
            color=INDIGO_DARK, align=PP_ALIGN.CENTER)
        txt(s, bx + 0.05, fy + 0.40, bw - 0.10, 0.23, sub, size=8.45, color=BODY,
            align=PP_ALIGN.CENTER)
        if i < 2:
            right_arrow(s, bx + bw + 0.044, fy + 0.28, 0.085, 0.14, INDIGO_DARK)

    by = fy + fh + 0.19
    bullets = [
        "•  每身份只存 1 个 512 维归一化原型与观测计数，不存来源图或逐次原始嵌入。",
        "•  再次注册：新嵌入按增量均值并入同一行；旧 face_entries 自动合并迁移。",
        "•  查询为“原型矩阵 × 查询向量”乘法，库规模随身份数增长，不随注册照片数增长。",
    ]
    for i, text in enumerate(bullets):
        txt(s, xl + 0.24, by + i * 0.36, wl - 0.48, 0.29, text, size=9.35, color=BODY)
    ry = top + 2.70
    rect(s, xl + 0.24, ry, wl - 0.48, 0.47, RGBColor(0xE1, 0xE8, 0xF7), None, radius=0.11)
    txt(s, xl + 0.35, ry, wl - 0.70, 0.47, "结果：1 个身份 = 1 个原型；库大小按身份数增长。",
        size=9.5, bold=True, color=INDIGO_DARK, anchor=MSO_ANCHOR.MIDDLE)

    # Right: query and reliability gate
    txt(s, xr + 0.24, top + 0.16, wr - 0.48, 0.32,
        "B  查询与判定：证据够，才报出姓名", size=13.2, bold=True, color=INDIGO_DARK)
    qy, qh = top + 0.73, 0.42
    rect(s, xr + 0.24, qy, wr - 0.48, qh, WHITE, INDIGO_BORDER, radius=0.10)
    txt(s, xr + 0.35, qy, wr - 0.70, qh,
        "查询 x  →  与全部原型算余弦  →  最高分 s1、次高分 s2  →  m = s1 − s2",
        size=9.25, color=BODY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    gy, gh = qy + qh + 0.13, 0.65
    rect(s, xr + 0.24, gy, wr - 0.48, gh, RGBColor(0xDC, 0xE4, 0xF5), INDIGO_BORDER, radius=0.11)
    txt(s, xr + 0.35, gy + 0.06, wr - 0.70, 0.29,
        "双证据门：s1 ≥ τ 且 m ≥ γ", size=13.1, bold=True, color=INDIGO_DARK,
        align=PP_ALIGN.CENTER)
    txt(s, xr + 0.35, gy + 0.36, wr - 0.70, 0.22,
        "s1＝最高相似度；m＝领先第二名的幅度；门限只在校准集选。",
        size=8.5, color=BODY, align=PP_ALIGN.CENTER)

    by2, bh = gy + gh + 0.32, 0.85
    bw2 = (wr - 0.48 - 0.16) / 2
    bx1 = xr + 0.24
    bx2 = bx1 + bw2 + 0.16
    down_arrow(s, bx1 + bw2 / 2 - 0.065, gy + gh + 0.055, 0.13, 0.19, TEAL_DARK)
    down_arrow(s, bx2 + bw2 / 2 - 0.065, gy + gh + 0.055, 0.13, 0.19, ORANGE_DARK)
    rect(s, bx1, by2, bw2, bh, GREEN_FILL, GREEN_BORDER, radius=0.11)
    txt(s, bx1 + 0.12, by2 + 0.08, bw2 - 0.24, 0.26, "通过 → IDENTIFIED", size=10.1,
        bold=True, color=TEAL_DARK, align=PP_ALIGN.CENTER)
    txt(s, bx1 + 0.12, by2 + 0.39, bw2 - 0.24, 0.36,
        "输出姓名：最高分与领先幅度都过门", size=8.8, color=BODY, align=PP_ALIGN.CENTER)
    rect(s, bx2, by2, bw2, bh, AMBER_FILL, AMBER_BORDER, radius=0.11)
    txt(s, bx2 + 0.12, by2 + 0.08, bw2 - 0.24, 0.26, "未通过 → 不报姓名", size=10.1,
        bold=True, color=ORANGE_DARK, align=PP_ALIGN.CENTER)
    lines(s, bx2 + 0.13, by2 + 0.37, bw2 - 0.26, 0.44, [
        "当前 HTTP 单帧：直接 ABSTAIN",
        "两帧协议：先暂缓，融合重判仍不足才弃权",
    ], size=8.05, color=BODY)

    note_bar(
        s, 6.12, 0.57, "口径",
        "DEFER（暂缓取第 2 帧）为概念／离线协议；当前本机回环 HTTP 入口固定 max_frames=1，首帧未过即 ABSTAIN；Decision.state 只有 identified / abstain。",
        fill=NEUTRAL_FILL, border=NEUTRAL_BORDER, label_color=INDIGO_DARK,
        text_color=BODY, text_size=9.45, label_w=0.58, text_delta=0.93, accent=INDIGO_DARK,
    )
    s.notes_slide.notes_text_frame.text = (
        "02-技术线03：自研原型身份库与可靠性判定。依据：README.md L18-L24，src/face_demo/registry.py、resolver.py。"
        "SQLite identity_profiles表：name主键、embedding BLOB（归一化512维原型）、observations计数、updated_at；"
        "增量更新 p=Normalize((old*(count-1)+e)/count)；不存source图和原始嵌入。旧face_entries在打开时合并迁移后删除。"
        "查询先对原型矩阵做gallery @ x，取s1,s2，m=s1-s2；首帧门s1>=tau且m>=gamma通过则identified；否则按max_frames。"
        "重要边界：代码Decision.state只有identified/abstain；两帧只是resolver/离线协议可传入第二帧，并由调用方提供；当前回环HTTP入口固定max_frames=1，没有自动暂缓取帧闭环。"
    )
    return s


# ---------------------------------------------------------------------------
# 11. Linux/WSL2 + A4000
# ---------------------------------------------------------------------------
def slide_landing(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(
        s, tag="PART 02 · 落地验证",
        title="落地验证：Linux/WSL2 已跑通，A4000 完成批量复算",
        page_no=page_no, tag_w=2.24,
    )
    B.takeaway(
        s, 1.975, "验证定位",
        "同一套 GlassID 软件：Linux/WSL2 验证功能与数值一致，A4000 承担 39×610 条 FP32 批量复算算力。",
        h=0.55, label_w=1.15, text_x_delta=1.50, text_size=12.3,
    )

    top, ph = 2.64, 3.42
    xl, wl, gap = M, 5.76, 0.18
    xr = xl + wl + gap
    wr = M + CW - xr
    rect(s, xl, top, wl, ph, TEAL_FILL, TEAL_BORDER, radius=0.12)
    rect(s, xr, top, wr, ph, BLUE_FILL, BLUE_BORDER, radius=0.12)

    # Left: Linux / WSL2
    B.add_pill(s, xl + 0.24, top + 0.18, 1.53, "A  本地跨系统", h=0.30, size=10.0, fill=TEAL_DARK)
    txt(s, xl + 0.24, top + 0.58, wl - 0.48, 0.36,
        "Windows 与 Linux/WSL2：同一引擎，数值一致", size=13.8, bold=True, color=INK)
    txt(s, xl + 0.24, top + 0.99, wl - 0.48, 0.23,
        "Ubuntu 24.04 LTS · WSL2 · x86_64 CPU · Python 3.12.3", size=9.0, color=TEAL_DARK)

    sy, sh = top + 1.37, 0.82
    sw = (wl - 0.48 - 2 * 0.10) / 3
    vals = [("64/64", "Linux 测试通过"), ("13/13", "跨系统对照一致"), ("0.0", "similarity / margin 差")]
    for i, (v, lab) in enumerate(vals):
        sx = xl + 0.24 + i * (sw + 0.10)
        rect(s, sx, sy, sw, sh, WHITE, TEAL_BORDER, radius=0.10)
        txt(s, sx + 0.05, sy + 0.08, sw - 0.10, 0.34, v, size=19.5, bold=True, color=INK,
            align=PP_ALIGN.CENTER)
        txt(s, sx + 0.05, sy + 0.48, sw - 0.10, 0.23, lab, size=8.4, color=MUTED,
            align=PP_ALIGN.CENTER)
    txt(s, xl + 0.24, sy + sh + 0.13, wl - 0.48, 0.23,
        "3 身份 HTTP 冒烟通过；类别、身份、帧数与原因一致，含 1 条弃权。",
        size=9.05, color=BODY)
    rect(s, xl + 0.24, top + ph - 0.49, wl - 0.48, 0.34, AMBER_FILL, AMBER_BORDER, radius=0.09)
    txt(s, xl + 0.38, top + ph - 0.49, wl - 0.70, 0.34,
        "边界：Android、ARM/NPU、真机与眼镜整机当前未验证。", size=9.2, bold=True,
        color=ORANGE_DARK, anchor=MSO_ANCHOR.MIDDLE)

    # Right: AutoDL RTX A4000
    B.add_pill(s, xr + 0.24, top + 0.18, 1.32, "B  云端算力", h=0.30, size=10.0, fill=BLUE_DARK)
    txt(s, xr + 0.24, top + 0.58, wr - 0.48, 0.36,
        "AutoDL RTX A4000 16 GB：FP32 批量复算", size=14.0, bold=True, color=INK)
    txt(s, xr + 0.24, top + 0.99, wr - 0.48, 0.23,
        "驱动 595.71.05 · ORT-GPU 1.22.0 · cuDNN 9.10.2.21 · CPU 6核", size=8.9, color=BLUE_DARK)
    txt(s, xr + 0.24, top + 1.24, wr - 0.48, 0.23,
        "CPU：YuNet 检测 / 五点对齐；GPU：仅 MobileFaceNet 嵌入（batch 256）", size=8.9, color=BODY)

    sy2, sh2 = top + 1.55, 0.78
    sw2 = (wr - 0.48 - 2 * 0.10) / 3
    vals2 = [("23,790", "FP32 查询（39×610）"), ("309.8 s", "全量耗时（含预热）"), ("24,417", "独立审计项，0 问题")]
    for i, (v, lab) in enumerate(vals2):
        sx = xr + 0.24 + i * (sw2 + 0.10)
        rect(s, sx, sy2, sw2, sh2, WHITE, BLUE_BORDER, radius=0.10)
        txt(s, sx + 0.05, sy2 + 0.07, sw2 - 0.10, 0.34, v, size=18.6, bold=True, color=INK,
            align=PP_ALIGN.CENTER)
        txt(s, sx + 0.05, sy2 + 0.46, sw2 - 0.10, 0.23, lab, size=8.3, color=MUTED,
            align=PP_ALIGN.CENTER)
    txt(s, xr + 0.24, sy2 + sh2 + 0.11, wr - 0.48, 0.22,
        "实际检出并嵌入 22,439 条；clean 锚点精确复现主结果。", size=9.0, color=BODY)
    txt(s, xr + 0.24, sy2 + sh2 + 0.35, wr - 0.48, 0.22,
        "Top-1 305/306 · TAR 303/306 · FAR 16/304 · 检出 610/610", size=9.0, bold=True, color=INK)
    rect(s, xr + 0.24, top + ph - 0.49, wr - 0.48, 0.34, AMBER_FILL, AMBER_BORDER, radius=0.09)
    txt(s, xr + 0.38, top + ph - 0.49, wr - 0.70, 0.34,
        "CUDA INT8 被拒绝：余弦最低 0.9589，标签不一致 56/610。", size=9.0, bold=True,
        color=WARN, anchor=MSO_ANCHOR.MIDDLE)

    note_bar(
        s, 6.20, 0.55, "口径",
        "FP32 GPU 与 CPU 权威的定性边界一致；少量边界查询有微差，统计仍以 CPU P1 全量为准。本轮不训练、不是眼镜端或硬件实测。",
        fill=NEUTRAL_FILL, border=NEUTRAL_BORDER, label_color=BLUE_DARK,
        text_color=BODY, text_size=9.45, label_w=0.58, text_delta=0.93, accent=BLUE_DARK,
    )
    s.notes_slide.notes_text_frame.text = (
        "02-落地验证：Linux/WSL2与A4000。依据：docs/linux_wsl_edge_report_20261218.md；README.md L210-L217；"
        "docs/gpu_imaging_p1_replication_20261219.md。Linux: Ubuntu24.04 WSL2 x86_64 CPU，Linux测试64/64，跨系统13/13一致，"
        "similarity与margin绝对差0.0；3身份HTTP冒烟：health200、3次identify200、未知路由404；含一个abstain。"
        "Android、ARM/NPU、真机、眼镜整机未做。GPU: AutoDL NVIDIA RTX A4000 16GB(16376MiB)，driver595.71.05，"
        "Python3.12.3、onnxruntime-gpu1.22.0、cuDNN9.10.2.21；CPU做YuNet检测/五点对齐，GPU batch256仅嵌入；"
        "39条件×610=23,790条FP32查询，实际检出并嵌入22,439；全量309.8s含预热。clean精确复现Top-1 305/306、TAR303/306、FAR16/304、检出610/610。"
        "独立审计24,417项0问题。CPU权威：GPU FP32少数边界查询差1个计数。CUDA INT8被拒绝：min cosine0.9589，Top-1标签56/610不同。"
    )
    return s


# ---------------------------------------------------------------------------
# 12. Efficiency
# ---------------------------------------------------------------------------
def slide_efficiency(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(
        s, tag="PART 02 · 效率专题",
        title="效率：体积与库内检索有收益，CPU 端到端提速未成立",
        page_no=page_no, tag_w=2.40,
    )
    B.takeaway(
        s, 1.975, "一句话结论",
        "模型体积 −73.0% 且 Top-1 持平，原型库解析段中位时延 −82.7%；但 CPU 端到端提速未成立。",
        h=0.56, label_w=1.15, text_x_delta=1.50, text_size=12.05,
    )

    top, h, gap = 2.66, 3.31, 0.17
    w = (CW - 2 * gap) / 3
    xs = [M + i * (w + gap) for i in range(3)]
    for x in xs:
        rect(s, x, top, w, h, GOLD_FILL, GOLD_BORDER, radius=0.12)

    def card_header(x, num, title, subtitle):
        B.add_pill(s, x + 0.24, top + 0.18, 0.44, num, h=0.30, size=10.2, fill=GOLD_DARK)
        txt(s, x + 0.79, top + 0.16, w - 1.00, 0.32, title, size=13.4, bold=True, color=INK,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 0.24, top + 0.56, w - 0.48, 0.22, subtitle, size=8.65, color=MUTED)

    # --- Card 01: static INT8 ---
    x = xs[0]
    card_header(x, "01", "静态 INT8 量化", "MobileFaceNet · 静态 QDQ · 校准集 1,220 张")
    txt(s, x + 0.24, top + 0.83, w - 0.46, 0.55, "−73.0%", size=29.5, bold=True, color=INK)
    txt(s, x + 2.13, top + 1.01, w - 2.30, 0.29, "模型体积", size=10.6, bold=True, color=TEAL_DARK)
    txt(s, x + 0.25, top + 1.35, w - 0.50, 0.23,
        "FP32 12.99 → INT8 3.51 MiB", size=9.6, color=BODY)
    B.add_rect(s, x + 0.24, top + 1.66, w - 0.48, 0.009, B.HAIRLINE)
    txt(s, x + 0.24, top + 1.76, w - 0.48, 0.22,
        "Top-1：305/306 → 305/306（持平）", size=9.1, color=BODY)
    txt(s, x + 0.24, top + 2.04, w - 0.48, 0.22,
        "TAR：303/306 → 301/306（−0.65 pp）", size=9.1, color=BODY)
    txt(s, x + 0.24, top + 2.35, w - 0.48, 0.44,
        "CPU 单图嵌入均值：34.03 → 74.13 ms（+117.8%）", size=9.25, bold=True, color=WARN)
    rect(s, x + 0.24, top + 2.88, w - 0.48, 0.29, RGBColor(0xFF, 0xE8, 0xBD), AMBER_BORDER, radius=0.15)
    txt(s, x + 0.24, top + 2.88, w - 0.48, 0.29, "能写：省体积   |   不能写：CPU 提速",
        size=8.75, bold=True, color=ORANGE_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # --- Card 02: structured pruning ---
    x = xs[1]
    card_header(x, "02", "结构化通道裁剪", "embedding-head 64→40 · 不重训练")
    txt(s, x + 0.24, top + 0.86, w / 2 - 0.28, 0.45, "−18.05%", size=22.2, bold=True, color=INK)
    txt(s, x + w / 2 + 0.02, top + 0.86, w / 2 - 0.26, 0.45, "−18.07%", size=22.2, bold=True, color=INK)
    txt(s, x + 0.24, top + 1.30, w / 2 - 0.27, 0.23, "ONNX 文件体积", size=8.9, color=MUTED)
    txt(s, x + w / 2 + 0.02, top + 1.30, w / 2 - 0.26, 0.23, "参数量", size=8.9, color=MUTED)
    txt(s, x + 0.25, top + 1.62, w - 0.50, 0.23,
        "ONNX 12.99 → 10.64 MiB · 参数 3.40M → 2.79M", size=8.55, color=BODY)
    B.add_rect(s, x + 0.24, top + 1.89, w - 0.48, 0.009, B.HAIRLINE)
    txt(s, x + 0.24, top + 1.98, w - 0.48, 0.23,
        "Top-1：305/306 → 305/306（持平）", size=9.0, color=BODY)
    txt(s, x + 0.24, top + 2.25, w - 0.48, 0.23,
        "TAR：303/306 → 301/306（−0.65 pp）", size=9.0, color=BODY)
    txt(s, x + 0.24, top + 2.53, w - 0.48, 0.36,
        "嵌入均值：10.23 → 9.95 ms（−2.78%）\n同轮配对测试，方差大，不能确认稳健提速",
        size=8.5, color=BODY, spacing=1.03)
    rect(s, x + 0.24, top + 2.88, w - 0.48, 0.29, RGBColor(0xFF, 0xE8, 0xBD), AMBER_BORDER, radius=0.15)
    txt(s, x + 0.24, top + 2.88, w - 0.48, 0.29, "特征不等价   |   未证实稳健提速",
        size=8.65, bold=True, color=ORANGE_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # --- Card 03: prototype snapshot cache ---
    x = xs[2]
    card_header(x, "03", "原型库只读快照", "整库内存快照 · 写后失效 · 153 原型 / 610 查询")
    txt(s, x + 0.24, top + 0.83, w - 0.46, 0.55, "−82.7%", size=29.5, bold=True, color=INK)
    txt(s, x + 2.13, top + 0.92, w - 2.26, 0.42, "解析段\n中位时延", size=9.6, bold=True,
        color=GOLD_DARK, spacing=1.0)
    txt(s, x + 0.25, top + 1.35, w - 0.50, 0.23,
        "0.2711 → 0.0469 ms（5.78 倍）", size=9.6, color=BODY)
    B.add_rect(s, x + 0.24, top + 1.66, w - 0.48, 0.009, B.HAIRLINE)
    txt(s, x + 0.24, top + 1.76, w - 0.48, 0.23,
        "Evidence / Decision：610 条查询完全一致", size=9.0, color=BODY)
    txt(s, x + 0.24, top + 2.04, w - 0.48, 0.23,
        "P95：0.3099 → 0.0565 ms", size=8.75, color=BODY)
    txt(s, x + 0.24, top + 2.35, w - 0.48, 0.39,
        "实际图片端到端：35.84 vs 34.03 ms，收益未建立", size=9.1, bold=True, color=WARN)
    rect(s, x + 0.24, top + 2.88, w - 0.48, 0.29, RGBColor(0xFF, 0xE8, 0xBD), AMBER_BORDER, radius=0.15)
    txt(s, x + 0.24, top + 2.88, w - 0.48, 0.29, "收益只到库内解析段   |   非端到端",
        size=8.65, bold=True, color=ORANGE_DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    B.takeaway(
        s, 6.12, "稳妥结论",
        "可以写：INT8 体积 −73.0% 且 Top-1 持平；库内解析段中位时延 −82.7%。不能写：CPU 端到端提速、ARM/NPU 或眼镜端收益。",
        h=0.57, label_w=1.15, text_x_delta=1.50, text_size=11.4,
    )
    s.notes_slide.notes_text_frame.text = (
        "02-效率专题。依据：README.md L156-L157（缓存）、L203-L207（裁剪）；docs/emergency_02_quantization_report.md L5、L19-L29。"
        "静态INT8 QDQ：模型12.99→3.51MiB，−73.0%；Top1 305/306=99.67%持平；TAR 303→301，−0.65pp；FAR16→12（仅描述）；"
        "CPU单图嵌入均值34.03→74.13ms，+117.8%，P50 5.72→22.79ms；仅体积收益，不能宣称CPU提速。"
        "结构化embedding-head裁剪64→40、不重训练：ONNX 12.99→10.64MiB，−18.05%；参数3,400,448→2,786,000，−18.07%；"
        "留出Top1 305/306持平；TAR 301/306，−0.65pp；FAR14/304仅描述；嵌入均值10.23→9.95ms，−2.78%，方差大，不称稳健提速；"
        "相对FP32余弦均值0.8529，特征不等价。裁剪后再INT8 2.92MiB但Top1 303/306、均值23.84ms，不支配原方案，不作主推。"
        "原型库只读快照：153已知原型/610查询，解析段中位0.2711→0.0469ms，5.78倍/−82.70%，Evidence与Decision完全一致；"
        "实际图片端到端35.84 vs34.03ms，点估计未建立收益；不是申报的低频动态缓存。低频优先缓存全体命中率5.07%低于LRU/LFU，不作为全体提速成果。"
    )
    return s


def update_text(slide, old, new):
    hits = [sh for sh in slide.shapes if getattr(sh, "has_text_frame", False) and sh.text.strip() == old]
    assert len(hits) == 1, (old, len(hits))
    hits[0].text_frame.paragraphs[0].runs[0].text = new


def build(src=SRC, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 12
    old_catalog = prs.slides[7]
    assert any(getattr(sh, "has_table", False) and sh.has_table for sh in old_catalog.shapes)

    made = [
        slide_main_chain(prs, 8),
        slide_robustness(prs, 9),
        slide_prototype(prs, 10),
        slide_landing(prs, 11),
        slide_efficiency(prs, 12),
    ]
    assert len(made) == 5

    # Move the five new pages in before the existing software-work catalog (currently page 8).
    sld_ids = prs.slides._sldIdLst
    all_ids = list(sld_ids)
    rest, new_ids = all_ids[:-5], all_ids[-5:]
    for el in list(sld_ids):
        sld_ids.remove(el)
    for el in rest[:7] + new_ids + rest[7:]:
        sld_ids.append(el)

    assert len(prs.slides) == 17
    catalog = prs.slides[12]
    assert any(getattr(sh, "has_table", False) and sh.has_table for sh in catalog.shapes)
    update_text(catalog, "08", "13")

    # Page numbers in the new pages and catalog should now be 08..13.
    for i in range(8, 14):
        s = prs.slides[i - 1]
        expected = f"{i:02d}"
        assert any(getattr(sh, "has_text_frame", False) and sh.text.strip() == expected for sh in s.shapes), (i, expected)

    prs.save(out)
    print("WROTE", out, out.stat().st_size)
    return out


if __name__ == "__main__":
    build()
