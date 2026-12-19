from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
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

SRC = WORK / "before_add_03_hardware_section_20261219.pptx"
OUT = WORK / "draft_03_hardware_stage.pptx"
STATUS_PIC = HERE / "status_arm64partial_top2500.png"
IMG_IMAGING = HERE / "03_imaging_policy.png"
IMG_BATTERY = HERE / "03_battery_continuous.png"

M = B.M
CW = B.CONTENT_W
RIGHT = B.RIGHT
WHITE = B.WHITE
INK = B.INK
BODY = B.BODY
MUTED = B.MUTED
ORANGE = B.ORANGE
ORANGE_DARK = B.ORANGE_DARK
WHITE = B.WHITE

TEAL = RGBColor(0x0B, 0x76, 0x6F)
TEAL_DARK = RGBColor(0x08, 0x68, 0x5C)
TEAL_FILL = RGBColor(0xEB, 0xF5, 0xF1)
TEAL_BORDER = RGBColor(0xB5, 0xD6, 0xCD)
GREEN_FILL = RGBColor(0xE7, 0xF5, 0xEC)
GREEN_BORDER = RGBColor(0x9F, 0xCF, 0xB6)
INDIGO = RGBColor(0x36, 0x4B, 0x86)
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
WARN_FILL = RGBColor(0xFD, 0xF1, 0xEB)
WARN_BORDER = RGBColor(0xEB, 0xC1, 0xB2)
NEUTRAL_FILL = RGBColor(0xF3, 0xF6, 0xF7)
NEUTRAL_BORDER = RGBColor(0xD1, 0xDB, 0xDF)
ROW_ALT = RGBColor(0xFF, 0xFB, 0xF5)
SLATE = RGBColor(0x4D, 0x62, 0x6D)
SLATE_FILL = RGBColor(0xEE, 0xF5, 0xF7)
SLATE_BORDER = RGBColor(0xC6, 0xD8, 0xDE)


def rect(s, x, y, w, h, fill, line=None, *, rounded=True, radius=0.12, line_width=1.0):
    return B.add_rect(s, x, y, w, h, fill, line=line, rounded=rounded, radius=radius, line_width=line_width)


def txt(s, x, y, w, h, text, *, size=11.0, color=BODY, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=B.BODY_FONT, spacing=1.0):
    return B.add_text(s, x, y, w, h, text, font=font, size=size, bold=bold, color=color,
                      align=align, anchor=anchor, line_spacing=spacing)


def lines(s, x, y, w, h, items, *, size=11.0, color=BODY, bold=False,
          align=PP_ALIGN.LEFT, spacing=1.0):
    box = B.add_lines(s, x, y, w, h, items, size=size, bold=bold, color=color, line_spacing=spacing)
    for p in box.text_frame.paragraphs:
        p.alignment = align
    return box


def chip(s, x, y, w, text, fill, text_color, *, h=0.28, size=9.0):
    rect(s, x, y, w, h, fill, rounded=True, radius=0.48)
    txt(s, x, y + 0.005, w, h - 0.01, text, size=size, color=text_color, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def arrow(s, x, y, w, h, color):
    sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:
        sh._element.remove(style)
    return sh


def style_cell(cell, fill, *, align=PP_ALIGN.LEFT, wrap=True):
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tc_pr.find(qn(tag))
        if old is not None:
            tc_pr.remove(old)
    border = B.WHITE if fill == INK else B.HAIRLINE
    for i, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = etree.Element(qn(tag), w=str(int(0.65 * 12700)), cap="flat", cmpd="sng", algn="ctr")
        solid = etree.SubElement(ln, qn("a:solidFill"))
        clr = etree.SubElement(solid, qn("a:srgbClr"))
        clr.set("val", str(border))
        dash = etree.SubElement(ln, qn("a:prstDash"))
        dash.set("val", "solid")
        tc_pr.insert(i, ln)
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.075)
    cell.margin_top = cell.margin_bottom = Inches(0.018)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.clear()
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    p.line_spacing = 1.0
    return tf


def cell_text(tf, text, *, size, color=BODY, bold=False, align=None):
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align is not None:
            p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        B.set_run(p.add_run(), line, size=size, bold=bold, color=color)


def update_text(slide, old, new, *, first_only=False):
    hits = [sh for sh in slide.shapes if getattr(sh, "has_text_frame", False) and sh.text.strip() == old]
    if first_only:
        hits = hits[:1]
    assert len(hits) == 1, (old, len(hits))
    hits[0].text_frame.paragraphs[0].runs[0].text = new


# ---------------------------------------------------------------------------
# 15 · overview + hardware ledger
# ---------------------------------------------------------------------------
def slide_overview(prs, page_no=15, slide=None):
    s = slide if slide is not None else prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 总览", title="硬件与仿真：三件重点，一本明白账", page_no=page_no, tag_w=2.28)
    B.takeaway(
        s, 1.975, "先看总账",
        "硬件 16 项：0 已完成／9 部分完成（8 条件仿真＋1 ARM64 虚拟目标）／7 未开始；都是部分证据，不是实物验收。",
        h=0.55, label_w=1.05, text_x_delta=1.42, text_size=11.3,
    )

    gap = 0.16
    cw = (CW - 2 * gap) / 3
    xs = [M, M + cw + gap, M + 2 * (cw + gap)]
    top, h = 2.67, 2.30
    card_specs = [
        (B.PEACH_FILL, B.PEACH_BORDER, "重点 01 · 成像条件", ORANGE_DARK, "硬件叶 HP01–03"),
        (TEAL_FILL, TEAL_BORDER, "重点 02 · 通信 / 供电", TEAL_DARK, "硬件叶 HP04–08"),
        (INDIGO_FILL, INDIGO_BORDER, "重点 03 · 硬件接入", INDIGO_DARK, "硬件叶 HP09"),
    ]
    for x, (fc, ec, label, accent, leaf) in zip(xs, card_specs):
        rect(s, x, top, cw, h, fc, ec, radius=0.10)
        # Outline pill and centred label for readability on light fills.
        rect(s, x + 0.20, top + 0.14, 1.80 if "重点 03" not in label else 1.94, 0.28,
             fc, ec, radius=0.48)
        txt(s, x + 0.20, top + 0.145, 1.80 if "重点 03" not in label else 1.94, 0.27, label,
            size=8.5, color=accent, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + cw - 1.22, top + 0.165, 1.02, 0.23, leaf, size=8.2, color=accent, bold=True,
            align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

    # Card 01
    x = xs[0]
    txt(s, x + 0.22, top + 0.50, cw - 0.44, 0.36, "成像闭环", size=19.0, color=INK, bold=True)
    txt(s, x + 0.22, top + 0.88, cw - 0.44, 0.25, "从失效边界到曝光—增益取舍", size=11.7, color=ORANGE_DARK, bold=True)
    txt(s, x + 0.22, top + 1.18, cw - 0.44, 0.18, "P1 39×610＋C2 32×610｜FP32/INT8", size=8.5, color=MUTED, bold=True)
    txt(s, x + 0.22, top + 1.39, cw - 0.44, 0.20, "e=4,b=8 同格：锁定 → B=4 px", size=9.1, color=BODY)
    txt(s, x + 0.22, top + 1.62, cw - 0.44, 0.25, "TAR/306：FP32 291→300；INT8 252→293", size=11.1, color=ORANGE_DARK, bold=True)
    txt(s, x + 0.22, top + 1.86, cw - 0.44, 0.20, "代价：FAR 8→16 / 4→11；B=∞ 到128px 检出0/610", size=8.5, color=WARN, bold=True)
    txt(s, x + 0.22, top + 2.08, cw - 0.44, 0.15, "数字条件仿真；clean 均值 oracle；非 AE 固件", size=7.3, color=MUTED)

    # Card 02
    x = xs[1]
    txt(s, x + 0.22, top + 0.50, cw - 0.44, 0.36, "通信—供电", size=19.0, color=INK, bold=True)
    txt(s, x + 0.22, top + 0.88, cw - 0.44, 0.25, "一笔事务的三本账：墙钟、忙时、电压", size=11.1, color=TEAL_DARK, bold=True)
    txt(s, x + 0.22, top + 1.18, cw - 0.44, 0.18, "BLE 代表档：2M+DLE251 · CI15ms · cap6", size=8.5, color=MUTED, bold=True)
    txt(s, x + 0.22, top + 1.39, cw - 0.44, 0.21, "墙钟 3.0805s｜射频忙时 1.7266s →34.53mJ", size=9.9, color=TEAL_DARK, bold=True)
    txt(s, x + 0.22, top + 1.62, cw - 0.44, 0.22, "1M关DLE 207.54mJ（6.03×）；cap=1 →18.50s", size=8.5, color=BODY)
    txt(s, x + 0.22, top + 1.85, cw - 0.44, 0.20, "CR2032：182mW 连续175.2s触2.0V", size=8.8, color=WARN, bold=True)
    txt(s, x + 0.22, top + 2.07, cw - 0.44, 0.18, "按需+初满理想缓冲48/48条件通过；非器件实测", size=7.8, color=TEAL_DARK, bold=True)

    # Card 03
    x = xs[2]
    txt(s, x + 0.22, top + 0.50, cw - 0.44, 0.36, "接入层 × ARM64", size=19.0, color=INK, bold=True)
    txt(s, x + 0.22, top + 0.88, cw - 0.44, 0.25, "同一条真实识别链搬上目标指令集", size=11.5, color=INDIGO_DARK, bold=True)
    txt(s, x + 0.22, top + 1.18, cw - 0.44, 0.18, "4类可换接口 + HardwareBridge", size=8.5, color=MUTED, bold=True)
    txt(s, x + 0.22, top + 1.39, cw - 0.44, 0.22, "同代码 / 同权重 / 同输入：3帧一致", size=9.7, color=INDIGO_DARK, bold=True)
    txt(s, x + 0.22, top + 1.62, cw - 0.44, 0.22, "Δsim 3.09e-5；Δmargin 5.11e-5（<1e-4）", size=8.8, color=BODY)
    txt(s, x + 0.22, top + 1.85, cw - 0.44, 0.20, "目标18/18 · Windows92/92 · 审计70项0问题", size=8.6, color=INDIGO_DARK, bold=True)
    txt(s, x + 0.22, top + 2.07, cw - 0.44, 0.18, "QEMU-user 虚拟目标；不是 Android／AR1／真机", size=7.5, color=WARN, bold=True)

    # Ledger strip
    ly = 5.16
    rect(s, M, ly, CW, 0.91, INK, rounded=True, radius=0.12)
    rect(s, M + 0.006, ly + 0.12, 0.068, 0.67, ORANGE, rounded=False)
    txt(s, M + 0.22, ly + 0.15, 1.05, 0.27, "当前账本", size=11.0, color=RGBColor(0xF4, 0xA5, 0x67), bold=True)
    txt(s, M + 1.40, ly + 0.09, 1.70, 0.37, "已完成 0", size=19.0, color=WHITE, bold=True)
    txt(s, M + 3.40, ly + 0.09, 2.25, 0.37, "部分完成 9", size=19.0, color=RGBColor(0xF4, 0xA5, 0x67), bold=True)
    txt(s, M + 3.40, ly + 0.53, 3.65, 0.23, "8 条件仿真 + 1 ARM64 虚拟目标", size=8.8, color=RGBColor(0xF6, 0xE8, 0xD9))
    txt(s, M + 7.50, ly + 0.09, 1.80, 0.37, "未开始 7", size=19.0, color=WHITE, bold=True)
    txt(s, M + 9.58, ly + 0.12, 2.16, 0.32, "全树  10 / 15 / 7", size=14.8, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)
    txt(s, M + 9.58, ly + 0.53, 2.16, 0.23, "软件 10 / 6 / 0 不变", size=8.6, color=RGBColor(0xB8, 0xD5, 0xD2), align=PP_ALIGN.RIGHT)

    txt(s, M, 6.23, CW, 0.53,
        "口径：9 项△＝8 条件仿真＋1 ARM64 虚拟目标，均为部分证据，不代表实物验收；硬件已完成仍为 0。软件 SIL（PS06，8/8、256/256）只在应用路线页作旁证，不混计。",
        size=8.9, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "03 硬件与仿真总览。当前正式口径（2026-12-19 16:42 入账后）：硬件16项为0已完成／9部分完成／7未开始；"
        "9项△=8项可复现条件仿真+1项ARM64用户态虚拟目标（HP09 Android/Linux嵌入式平台）；全树10／15／7，软件10／6／0。"
        "三件重点均落在硬件16项目录内：HP01–03成像条件闭环（P1+C2）、HP04–08通信—供电联合包络（A2，HP04含旧A轨）、HP09硬件接入层+ARM64虚拟目标。"
        "SIL（PS06）是软件叶，固定8/8、随机256/256，只在应用路线页作旁证，不进入硬件计数。"
        "边界：所有条件仿真与虚拟目标均为部分证据，不能写成硬件实物或整机验收。来源：docs/identity_decision_tree_status_combined_20261219_arm64partial、docs/status_tree_hardware_port_arm64_20261219.md、completed_work_catalog_20261219.md（docs版）。"
    )
    return s


# ---------------------------------------------------------------------------
# 16 · current simulation / virtual target configuration table
# ---------------------------------------------------------------------------
CONFIG_ROWS = [
    ("成像退化\nP1", B.PEACH_FILL, ORANGE_DARK,
     "39条件×610 = 23,790张 · FP32/INT8\n下采样9档 / 单独弱光6档 / 逆光代理12格 / 运动11档",
     "真实 YuNet→五点对齐→MobileFaceNet→决策\n无训练；独立审计48,834项、0问题",
     "数字条件仿真；e不是lux，像素不是米；不设性能通过线"),
    ("曝光策略\nP1-C2", B.PEACH_FILL, ORANGE_DARK,
     "32条件×610 = 19,520张 · e∈{0,2,4}；b∈{0,4,8}px\nB∈{4,8,12,16,∞} · F=4096e-，读噪2e-，数字增益g",
     "同一冻结链；39,040行逐查询\n独立审计40,960项、0问题；clean锚点复现",
     "clean均值oracle目标亮度；水平匀速PSF；无测光/AE固件"),
    ("BLE\nA2-1", TEAL_FILL, TEAL_DARK,
     "204场景 / 36,924轨迹 · CI7.5–60ms · cap1/6/∞\n丢包0–5% · 2M+DLE251等4种PHY/DLE · 20mW忙时",
     "规范/ATT模型；独立审计20/20\n代表档：墙钟3.0805s、忙时1.7266s、34.53mJ",
     "未加密、无MIC；不含连接建立/手机栈；非手机实测"),
    ("CR2032\nA2-2", TEAL_FILL, TEAL_DARK,
     "206点手册曲线（0–205mAh）· 600s窗口\n连续10–1000mW · 48格按需会话（4频率×3效率×2等级）",
     "独立复算21/21；182mW连续175.2s触2.0V\n10/20/46mW走满；按需+初满理想缓冲48/48通过",
     "手册曲线非电芯实测；无ESR/纹波/漏电；不含AR1/待机/屏幕"),
    ("SIL\nPS06 软件", INDIGO_FILL, INDIGO_DARK,
     "固定8场景 + 随机256试验（6,144事件）\n真实GlassIDEngine/回环HTTP · 虚拟tick",
     "固定8/8（54/54检查）· 随机256/256\n6类安全不变量0违反；独立审计20/20",
     "虚拟设备；3张示例图重复调用；软件叶，不计硬件16项"),
    ("接入层+ARM64\nHP09", BLUE_FILL, BLUE_DARK,
     "WSL2 → QEMU-user aarch64 + Ubuntu24.04.3 rootfs\n同代码/同权重/同输入 · aarch64 Python/NumPy/OpenCV/ORT",
     "3帧判定一致；目标18/18、Windows92/92；审计70项0问题\nΔsim 3.09e-5；Δmargin 5.11e-5（<1e-4）",
     "用户态虚拟目标；非Android/AR1/真机；QEMU无性能结论"),
]


def slide_config(prs, page_no=16):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 仿真配置", title="当前仿真／虚拟目标：冻结了什么，量到了什么", page_no=page_no, tag_w=2.38)
    B.takeaway(
        s, 1.975, "配置总表",
        "六条证据线：两组成像条件、BLE 与 CR2032 条件模型、SIL 软件旁证、ARM64 用户态虚拟目标；参数、原始输出与审计均可回查。",
        h=0.54, label_w=1.05, text_x_delta=1.40, text_size=11.0,
    )
    nrows = len(CONFIG_ROWS) + 1
    shape = s.shapes.add_table(nrows, 4, Inches(M), Inches(2.56), Inches(CW), Inches(3.62))
    shape.name = "03 当前仿真与虚拟目标配置总表"
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    widths = [1.24, 4.13, 3.87, 2.793]
    assert abs(sum(widths) - CW) < 0.002
    for col, w in zip(table.columns, widths):
        col.width = Inches(w)
    table.rows[0].height = Inches(0.34)
    for r in list(table.rows)[1:]:
        r.height = Inches(0.54)
    headers = ["证据线", "冻结配置 / 规模", "真实运行 / 判据", "不能越界"]
    aligns = [PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT]
    for j, (h, a) in enumerate(zip(headers, aligns)):
        tf = style_cell(table.cell(0, j), INK, align=a)
        cell_text(tf, h, size=9.0, color=WHITE, bold=True, align=a)
    for i, (label, cfill, ccol, cfg, run, limb) in enumerate(CONFIG_ROWS, start=1):
        bg = WHITE if i % 2 else ROW_ALT
        tf = style_cell(table.cell(i, 0), cfill, align=PP_ALIGN.CENTER)
        cell_text(tf, label, size=8.4, color=ccol, bold=True, align=PP_ALIGN.CENTER)
        tf = style_cell(table.cell(i, 1), bg)
        cell_text(tf, cfg, size=8.05, color=BODY)
        tf = style_cell(table.cell(i, 2), bg)
        cell_text(tf, run, size=8.05, color=BODY)
        tf = style_cell(table.cell(i, 3), bg)
        cell_text(tf, limb, size=7.8, color=WARN if i in (2, 4, 6) else MUTED)
    txt(s, M, 6.28, CW, 0.50,
        "统一口径：运行前先冻结预注册，原模型/阈值不改，逐项独立复算；仿真和虚拟目标都只是部分证据，均无实物实测。依据：P1、P1-C2、硬件A2、SIL、硬件接入与 ARM64 报告（2026-12-19）。",
        size=7.6, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "03 当前仿真/虚拟目标配置总表。P1：39条件×610=23,790张，FP32/INT8，47,580行逐查询，独立审计48,834项0问题；"
        "P1-C2：32个唯一条件×610=19,520张，39,040行逐查询，独立审计40,960项0问题，e∈{0,2,4}，b∈{0,4,8}px，B∈{4,8,12,16,∞}，F=4096e-、读出噪声2e-、读后数字增益g，目标亮度为clean均值oracle，仅水平匀速PSF；"
        "A2-1 BLE：204场景、36,924轨迹，2M/1M×DLE251/DLE27×CI7.5/15/30/60ms×cap1/6/unlimited×丢包0/0.1/1/5%，20mW忙时，未加密无MIC，不含连接建立/手机栈；"
        "A2-2 CR2032：Energizer手册典型曲线180dpi数字化206点，600s窗口，48格按需会话（4频率×3效率×2电量等级），理想电容初满、无ESR/纹波/漏电/转换器，不含AR1/待机/屏幕/音频；"
        "SIL PS06：真实识别器/回环HTTP，8固定场景54/54检查、256随机试验6144事件、6类安全不变量0违反，虚拟设备/虚拟tick，3张示例图重复调用，不计硬件；"
        "ARM64 HP09：WSL2宿主 QEMU-user 8.2.2 + Ubuntu24.04.3 aarch64 rootfs，aarch64 Python3.12.3/NumPy2.5.2/OpenCV5.0.0/ORT1.29.0，4组件ELF e_machine=183，目标18/18、Windows92/92、审计70项0问题，Δsim 3.09e-5、Δmargin 5.11e-5，均<1e-4，不是Android/AR1/真机，QEMU不作性能。"
    )
    return s


# ---------------------------------------------------------------------------
# 17 · imaging policy: exposure x gain under a motion-blur cap
# ---------------------------------------------------------------------------
def slide_imaging(prs, page_no=17):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 重点 01", title="成像闭环：延长曝光补亮，拖影可能先拖垮识别", page_no=page_no, tag_w=2.16)
    B.takeaway(
        s, 1.975, "核心结果",
        "同一格 e=4、b=8：锁定→限拖影 B=4 px，FP32 TAR 291→300、INT8 252→293（/306）；但 FAR 8→16 / 4→11。",
        h=0.61, label_w=1.02, text_x_delta=1.36, text_size=10.9,
    )
    top = 2.67
    lx, lw = M, 3.51
    rx = lx + lw + 0.20
    rw = RIGHT - rx
    bottom = 6.61
    rect(s, lx, top, lw, bottom - top, B.PEACH_FILL, B.PEACH_BORDER, radius=0.10)
    B.add_pill(s, lx + 0.20, top + 0.16, 1.40, "参数卡 · P1-C2", h=0.28, size=8.9, fill=ORANGE_DARK)
    txt(s, lx + 0.20, top + 0.51, lw - 0.38, 0.33, "同一格：e=4、b=8", size=16.1, color=INK, bold=True)
    txt(s, lx + 0.20, top + 0.86, lw - 0.36, 0.23, "固定查询与模型；只改 x、g、B 三个量。", size=8.4, color=MUTED)

    facts = [
        ("查询", "610 张固定查询（306 known／304 unknown）；FP32/INT8 同链。"),
        ("欠曝", "e=4 → 相对光量 2^-4（档位，不是 lux）。"),
        ("拖影", "b=8 px → 参考曝光下水平全宽；实际 L=bx，x为曝光倍率。"),
        ("策略", "B为拖影上限。B=4 → x=0.5、g=32、L=4 px（g为读出后数字增益）。"),
        ("目标", "目标亮度 xg=2^e，取该帧 clean 均值（oracle）。"),
        ("噪声", "F=4096e-、读出噪声2e-；泊松+读出噪声；仅水平匀速 PSF。"),
    ]
    yy = top + 1.19
    for lab, val in facts:
        txt(s, lx + 0.22, yy, 0.54, 0.25, lab, size=8.7, color=ORANGE_DARK, bold=True)
        txt(s, lx + 0.83, yy - 0.005, lw - 1.02, 0.39, val, size=8.15, color=BODY, spacing=0.95)
        yy += 0.445

    rect(s, rx, top, rw, 3.00, WHITE, RGBColor(0xE6, 0xDA, 0xCC), radius=0.10)
    pic_w = rw - 0.10
    pic_h = pic_w * 728 / 2106
    s.shapes.add_picture(str(IMG_IMAGING), Inches(rx + 0.05), Inches(top + 0.04), width=Inches(pic_w), height=Inches(pic_h))

    # Three result/limitation cards under the chart.
    cy = top + 3.08
    ch = 0.96
    gap = 0.12
    cw3 = (rw - 2 * gap) / 3
    cs = [
        (GREEN_FILL, GREEN_BORDER, TEAL_DARK, "TAR 回收（/306）", [
            ("FP32：291→300（+9张）", 8.6, BODY, False),
            ("INT8：252→293（+41张）", 8.6, BODY, False),
            ("INT8 配对95% CI [+9.48,+17.97]pp", 7.5, TEAL_DARK, True),
        ]),
        (AMBER_FILL, AMBER_BORDER, ORANGE_DARK, "代价：FAR 同时升高", [
            ("FP32：8→16/304（2.63→5.26%）", 8.3, BODY, False),
            ("INT8：4→11/304（1.32→3.62%）", 8.3, BODY, False),
            ("TAR 上升 ≠ 更安全", 7.9, WARN, True),
        ]),
        (WARN_FILL, WARN_BORDER, WARN, "全押曝光的断崖", [
            ("B=∞：x=16、g=1 → L=128px", 8.3, BODY, False),
            ("检出 0/610，TAR=0/306", 8.5, WARN, True),
            ("补到目标亮度 ≠ 识别成功", 7.9, WARN, True),
        ]),
    ]
    for i, (fc, ec, accent, title, rows) in enumerate(cs):
        x = rx + i * (cw3 + gap)
        rect(s, x, cy, cw3, ch, fc, ec, radius=0.08)
        txt(s, x + 0.13, cy + 0.09, cw3 - 0.25, 0.19, title, size=8.7, color=accent, bold=True)
        yy = cy + 0.32
        for text, size, col, bold in rows:
            txt(s, x + 0.13, yy, cw3 - 0.24, 0.16, text, size=size, color=col, bold=bold)
            yy += 0.195

    txt(s, M, 6.67, CW, 0.21,
        "注：B=4 在全部 9 个 (e,b) 网格、两精度中 TAR 点估计最高或并列最高（事后描述，无通过线，也未做最优性检验）；TAR 上升同时 FAR 上升，不能写成同风险改善。",
        size=7.35, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "03 重点01 成像条件闭环。P1：39条件×610=23,790张，三轴为等效分辨率/弱光+噪声/逆光代理/水平运动PSF，数字条件仿真，非lux/米/相机实测；"
        "P1-C2：32唯一条件×610=19,520张，FP32/INT8；e∈{0,2,4}（相对光量2^-e，不是lux），b∈{0,4,8}px（参考曝光下水平拖影全宽，不是角速度），"
        "B∈{4,8,12,16,∞}；曝光倍率x=t/t0，实际拖影L=bx；目标亮度xg=2^e由clean均值oracle给定，g为读出后数字增益（不是模拟增益）；F=4096e-、σr=2e-，泊松+读出噪声，仅水平匀速PSF。"
        "e=4,b=8：locked x=g=1,L=8，FP32 TAR291/306、INT8 252/306；auto B=4 x=0.5,g=32,L=4，FP32 300/306、INT8 293/306；"
        "FP32 +9张(+2.94pp，配对95% CI[+1.31,+5.23])、INT8 +41张(+13.40pp，CI[+9.48,+17.97])；FAR FP32 8→16/304（+2.63pp CI[+0.33,+4.93]）、INT8 4→11/304；"
        "B=∞时x=16,g=1,L=128px，两精度检出0/610、TAR0；B=4在全部9个(e,b)、两精度中TAR点估计最高或并列最高，是事后描述，未做多重性校正、未选可部署档位。"
        "不能用TAR提升写更安全；没有真实测光、自动曝光固件、RAW/ISP标定；来源imaging_p1_report_20261219.md、imaging_p1_c2_report_20261219.md及summary.csv。"
    )
    return s


# ---------------------------------------------------------------------------
# 18 · BLE + CR2032 conditional envelope
# ---------------------------------------------------------------------------
def slide_comm_power(prs, page_no=18):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 重点 02", title="通信—供电：墙钟、忙时、电压是三本账", page_no=page_no, tag_w=2.16)
    B.takeaway(
        s, 1.975, "核心结果",
        "BLE 代表档墙钟3.0805s，射频忙时仅1.7266s →20mW下34.53mJ；CR2032连续182mW仅175.2s触2.0V，按需+初满缓冲48/48条件通过。",
        h=0.60, label_w=1.02, text_x_delta=1.36, text_size=10.8,
    )
    top, bottom = 2.67, 6.25
    gap = 0.18
    lw = (CW - gap) / 2
    lx, rx = M, M + lw + gap

    # Left: BLE transaction ledger.
    rect(s, lx, top, lw, bottom - top, TEAL_FILL, TEAL_BORDER, radius=0.10)
    B.add_pill(s, lx + 0.22, top + 0.16, 1.64, "A2-1 · BLE 事务级", h=0.29, size=9.0, fill=TEAL_DARK)
    txt(s, lx + lw - 1.63, top + 0.19, 1.42, 0.22, "204场景 · 36,924轨迹", size=8.1, color=TEAL_DARK, bold=True, align=PP_ALIGN.RIGHT)
    txt(s, lx + 0.22, top + 0.51, lw - 0.44, 0.32, "等的是墙钟，花的是射频忙时", size=15.7, color=INK, bold=True)
    txt(s, lx + 0.22, top + 0.88, lw - 0.44, 0.23, "代表档：150,528 B×2 · 2M+DLE251 · CI15 ms · cap6 · 无丢包", size=8.25, color=MUTED)
    txt(s, lx + 0.22, top + 1.19, lw - 0.44, 0.22, "同一事务的 3.0805 s 墙钟，只有 1.7266 s 在射频上", size=8.7, color=TEAL_DARK, bold=True)

    bx, by = lx + 0.24, top + 1.48
    bw, bh = lw - 0.48, 0.38
    busy = bw * (1.7266 / 3.0805)
    rect(s, bx, by, bw, bh, RGBColor(0xD9, 0xE6, 0xE0), rounded=True, radius=0.18)
    rect(s, bx, by, busy, bh, TEAL_DARK, rounded=True, radius=0.18)
    txt(s, bx + 0.04, by + 0.005, busy - 0.08, bh - 0.01, "射频忙时 1.7266s", size=9.1, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, bx + busy + 0.03, by + 0.005, bw - busy - 0.08, bh - 0.01, "连接间隔等待 1.3539s", size=8.4, color=TEAL_DARK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    txt(s, lx + 0.22, top + 1.97, lw - 0.44, 0.31, "20mW × 1.7266s = 34.53mJ", size=16.8, color=TEAL_DARK, bold=True)
    txt(s, lx + 0.22, top + 2.37, lw - 0.44, 0.22, "不能把等待时间也乘成射频功耗。", size=8.3, color=MUTED)

    cw2 = (lw - 0.48 - 0.12) / 2
    for j, (title, val, small) in enumerate([
        ("关闭 DLE（2M / 1M）", "151.54 / 207.54 mJ", "4.40× / 6.03× 基线"),
        ("每事件最多 1 包", "18.50 s", "同2M+DLE、CI15；基线3.08s"),
    ]):
        x = lx + 0.24 + j * (cw2 + 0.12)
        yy = top + 2.68
        rect(s, x, yy, cw2, 0.59, WHITE, TEAL_BORDER, radius=0.08)
        txt(s, x + 0.12, yy + 0.07, cw2 - 0.22, 0.17, title, size=7.7, color=TEAL_DARK, bold=True)
        txt(s, x + 0.12, yy + 0.25, cw2 - 0.22, 0.20, val, size=9.4, color=INK, bold=True)
        txt(s, x + 0.12, yy + 0.44, cw2 - 0.22, 0.13, small, size=6.9, color=MUTED)

    txt(s, lx + 0.22, top + 3.30, lw - 0.44, 0.14, "边界：公开规范/参数模型；未加密、无MIC；不含连接建立/手机栈/AR1；非手机实测。", size=6.95, color=MUTED)
    txt(s, lx + 0.22, top + 3.44, lw - 0.44, 0.14, "参数变化会改结论：CI不是越短越快，cap=unlimited时预注册方向预测被否；详见A2报告。", size=6.65, color=MUTED)

    # Right: CR2032 direct load + ideal buffer.
    rect(s, rx, top, lw, bottom - top, GOLD_FILL, GOLD_BORDER, radius=0.10)
    B.add_pill(s, rx + 0.22, top + 0.16, 2.24, "A2-2 · CR2032 + 理想缓冲", h=0.29, size=9.0, fill=ORANGE_DARK)
    txt(s, rx + lw - 1.60, top + 0.19, 1.38, 0.22, "600s窗口 · 206点曲线", size=8.1, color=GOLD_DARK, bold=True, align=PP_ALIGN.RIGHT)
    txt(s, rx + 0.22, top + 0.51, lw - 0.44, 0.32, "连续182mW先撞2.0V；按需脉冲要缓冲抬峰", size=14.6, color=INK, bold=True)
    txt(s, rx + 0.22, top + 0.88, lw - 0.44, 0.23, "Energizer手册典型曲线数字化；准静态模型；非电芯实测；标称曲线", size=8.15, color=MUTED)
    pic_w = lw - 0.28
    pic_h = pic_w * 455 / 1365
    s.shapes.add_picture(str(IMG_BATTERY), Inches(rx + 0.14), Inches(top + 1.08), width=Inches(pic_w), height=Inches(pic_h))

    yy = top + 2.70
    rect(s, rx + 0.22, yy, lw - 0.44, 0.56, WHITE, GOLD_BORDER, radius=0.08)
    txt(s, rx + 0.37, yy - 0.005, 1.25, 0.48, "48/48", size=20.0, color=TEAL_DARK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, rx + 1.56, yy + 0.07, lw - 1.88, 0.21, "按需采集＋初满理想缓冲：48/48条件通过（600s）", size=8.35, color=BODY, bold=True)
    txt(s, rx + 1.56, yy + 0.29, lw - 1.88, 0.20, "最重格：电池慢供78.62mW；缓冲门槛47.17mJ", size=7.9, color=MUTED)

    txt(s, M, 6.35, CW, 0.44,
        "共同边界：以上为公开规范/手册曲线与显式假设下的条件模型，不是手机、电芯或眼镜实测。A2不含AR1、待机、屏幕、音频、ESR/纹波；48/48只是有限按需会话的条件通过，不能写整机稳定10min。",
        size=7.9, color=WARN, bold=True)
    s.notes_slide.notes_text_frame.text = (
        "03 重点02 通信—供电联合条件包络（HP04–08）。A2-1 BLE：204场景（192主网格+12敏感性）、36,924轨迹；规范Core v6.1/ATT，20mW忙时，不计睡眠；"
        "代表档150,528B×2、2M+DLE251、CI15ms、cap6、无丢包：墙钟3.0805s、RF忙时1.7266s、能量34.53mJ（约A轨理想34.41mJ的1.00×）；"
        "关闭DLE的2M_DLE27 151.54mJ（4.40×）、1M_DLE27 207.54mJ（6.03×）；cap=1、CI15、2M+DLE 18.50s；未加密无MIC，不含连接建立/手机应用/屏幕/音频/AR1；不是手机实测、认证测试；"
        "预注册猜测短CI总是更快在cap=unlimited被否，已留偏差addendum。"
        "A2-2 CR2032：Energizer手册第4页典型脉冲曲线180dpi数字化，206点（q0–205mAh，1mAh步长），新鲜OCV3.1705V、IR10.396Ω；600s窗口；"
        "连续固定负载10/20/46mW走满600s，182mW标称175.2s（误差带165.3–187.2s）先触2.0V，1000mW起点无实根；182mW是12MP@30fps连续压力不是GlassID实际负载；"
        "按需采集(两帧150,528B,182mW相机高事件或1帧50kB,46mW低事件)+BLE中继、初满理想电容、eta1/0.8/0.6、1/6/30/60次/min、mean/P95共48格均条件通过，最重格慢供78.62mW、缓冲门槛47.17mJ；"
        "理想电容无ESR/纹波/漏电/转换器，不含AR1/待机/屏幕/音频，不能写整机稳定10min；A轨1000h旧口径未改写，只作HP04背景。来源docs/hardware_a2_simulation_report_20261218.md, outputs/hardware_a2_ble_20261218, outputs/hardware_a2_coin_cell_20261218。"
    )
    return s


# ---------------------------------------------------------------------------
# 19 · hardware access layer + ARM64 user-mode virtual target
# ---------------------------------------------------------------------------
def slide_arm64(prs, page_no=19):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 重点 03", title="接入层 × ARM64：同一条真实识别链，跨指令集跑通", page_no=page_no, tag_w=2.16)
    B.takeaway(
        s, 1.975, "核心结果",
        "真实 aarch64 用户态目标：同代码、同权重、同输入，3帧判定一致；目标18/18、Windows92/92、独立审计70项0问题，Δsim 3.09e-5、Δmargin 5.11e-5。",
        h=0.57, label_w=1.02, text_x_delta=1.36, text_size=10.9,
    )

    top = 2.67
    gap = 0.14
    cw = (CW - 3 * gap) / 4
    cards = [
        (B.PEACH_FILL, B.PEACH_BORDER, ORANGE_DARK, "01  相机源", "CameraSource",
         "start / read / close", "ReplayCameraSource（回放）\nOpenCVCameraSource（UVC适配）",
         "仅回放/假设备测试；未接真实摄像头"),
        (TEAL_FILL, TEAL_BORDER, TEAL_DARK, "02  推理后端", "InferenceBackend",
         "detect(image) / embed(aligned)", "缺省：YuNet / MobileFaceNet\nGlassIDEngine(backend=obj)",
         "可换后端；无 NPU delegate"),
        (INDIGO_FILL, INDIGO_BORDER, INDIGO_DARK, "03  通信对端", "RelayPeer",
         "send(transaction_id,payload)→Receipt", "HttpRelayPeer · Idempotency-Key\n只发一次，返回成功/失败回执",
         "仅本机回环；未接真实手机/射频"),
        (SLATE_FILL, SLATE_BORDER, SLATE, "04  功耗日志", "PowerLog",
         "read() → list[PowerSample]", "CsvPowerLog：timestamp_ns,\nvoltage_v, current_ma",
         "梯形积分；仅合成CSV，未接仪表"),
    ]
    for i, (fc, ec, accent, kick, code, method, impl, limitation) in enumerate(cards):
        x = M + i * (cw + gap)
        rect(s, x, top, cw, 1.45, fc, ec, radius=0.10)
        txt(s, x + 0.16, top + 0.12, cw - 0.30, 0.19, kick, size=8.0, color=accent, bold=True)
        txt(s, x + 0.16, top + 0.34, cw - 0.30, 0.26, code, size=13.6, color=INK, bold=True)
        txt(s, x + 0.16, top + 0.63, cw - 0.30, 0.19, method, size=8.0, color=accent, bold=True)
        txt(s, x + 0.16, top + 0.86, cw - 0.30, 0.32, impl, size=7.55, color=BODY, spacing=0.95)
        txt(s, x + 0.16, top + 1.23, cw - 0.30, 0.15, limitation, size=6.75, color=WARN if i != 2 else MUTED)

    # Thin bridge bar: how frames actually enter the existing engine.
    by = 4.22
    rect(s, M, by, CW, 0.40, INK, rounded=True, radius=0.18)
    txt(s, M + 0.18, by + 0.005, CW - 0.35, 0.39,
        "HardwareBridge：CameraSource → GlassIDEngine.observe → identify(max_frames=1) → 逐帧JSON；可选 JPEG→RelayPeer；无脸时 faces=0、decision=None。",
        size=8.75, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    # Bottom evidence row.
    ey = 4.75
    eh = 1.47
    widths = [4.55, 3.50, 3.743]
    xx = [M, M + widths[0] + 0.12, M + widths[0] + 0.12 + widths[1] + 0.12]
    for x, w in zip(xx, widths):
        assert x + w <= RIGHT + 0.001

    # Evidence A: what ran.
    rect(s, xx[0], ey, widths[0], eh, BLUE_FILL, BLUE_BORDER, radius=0.10)
    txt(s, xx[0] + 0.17, ey + 0.12, widths[0] - 0.3, 0.22, "同一条链，两种架构", size=11.4, color=INK, bold=True)
    txt(s, xx[0] + 0.17, ey + 0.41, widths[0] - 0.28, 0.19, "Windows x86_64  ⇄  Ubuntu 24.04.3 aarch64（QEMU-user 8.2.2）", size=8.55, color=BLUE_DARK, bold=True)
    txt(s, xx[0] + 0.17, ey + 0.65, widths[0] - 0.28, 0.20, "Python / NumPy / OpenCV / ONNX Runtime 全为 AArch64 ELF（e_machine=183）", size=7.7, color=BODY)
    txt(s, xx[0] + 0.17, ey + 0.89, widths[0] - 0.28, 0.19, "3帧：Obama×2 → identified；alex → abstain；state / identity / reason 相同", size=7.65, color=BODY)
    txt(s, xx[0] + 0.17, ey + 1.13, widths[0] - 0.28, 0.20, "输入与权重哈希一致；frames_used=1；最大绝对差小于预注册容差。", size=7.45, color=MUTED)

    # Evidence B: numeric delta.
    rect(s, xx[1], ey, widths[1], eh, TEAL_FILL, TEAL_BORDER, radius=0.10)
    txt(s, xx[1] + 0.17, ey + 0.12, widths[1] - 0.25, 0.22, "数值差（同链）", size=11.4, color=INK, bold=True)
    txt(s, xx[1] + 0.17, ey + 0.47, 1.48, 0.33, "3.09e-5", size=17.2, color=TEAL_DARK, bold=True)
    txt(s, xx[1] + 0.17, ey + 0.80, 1.50, 0.18, "最大 similarity 绝对差", size=7.4, color=MUTED)
    txt(s, xx[1] + 1.74, ey + 0.47, 1.55, 0.33, "5.11e-5", size=17.2, color=TEAL_DARK, bold=True)
    txt(s, xx[1] + 1.74, ey + 0.80, 1.60, 0.18, "最大 margin 绝对差", size=7.4, color=MUTED)
    txt(s, xx[1] + 0.17, ey + 1.10, widths[1] - 0.3, 0.20, "预注册容差 <1e-4 → 通过（非逐位一致）", size=8.2, color=TEAL_DARK, bold=True)

    # Evidence C: counts.
    rect(s, xx[2], ey, widths[2], eh, INDIGO_FILL, INDIGO_BORDER, radius=0.10)
    txt(s, xx[2] + 0.17, ey + 0.12, widths[2] - 0.25, 0.22, "测试与独立审计", size=11.4, color=INK, bold=True)
    vals = [("18/18", "ARM64目标测试", 0.30), ("92/92", "Windows全仓", 1.48), ("70项", "审计问题=0", 2.65)]
    for val, lab, dx in vals:
        txt(s, xx[2] + dx, ey + 0.45, 1.1, 0.30, val, size=15.6, color=INDIGO_DARK, bold=True)
        txt(s, xx[2] + dx, ey + 0.78, 1.08, 0.18, lab, size=7.0, color=MUTED)
    txt(s, xx[2] + 0.17, ey + 1.08, widths[2] - 0.30, 0.22, "未跳过真实模型；ELF 架构与结果均经独立复算", size=7.4, color=INDIGO_DARK, bold=True)

    # Boundary bar.
    rect(s, M, 6.35, CW, 0.48, WARN_FILL, WARN_BORDER, radius=0.10)
    txt(s, M + 0.18, 6.355, CW - 0.36, 0.475,
        "边界：QEMU-user 是用户态指令仿真，不是 Android／AR1／真实 ARM 开发板／眼镜；UVC相机、HTTP对端、功耗日志仅接口、回环或合成CSV测试；QEMU耗时不作性能结论。",
        size=8.75, color=WARN, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = (
        "03 重点03 硬件接入层与ARM64虚拟目标（HP09 Android/Linux嵌入式平台）。依据docs/hardware_port_arm64_report_20261219.md、docs/prereg_hardware_port_arm64_20261219.md。"
        "Windows x86_64（AMD64，Python3.12.10、NumPy2.5.2、OpenCV5.0.0、ORT1.29.0）全仓92/92测试通过；ARM64目标在WSL2宿主上Ubuntu24.04.3 aarch64 rootfs，qemu-aarch64-static8.2.2用户态转译，aarch64 Python3.12.3/NumPy2.5.2/OpenCV5.0.0/ORT1.29.0，四组件ELF e_machine=183(AArch64)，目标选测18/18无skip；"
        "同代码/权重/校准/6张输入图/逐字节相同frames.jsonl；三帧x86与aarch64的state/identity/frames_used/reason一致，max |Δsimilarity|=3.09e-5、max |Δmargin|=5.11e-5 <1e-4；独立审计70项、0问题，PASS；"
        "接入层：CameraSource(start/read/close; Replay/OpenCV UVC), InferenceBackend(detect/embed; engine backend=注入不加载替身模型), RelayPeer(send/receipt; HttpRelayPeer带Idempotency-Key只发一次), PowerLog(read samples; CsvPowerLog梯形积分)，HardwareBridge串起取帧→observe→identify(max_frames=1)→JSON，可选JPEG relay；无脸faces=0 decision=None。"
        "边界：QEMU用户态不是Android/AR1/真实ARM开发板/手机/眼镜；无NPU delegate/驱动；UVC只有假设备单测，HTTP只本机回环，CsvPowerLog只合成CSV，未接真实仪表；QEMU计时受转译与宿主影响，不是性能基准；本轮只把HP09从○改△，状态硬件0/9/7，全树10/15/7。"
    )
    return s


# ---------------------------------------------------------------------------
# 20 · application route: RayNeo X is intended, not validated
# ---------------------------------------------------------------------------
def slide_route(prs, page_no=20):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 应用路线", title="走向雷鸟 X：先接取帧与显示，再做真机验收", page_no=page_no, tag_w=2.35)
    B.takeaway(
        s, 1.975, "应用设想",
        "拟采用雷鸟创新 X 系列作为后续应用演示载体；未采购、未适配、未实测。A2 的 CR2032／BLE 不是雷鸟 X 的 245mAh／Wi-Fi 6 仿真。",
        h=0.61, label_w=1.04, text_x_delta=1.38, text_size=10.9,
    )
    top, h = 2.67, 1.42
    gap = 0.18
    lw = (CW - gap) / 2
    lx, rx = M, M + lw + gap

    # Left: intended carrier + public reference.
    rect(s, lx, top, lw, h, B.PEACH_FILL, B.PEACH_BORDER, radius=0.10)
    B.add_pill(s, lx + 0.20, top + 0.13, 2.08, "拟选应用载体 · 未采购", h=0.27, size=8.4, fill=ORANGE_DARK)
    txt(s, lx + 0.20, top + 0.45, lw - 0.40, 0.28, "雷鸟创新 X 系列", size=16.6, color=INK, bold=True)
    txt(s, lx + 0.20, top + 0.78, lw - 0.40, 0.19,
        "X3 Pro 公开示例（非实测）：AR1 Gen1 · 4GB+32GB · 12MP RGB+VGA · Wi-Fi6/BLE5.2 · 245mAh · 76g",
        size=7.60, color=BODY)
    txt(s, lx + 0.20, top + 1.00, lw - 0.40, 0.33,
        "官方文档一处称可作独立Android设备(Android12)，参数表却列RayNeo AIOS2.0；开发模式、ADB/APK、相机权限待核实。",
        size=7.55, color=MUTED)

    # Right: the key mismatch.
    rect(s, rx, top, lw, h, WARN_FILL, WARN_BORDER, radius=0.10)
    B.add_pill(s, rx + 0.20, top + 0.13, 1.87, "关键错位 · 不能外推", h=0.27, size=8.4, fill=WARN)
    txt(s, rx + 0.20, top + 0.45, lw - 0.40, 0.28, "A2 不是雷鸟 X 的仿真", size=16.6, color=WARN, bold=True)
    txt(s, rx + 0.20, top + 0.79, lw - 0.40, 0.25,
        "A2 = 原申报 CR2032＋BLE（600s窗口）；X3 Pro 公开参数是内置245mAh＋Wi-Fi6/BLE5.2。",
        size=8.3, color=BODY)
    txt(s, rx + 0.20, top + 1.02, lw - 0.40, 0.25,
        "48/48、34.53mJ、175.2s 都不是雷鸟X的续航/通信结果；现有定量模型只覆盖按需采集＋中继。",
        size=8.1, color=WARN, bold=True)

    # Stage assumption.
    txt(s, M, 4.19, CW, 0.24,
        "第一阶段应用假设（待确认）｜眼镜取帧/显示＋主机或边缘识别；算力落点、真实传输与开发者权限均待验证。",
        size=8.9, color=ORANGE_DARK, bold=True)
    box_top, box_h = 4.47, 0.81
    bw = 2.71
    bgap = 0.45
    box_x = [M, M + bw + bgap, M + 2 * (bw + bgap), M + 3 * (bw + bgap)]
    # fit: 4*2.71 + 3*0.45 = 12.19 > 12.033; use 2.69 and gap 0.42 -> 11.96; right margin used below.
    bw = 2.69
    bgap = 0.42
    box_x = [M + i * (bw + bgap) for i in range(4)]
    boxes = [
        (B.PEACH_FILL, B.PEACH_BORDER, ORANGE_DARK, "雷鸟 X（拟选）", "按需取帧 · 状态／结果提示"),
        (INDIGO_FILL, INDIGO_BORDER, INDIGO_DARK, "Android应用／中继", "开发权限、相机帧、传输待核实"),
        (TEAL_FILL, TEAL_BORDER, TEAL_DARK, "GlassID 识别", "检测→对齐→嵌入→判定；拒识不报姓名"),
        (BLUE_FILL, BLUE_BORDER, BLUE_DARK, "应用动作／提示", "授权才动作；当前SIL只连虚拟设备"),
    ]
    for i, ((fc, ec, accent, head, sub), x) in enumerate(zip(boxes, box_x)):
        rect(s, x, box_top, bw, box_h, fc, ec, radius=0.10)
        txt(s, x + 0.12, box_top + 0.11, bw - 0.24, 0.22, head, size=10.4, color=accent, bold=True)
        txt(s, x + 0.12, box_top + 0.39, bw - 0.24, 0.31, sub, size=7.95, color=BODY)
        if i < 3:
            arrow(s, x + bw + 0.075, box_top + 0.28, 0.28, 0.25, accent)

    # Bottom left: SIL as software-side supporting evidence.
    by, bh = 5.42, 1.17
    bw_left = 5.62
    rect(s, M, by, bw_left, bh, INDIGO_FILL, INDIGO_BORDER, radius=0.10)
    B.add_pill(s, M + 0.18, by + 0.12, 2.32, "已有软件旁证 · PS06 SIL", h=0.25, size=8.0, fill=INDIGO_DARK)
    txt(s, M + 0.18, by + 0.43, bw_left - 0.34, 0.23, "真实 GlassID HTTP → 策略 → 虚拟门锁／灯／警报", size=9.2, color=INK, bold=True)
    txt(s, M + 0.18, by + 0.67, bw_left - 0.34, 0.20, "固定8/8（54/54检查）· 随机256/256（6,144事件）· 6类安全不变量0违反", size=8.2, color=BODY)
    txt(s, M + 0.18, by + 0.89, bw_left - 0.34, 0.20, "虚拟设备/虚拟tick；3张示例图重复识别；软件叶，不计硬件16项。", size=7.2, color=WARN, bold=True)

    # Bottom right: concrete next steps.
    r_x = M + bw_left + 0.18
    r_w = RIGHT - r_x
    rect(s, r_x, by, r_w, bh, SLATE_FILL, SLATE_BORDER, radius=0.10)
    B.add_pill(s, r_x + 0.18, by + 0.12, 2.18, "下一步 · 从接口到真机", h=0.25, size=8.1, fill=SLATE)
    txt(s, r_x + 0.18, by + 0.43, r_w - 0.34, 0.20, "1  锁定型号与权限：确认开发者模式、ADB/APK、相机帧与曝光接口。", size=8.05, color=BODY)
    txt(s, r_x + 0.18, by + 0.65, r_w - 0.34, 0.20, "2  接真实输入：UVC相机、手机/网关中继、功耗仪CSV→重做事件日志。", size=8.05, color=BODY)
    txt(s, r_x + 0.18, by + 0.88, r_w - 0.34, 0.20, "3  真机验收：先冻结判据，测识别×功耗×时延×长稳；QEMU耗时不作性能。", size=8.05, color=BODY)

    txt(s, M, 6.68, CW, 0.21,
        "口径：雷鸟相关均为拟选、未采购／未适配／未实测；公开资料见 RayNeo DevDocs《设备介绍》（检索2026-12-19）；现有条件模型与虚拟目标不对应任何具体SKU。",
        size=7.3, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "03 应用路线。用户确认：雷鸟只按“拟用的应用载体、未采购未适配未实测”的边界说；型号、采购、开发者权限、算力落点未锁定。"
        "外部公开资料（b级，未采购核验）：RayNeo DevDocs《设备介绍》https://rayneo.gitbook.io/rayneo-devdoc/x-xi-lie/she-bei-jie-shao ，检索2026-12-19。"
        "开发者文档称X系列可当作独立Android设备（Android12），同页参数表列X3 Pro系统RayNeo AIOS2.0，需采购前向厂商确认；X3 Pro公开参数为骁龙AR1 Gen1、4GB RAM+32GB ROM、1200万像素RGB+VGA空间摄像头、Wi-Fi6/蓝牙5.2、245mAh、76g，仅为公开示例，非本项目测量。"
        "关键错位：A2的CR2032+BLE/600s条件是原申报低功耗路线的条件模型，不是雷鸟X内置245mAh/Wi-Fi6/BLE5.2的仿真；48/48、34.53mJ、175.2s不可外推；现有定量证据只覆盖按需采集+中继，AR1片上推理未测。"
        "应用闭环旁证：软件叶PS06 SIL：真实GlassIDEngine/回环HTTP→PolicyController→TTL/ACK虚拟链路→幂等虚拟门锁/灯/警报；固定8/8（54/54检查）、随机256/256（6144事件）、6类不变量0违反、审计20/20；仅虚拟设备/虚拟tick、3张示例图重复调用，不计硬件16项、非真实家居集成或识别准确率/安全概率认证。"
        "下一步建议：锁定设备与开发权限→接真实相机/中继/功耗仪→先冻结判据做识别×功耗×时延×长稳真机验收；目前未采购、未适配、未实测，不能把QEMU/aarch64或现有接口当AR1/NPU/真机性能。"
    )
    return s


# ---------------------------------------------------------------------------
# 21 · hardware & simulation directory (16 rows)
# ---------------------------------------------------------------------------
HARDWARE_ROWS = [
    ("HP01", "弱光／逆光成像", "部分完成",
     "欠曝+眩光退化真查询：FP32 **e=5 TAR 294/306、检出608/610**；逆光 **e=4,g=30% 检出306、TAR86/306**；数字代理，不是 lux／镜头实测。"),
    ("HP02", "曝光控制与运动模糊抑制", "部分完成",
     "P1-C曝光策略：**e=4,b=8锁定→B=4px，FP32 TAR 291→300、INT8 252→293（/306）**；FAR 8→16／4→11；oracle，不是真机自动曝光。"),
    ("HP03", "有效识别距离设计", "部分完成",
     "下采样等效框高 **98→12px**，明显转折约30→18px；**s=0.20检出597、TAR259/306；s=0.10全检不出**；是等效像素，不是米制距离。"),
    ("HP04", "低功耗电路与算法", "部分完成",
     "A轨1000h口径：CR2032典型容量/理想转换下均功上限 **0.705mW**；按需采集+BLE中继 **4.39–46.54mJ/次**；是算式边界，无硬件实测。"),
    ("HP05", "纽扣电池供电方案", "部分完成",
     "A2数字化206点手册曲线：新鲜 **OCV3.1705V、IR10.396Ω**；**182mW连续175.2s触2.0V**走不满600s；不是电芯实测或电源设计验收。"),
    ("HP06", "摄像头按需唤醒", "部分完成",
     "A／A2只给按需采集+按需BLE中继的**时延—能量条件包络**与唤醒功耗门槛；未做传感前端、唤醒电路、驱动或端侧触发。"),
    ("HP07", "稳定运行 10 min", "部分完成",
     "A2在600s口径下给BLE中继+CR2032+初满理想缓冲 **48/48条件格**的通过边界；只单会话包络，**不是眼镜连续稳定10min**。"),
    ("HP08", "模块化扩展：蓝牙／Wi-Fi 6", "部分完成",
     "A2给BLE事务级模型：**2M+DLE、150,528B×2帧墙钟3.0805s、34.53mJ**；Wi-Fi6、模组、天线、射频与共存均未做，仅BLE协议仿真。"),
    ("HP09", "Android／Linux 嵌入式平台", "部分完成",
     "WSL2上用QEMU-user aarch64跑通真实引擎：**3帧与x86一致；目标18/18、Windows92/92、审计70项0问题**；非Android/AR1/真机，是虚拟目标。"),
    ("—", "可二次开发智能眼镜", "未开始",
     "缺实物与采购证据；雷鸟创新X仅拟选，未采购、未适配。"),
    ("—", "高通骁龙 AR1 Gen1 主控（示例）", "未开始",
     "无芯片实物、驱动或端侧实测；不把示例型号当作已选型。"),
    ("—", "芯片选型与开发环境搭建", "未开始",
     "尚未完成实物选型与开发环境；x86/WSL2/aarch64虚拟目标不作替代。"),
    ("—", "眼镜加装高灵敏度摄像头", "未开始",
     "无摄像头实物、装配或采集日志；成像退化只是数字条件仿真。"),
    ("—", "重量／材质／贴合舒适", "未开始",
     "无样机、人体测量或舒适性试验。"),
    ("—", "具有通信功能的手机", "未开始",
     "无真实手机对端；BLE是协议模型、SIL是回环HTTP。"),
    ("—", "云服务器租用", "未开始",
     "未交付常驻云服务；A4000仅39×610批量复算，不是已部署云端识别服务。"),
]
assert len(HARDWARE_ROWS) == 16


def add_rich_text(tf, text, *, size, base_color=BODY, bold_color=INK):
    p = tf.paragraphs[0]
    for i, part in enumerate(text.split("**")):
        if not part:
            continue
        strong = i % 2 == 1
        B.set_run(p.add_run(), part, size=size, bold=strong, color=bold_color if strong else base_color)


def slide_catalog(prs, page_no=21):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    B.content_header(s, tag="PART 03 · 工作目录", title="硬件与仿真｜工作成果目录", page_no=page_no, tag_w=2.24)
    B.takeaway(
        s, 1.975, "硬件层总览",
        "硬件16项：已完成0项／部分完成9项（8条件仿真＋1 ARM64虚拟目标）／未开始7项；部分完成≠验收，仍无实物完成项。",
        h=0.45, label_w=1.15, text_x_delta=1.48, text_size=11.1,
    )
    nrows = len(HARDWARE_ROWS) + 1
    shape = s.shapes.add_table(nrows, 4, Inches(M), Inches(2.515), Inches(CW), Inches(4.24))
    shape.name = "硬件与仿真层工作成果目录表（16项）"
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    widths = [0.60, 2.05, 8.52, 0.863]
    assert abs(sum(widths) - CW) < 0.002
    for col, w in zip(table.columns, widths):
        col.width = Inches(w)
    table.rows[0].height = Inches(0.32)
    for r in list(table.rows)[1:]:
        r.height = Inches(0.245)
    headers = ["编号", "工作项", "一句话结果／边界", "状态"]
    aligns = [PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER]
    for j, (h, al) in enumerate(zip(headers, aligns)):
        tf = style_cell(table.cell(0, j), INK, align=al, wrap=False)
        B.set_run(tf.paragraphs[0].add_run(), h, size=9.3, bold=True, color=WHITE)
    for i, (code, name, status, sentence) in enumerate(HARDWARE_ROWS, start=1):
        bg = WHITE if i % 2 else ROW_ALT
        tf = style_cell(table.cell(i, 0), B.PEACH_FILL if status == "部分完成" else NEUTRAL_FILL, align=PP_ALIGN.CENTER, wrap=False)
        B.set_run(tf.paragraphs[0].add_run(), code, size=8.1, bold=True, color=ORANGE_DARK if status == "部分完成" else MUTED)
        tf = style_cell(table.cell(i, 1), bg, wrap=False)
        B.set_run(tf.paragraphs[0].add_run(), name, size=8.3, bold=True, color=INK if status == "部分完成" else MUTED)
        tf = style_cell(table.cell(i, 2), bg, wrap=False)
        add_rich_text(tf, sentence, size=8.35, base_color=BODY if status == "部分完成" else MUTED,
                      bold_color=ORANGE_DARK if status == "部分完成" else MUTED)
        tf = style_cell(table.cell(i, 3), AMBER_FILL if status == "部分完成" else NEUTRAL_FILL, align=PP_ALIGN.CENTER, wrap=False)
        B.set_run(tf.paragraphs[0].add_run(), status, size=8.35, bold=True,
                  color=ORANGE_DARK if status == "部分完成" else MUTED)
    txt(s, M, 6.765, CW, 0.12,
        "口径：本页只列硬件16项；部分完成＝仅条件仿真、用户态虚拟目标或条件证据，不等于全部验收。依据：docs版 completed_work_catalog_20261219.md（2026-12-19）；未开始7项沿用原名、未另赋编号。",
        size=7.35, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "03 硬件与仿真部分的工作成果目录（硬件16项），依据docs版D:/code_in_vscode/vision_code/docs/completed_work_catalog_20261219.md（2026-12-19，随ARM64入账更新）。"
        "口径：已完成0项、部分完成9项〔8项条件仿真+1项ARM64用户态虚拟目标HP09〕、未开始7项；全树软件10/6/0、硬件0/9/7、全树10/15/7；当前Windows测试92/92、硬件接入/ARM64独立审计70/70。"
        "HP01–HP09编号沿用更新后的docs目录；未开始7项目录未给出编号，本表用—并保留原名，不擅造编号。"
        "注意：D:/collections2026/大创善后/工作目录/completed_work_catalog_20261219.md是同名旧副本，未同步，不能拿来生成本页；本页和备注均按docs版更新。"
        "部分完成不等于全部验收：HP01–08为条件仿真（数字退化/规范手册模型/理想假设），HP09为QEMU-user aarch64虚拟目标，不是Android/AR1/真机；未开始7项没有实物、采购、驱动或整机证据。"
        "为便于单行上屏，表中一句话在保留关键数字与边界的前提下压缩；完整一句话、依据和状态解释见docs目录。"
    )
    return s


def build(src=SRC, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 17

    # 03 chapter divider: rename only.
    update_text(prs.slides[13], "自定义章节", "硬件与仿真")

    # 03 overview replaces the empty template (currently slide 15, index 14).
    old_blank = prs.slides[14]
    assert len(old_blank.shapes) == 1 and old_blank.shapes[0].shape_type == 13
    for shp in list(old_blank.shapes):
        shp._element.getparent().remove(shp._element)

    overview = slide_overview(prs, 15, old_blank)
    assert overview is old_blank
    added = [slide_config(prs, 16), slide_imaging(prs, 17), slide_comm_power(prs, 18), slide_arm64(prs, 19), slide_route(prs, 20), slide_catalog(prs, 21)]
    assert len(added) == 6

    # Move six new pages before the old 04 placeholders (old index 15,16).
    sld_ids = prs.slides._sldIdLst
    ids = list(sld_ids)
    assert len(ids) == 23
    old17, new6 = ids[:17], ids[17:]
    reordered = old17[:15] + new6 + old17[15:]
    for el in list(sld_ids):
        sld_ids.remove(el)
    for el in reordered:
        sld_ids.append(el)
    assert len(prs.slides) == 23

    # Overview page: now 03 has real content.
    s2 = prs.slides[1]
    update_text(s2, "自定义章节", "硬件与仿真", first_only=True)
    # There are two identical placeholders; the previous update selected the 03 card because it is first.
    update_text(s2, "预留章节 · 可按需自定义主题", "成像边界 · 通信供电 · ARM64接入", first_only=True)

    # Late hardware accounting changed after ARM64 formal audit:
    # replace old P5 status-tree PNG with the official arm64partial crop and update notes.
    s5 = prs.slides[4]
    old_pic = [sh for sh in s5.shapes if sh.shape_type == 13 and sh.top > 914400]
    assert len(old_pic) == 1
    old_pic = old_pic[0]
    idx = list(s5.shapes._spTree).index(old_pic._element)
    old_name = old_pic.name
    left, top, width, height = old_pic.left, old_pic.top, old_pic.width, old_pic.height
    s5.shapes._spTree.remove(old_pic._element)
    new_pic = s5.shapes.add_picture(str(STATUS_PIC), left, top, width=width, height=height)
    sp_tree = s5.shapes._spTree
    sp_tree.remove(new_pic._element)
    sp_tree.insert(idx, new_pic._element)
    new_pic.name = "原申报软硬件任务树当前状态图（截至2026-12-19，ARM64虚拟目标入账后）"

    n4 = prs.slides[3].notes_slide.notes_text_frame
    old = "当前证据边界：PC软件原型与可复现条件仿真，硬件已完成0项、8项仅部分完成〔条件仿真〕；不表示智能眼镜已做出或通过实测。"
    new = "当前证据边界：PC软件原型与可复现条件仿真/虚拟目标，硬件已完成0项、9项部分完成〔8条件仿真+1 ARM64虚拟目标〕；不表示智能眼镜已做出或通过实测。"
    assert old in n4.text
    n4.text = n4.text.replace(old, new)

    n5 = prs.slides[4].notes_slide.notes_text_frame
    n5.text = (
        "来源：figures/identity_decision_tree_status_combined_20261219_arm64partial.png（2026-12-19，ARM64入账后；用与旧图同一裁框取前2500行，保留主树与图例）。"
        "全树32项：已完成10、部分完成15、未完成7。软件16项：10／6／0；硬件16项：0／9／7。"
        "硬件9项△＝8项条件仿真＋1项ARM64虚拟目标（HP09 Android/Linux嵌入式平台）；硬件已完成仍为0；没有硬件实物验收。"
    )
    n2 = prs.slides[1].notes_slide.notes_text_frame
    n2.text = n2.text.rstrip() + (
        " 03硬件与仿真（2026-12-19 ARM64入账后）：硬件16项=0已完成/9部分完成（8条件仿真+1 ARM64虚拟目标）/7未开始，全树10/15/7。"
        "雷鸟创新X系列仅为拟选应用载体，未采购、未适配、未实测；A2的CR2032/BLE不是雷鸟X的仿真，不能外推。"
    )

    # Force new section to start after page 13 as intended.
    assert len(prs.slides) == 23
    assert any(getattr(sh, "has_text_frame", False) and sh.text.strip() == "21" for sh in prs.slides[20].shapes)
    assert any(getattr(sh, "has_text_frame", False) and sh.text.strip() == "15" for sh in prs.slides[14].shapes)
    assert prs.slides[14].shapes and "硬件与仿真" in prs.slides[13].shapes[-1].text
    assert "04" in prs.slides[21].shapes[1].text
    prs.save(out)
    print("WROTE", out, out.stat().st_size)
    return out


if __name__ == "__main__":
    build()
