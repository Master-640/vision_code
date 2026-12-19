from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree as ET


ROOT = Path(__file__).resolve().parent
LOGO = ROOT / "official" / "lockup_1_trim.png"
ARCH_FIGURE = ROOT.parents[1] / "figures" / "fig1_glassid_architecture.png"
TASK_TREE_FIGURE = ROOT / "task_tree_top_3050.png"
FRAMEWORK_FIGURE = Path(r"D:\collections2026\大创善后\GlassID_项目框架图_示意.png")
DEFAULT_OUT = ROOT / "draft_template.pptx"

ARCH_NOTES = (
    "事实边界（2026-12-19）：图中软件主链与 README 架构一致。"
    "“不占 GPU”指当前 CPUExecutionProvider 实现，不是算法不变量。"
    "“原始嵌入不落库”指不保留逐次观测的原始嵌入，SQLite 仍保存每人的聚合原型向量；"
    "查询成本随身份数增长，重复注册只更新同一行均值。"
    "“DEFER→请求第二帧”是解析器与离线两帧协议的概念流程：resolve() 需要调用方传入两帧嵌入，"
    "返回状态只有 identified／abstain；本机回环 HTTP 入口当前固定 max_frames=1，未自动请求第二帧。"
)

SW, SH = 13.333, 7.5
M, RIGHT = 0.65, 12.683
CONTENT_W = RIGHT - M

# 南方科技大学 VIS 标准色：南科大橙 / 南科大墨绿；其余为同色系的浅色与中性色。
ORANGE = RGBColor(0xED, 0x6C, 0x00)
ORANGE_DARK = RGBColor(0xB9, 0x4B, 0x00)
ORANGE_SOFT = RGBColor(0xF5, 0x9A, 0x52)
ORANGE_NUMBER = RGBColor(0xF0, 0xAD, 0x7A)
INK = RGBColor(0x00, 0x3F, 0x43)
BODY = RGBColor(0x28, 0x36, 0x39)
MUTED = RGBColor(0x62, 0x73, 0x75)
HAIRLINE = RGBColor(0xD9, 0xE1, 0xDD)
PEACH_LINE = RGBColor(0xF8, 0xD9, 0xC2)
PEACH_FILL = RGBColor(0xFF, 0xF4, 0xEA)
PEACH_BORDER = RGBColor(0xF0, 0xD2, 0xBA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

TITLE_FONT = "华文中宋"
BODY_FONT = "微软雅黑"


def set_run(run, text, *, font=BODY_FONT, size=14, bold=False, color=BODY):
    run.text = text
    fmt = run.font
    fmt.name = font
    fmt.size = Pt(size)
    fmt.bold = bold
    fmt.italic = False
    fmt.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", font)
    return run


def new_textbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP, margins=(0, 0, 0, 0)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margins]
    return box


def paragraph(tf, first=False, *, align=PP_ALIGN.LEFT, space_after=0, line_spacing=1.0):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    return p


def add_text(slide, x, y, w, h, text, *, font=BODY_FONT, size=14, bold=False,
             color=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.0):
    box = new_textbox(slide, x, y, w, h, anchor=anchor)
    p = paragraph(box.text_frame, first=True, align=align, line_spacing=line_spacing)
    set_run(p.add_run(), text, font=font, size=size, bold=bold, color=color)
    return box


def add_lines(slide, x, y, w, h, lines, *, size=14, bold=False, color=BODY,
              line_spacing=1.0):
    box = new_textbox(slide, x, y, w, h)
    for i, text in enumerate(lines):
        p = paragraph(box.text_frame, first=(i == 0), line_spacing=line_spacing)
        set_run(p.add_run(), text, size=size, bold=bold, color=color)
    return box


def no_line(shape):
    shape.line.fill.background()


def add_rect(slide, x, y, w, h, fill, *, line=None, line_width=0.8, rounded=False,
             radius=None, dash=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and radius is not None:
        shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.shadow.inherit = False
    # python-pptx 会给自选图形写入主题样式引用；本稿的填充、描边均显式设置，
    # 去掉该引用以免 Office/LibreOffice 再套用主题阴影。
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    if line is None:
        no_line(shape)
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
        if dash is not None:
            shape.line.dash_style = dash
    if shape.has_text_frame:
        shape.text_frame.text = ""
    return shape


def add_pill(slide, x, y, w, text, *, h=0.31, size=11.0, fill=ORANGE):
    shape = add_rect(slide, x, y, w, h, fill, rounded=True, radius=0.5)
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = 0
    p = paragraph(tf, first=True, align=PP_ALIGN.CENTER)
    set_run(p.add_run(), text, size=size, bold=True, color=WHITE)
    return shape


def brand_header(slide, *, page_no=None, logo_w=2.62, logo_y=0.155, heavy_rule=False):
    # 顶部双色橙线：与参考稿的细顶边呼应，不再保留原稿的深蓝与红色。
    add_rect(slide, 0, 0, SW, 0.065, ORANGE if heavy_rule else PEACH_LINE)
    add_rect(slide, 0, 0, 3.10, 0.065, ORANGE)
    slide.shapes.add_picture(str(LOGO), Inches(M), Inches(logo_y), width=Inches(logo_w))
    footer(slide, page_no=page_no)


def footer(slide, *, page_no=None):
    add_rect(slide, M, 7.07, CONTENT_W, 0.009, HAIRLINE)
    add_text(slide, M, 7.13, 6.8, 0.23,
             "南方科技大学　·　组会汇报", size=9, color=MUTED)
    if page_no is not None:
        add_text(slide, 11.78, 7.13, 0.90, 0.23, f"{page_no:02d}",
                 size=9, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)


def content_header(slide, *, tag, title, page_no, tag_w=1.44):
    brand_header(slide, page_no=page_no)
    add_pill(slide, M, 0.89, tag_w, tag)
    add_text(slide, M, 1.215, 11.95, 0.52, title,
             font=TITLE_FONT, size=28, bold=True, color=INK)
    add_rect(slide, M, 1.84, CONTENT_W, 0.009, HAIRLINE)


def takeaway(slide, y, label, text, *, h=0.70, label_w=1.15, text_x_delta=1.49, text_size=15):
    add_rect(slide, M, y, CONTENT_W, h, PEACH_FILL, line=PEACH_BORDER, rounded=True, radius=0.14)
    add_rect(slide, M + 0.005, y + 0.105, 0.075, h - 0.21, ORANGE)
    add_text(slide, M + 0.225, y + (h - 0.27) / 2 - 0.005, label_w, 0.27,
             label, size=11.5, bold=True, color=ORANGE_DARK, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, M + text_x_delta, y + 0.04, CONTENT_W - text_x_delta - 0.20, h - 0.08,
             text, size=text_size, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)


def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    brand_header(s, page_no=None, logo_w=3.05, logo_y=0.20)
    add_text(s, M, 2.14, 11.98, 0.70, "在此输入组会汇报标题",
             font=TITLE_FONT, size=34, bold=True, color=INK)
    add_text(s, M, 2.86, 11.70, 0.46, "可补充一行副标题，用来说明研究主题或本次汇报范围",
             size=15, color=MUTED)
    add_rect(s, M, 3.59, 2.15, 0.06, ORANGE)
    add_text(s, M, 4.87, 7.9, 0.42, "汇报人：姓名", font=TITLE_FONT, size=17, bold=True, color=INK)
    add_text(s, M, 5.35, 7.9, 0.33, "20XX.XX.XX", size=13, color=MUTED)
    return s


def slide_overview(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="工作概览", title="工作概览", page_no=page_no, tag_w=1.30)

    takeaway(s, 2.00, "本周总结", "在此填写本周总结：核心进展、关键结论与待讨论问题。", h=0.82)

    gap = 0.32
    card_w = 5.58
    card_y, card_h, card_gap = 2.975, 0.78, 0.11
    cards = [
        ("01", "背景：总体架构与指标", "研究问题 · 架构图 · 任务图 · 指标口径"),
        ("02", "自定义章节", "预留章节 · 可按需自定义主题"),
        ("03", "自定义章节", "预留章节 · 可按需自定义主题"),
        ("04", "自定义章节", "预留章节 · 可按需自定义主题"),
    ]
    # 四个编号卡片在左侧纵向排列；右侧保留 6.133 × 3.45 in 的空白区，
    # 约为 16:9，用于后续直接插入图片。
    for i, (num, heading, hint) in enumerate(cards):
        y = card_y + i * (card_h + card_gap)
        add_rect(s, M, y, card_w, card_h, WHITE, line=PEACH_BORDER,
                 rounded=True, radius=0.09)
        add_rect(s, M + 0.004, y + 0.135, 0.075, card_h - 0.27, ORANGE)
        add_text(s, M + 0.30, y + 0.115, 0.80, 0.42, num,
                 font=TITLE_FONT, size=22, bold=True, color=ORANGE_NUMBER)
        add_text(s, M + 1.10, y + 0.090, card_w - 1.42, 0.36, heading,
                 size=16.5, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, M + 1.105, y + 0.445, card_w - 1.42, 0.25, hint,
                 size=11.5, color=MUTED)

    # 架构图保持原始比例，在右下方预留区（总结条以下、页脚以上）内尽量放大并居中。
    area_x, area_w = M + card_w + gap, RIGHT - (M + card_w + gap)
    area_y, area_h = 2.90, 4.10
    picture = s.shapes.add_picture(str(ARCH_FIGURE), Inches(area_x), Inches(area_y),
                                   height=Inches(area_h))
    picture.left = int(Inches(area_x) + (Inches(area_w) - picture.width) / 2)
    picture.name = "GlassID 软件原型架构图"
    picture._element.nvPicPr.cNvPr.set(
        "descr", "GlassID 软件原型架构：预训练ONNX感知主干、SQLite身份原型库、可靠性感知解析。")
    s.notes_slide.notes_text_frame.text = ARCH_NOTES
    return s


def slide_background_architecture(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 01", title="研究问题与总体架构", page_no=page_no)

    picture = s.shapes.add_picture(str(ARCH_FIGURE), Inches(M), Inches(1.96), height=Inches(4.93))
    picture.name = "GlassID 软件原型总体架构图"
    picture._element.nvPicPr.cNvPr.set(
        "descr", "GlassID 软件原型架构：预训练ONNX感知主干、SQLite身份原型库、可靠性感知解析。")
    side_x = M + picture.width / 914400 + 0.37
    side_w = RIGHT - side_x

    add_rect(s, side_x, 1.96, side_w, 1.62, PEACH_FILL, line=PEACH_BORDER,
             rounded=True, radius=0.09)
    add_rect(s, side_x + 0.006, 2.09, 0.06, 1.36, ORANGE)
    add_text(s, side_x + 0.24, 2.09, 2.2, 0.28, "核心问题",
             size=12.5, bold=True, color=ORANGE_DARK)
    add_lines(s, side_x + 0.24, 2.43, side_w - 0.46, 1.04, [
        "如何让冻结主干的 GlassID",
        "在证据不足时不硬报 Top-1，",
        "而是按校准门槛选择立即识别、",
        "暂缓补一帧或弃权？",
    ], size=17, bold=True, color=INK, line_spacing=1.10)

    add_rect(s, side_x, 3.86, 0.06, 0.28, ORANGE)
    add_text(s, side_x + 0.18, 3.815, side_w - 0.18, 0.34, "三步读图",
             size=15, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    reading = [
        ("01", "冻结的感知主干",
         ["YuNet 检脸 → 五点对齐 112×112 →",
          "MobileFaceNet 512 维 L2 嵌入。"]),
        ("02", "紧凑的身份原型库",
         ["SQLite 每人 1 个原型＋观测计数；",
          "不保留逐次的原始观测嵌入。"]),
        ("03", "可靠性感知解析",
         ["首帧看最高相似度 s1 与候选间隔 m；",
          "未过门才融合第二帧，仍不可靠则弃权。"]),
    ]
    for i, (num, label, desc) in enumerate(reading):
        y = 4.24 + i * 0.81
        add_rect(s, side_x, y, side_w, 0.72, WHITE, line=PEACH_BORDER,
                 rounded=True, radius=0.10)
        add_text(s, side_x + 0.17, y + 0.155, 0.44, 0.34, num,
                 font=TITLE_FONT, size=18, bold=True, color=ORANGE_NUMBER,
                 anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, side_x + 0.64, y + 0.075, side_w - 0.80, 0.27, label,
                 size=13, bold=True, color=INK)
        add_lines(s, side_x + 0.64, y + 0.335, side_w - 0.80, 0.35, desc,
                  size=10.3, color=BODY, line_spacing=1.0)

    add_text(s, side_x, 6.685, side_w, 0.20, "GlassID 软件原型 · 当前 CPU 推理 · 非硬件实测",
             size=8.8, color=MUTED)
    s.notes_slide.notes_text_frame.text = ARCH_NOTES
    return s


def slide_project_framework(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 01", title="我们在解决什么问题", page_no=page_no)
    picture = s.shapes.add_picture(
        str(FRAMEWORK_FIGURE), Inches(M), Inches(1.985), width=Inches(CONTENT_W))
    picture.name = "GlassID 项目问题与三阶段框架示意"
    picture._element.nvPicPr.cNvPr.set(
        "descr", "GlassID 项目框架示意：戴智能眼镜的用户看到一个人，本地提特征并比对少量注册样本，可靠则报姓名，不够可靠则暂缓再取一帧，仍不可靠则弃权。")
    s.notes_slide.notes_text_frame.text = (
        "问题句已经用户确认（2026-12-19）。图为目标场景示意，人物为矢量示意，不是实拍用户，不是眼镜实物。"
        "三步主线：受限眼镜端取一帧；冻结模型提特征，与本地少量注册样本形成的原型比对；可靠性解析决定报姓名、暂缓再取一帧或弃权。"
        "图中‘暂缓，再取一帧’是研究原型按需两帧协议的概念流程；当前本机回环HTTP入口固定单帧，自动取帧闭环未实现。"
        "当前证据边界：PC软件原型与可复现条件仿真，硬件已完成0项、8项仅部分完成〔条件仿真〕；不表示智能眼镜已做出或通过实测。"
    )
    return s


def slide_tasks(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    brand_header(s, page_no=page_no)

    pic_w = 12.6
    picture = s.shapes.add_picture(
        str(TASK_TREE_FIGURE), Inches((SW - pic_w) / 2), Inches(1.04), width=Inches(pic_w))
    picture.name = "原申报软硬件任务树当前状态图（截至2026-12-19，仿真计部分完成）"
    picture._element.nvPicPr.cNvPr.set(
        "descr", "最新软硬件任务树上半区：软件16项已完成10、部分完成6、未完成0；硬件16项已完成0、部分完成8（均为条件仿真）、未完成8。")

    add_rect(s, M, 6.52, CONTENT_W, 0.46, PEACH_FILL, line=PEACH_BORDER,
             rounded=True, radius=0.16)
    add_rect(s, M + 0.006, 6.615, 0.068, 0.27, ORANGE)
    add_text(s, M + 0.22, 6.615, 1.05, 0.27, "读图重点",
             size=10.6, bold=True, color=ORANGE_DARK, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, M + 1.33, 6.555, CONTENT_W - 1.50, 0.39,
             "软件已有可运行与验证证据；硬件无完成项，8 项△均为条件仿真，不是实物或整机验收。",
             size=11.5, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = (
        "来源：figures/identity_decision_tree_status_combined_20261219_p1partial.png（2026-12-19）。"
        "本页仅截取该图的标题、任务树、状态图例与原图口径注释，省略下方四块证据面板以便投影阅读。"
        "全树32项：已完成10、部分完成14、未完成8。软件16项：10／6／0；硬件16项：0／8／8。"
        "硬件8项△全部仅来自可复现条件仿真，不代表已有眼镜实物、驱动、模组或整机验收。"
    )
    return s


def _style_table_cell(cell, fill, *, align=PP_ALIGN.LEFT):
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tc_pr.find(qn(tag))
        if old is not None:
            tc_pr.remove(old)
    for i, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = etree.Element(qn(tag), w=str(int(0.75 * 12700)), cap="flat", cmpd="sng", algn="ctr")
        solid = etree.SubElement(ln, qn("a:solidFill"))
        clr = etree.SubElement(solid, qn("a:srgbClr"))
        clr.set("val", str(HAIRLINE) if fill not in (INK,) else str(INK))
        dash = etree.SubElement(ln, qn("a:prstDash"))
        dash.set("val", "solid")
        tc_pr.insert(i, ln)
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    cell.margin_left = cell.margin_right = Inches(0.12)
    cell.margin_top = cell.margin_bottom = Inches(0.04)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.paragraphs[0].alignment = align
    tf.paragraphs[0].space_before = Pt(0)
    tf.paragraphs[0].space_after = Pt(0)
    return tf


def slide_metrics(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 01", title="三项关键指标与主结果", page_no=page_no)
    takeaway(s, 1.975, "一句话读法",
             "Top-1 看闭集排序；FAR 看陌生人是否被误放行；TAR 看本人是否被正确接受。",
             h=0.72, label_w=1.15, text_x_delta=1.45, text_size=14.5)

    table_shape = s.shapes.add_table(4, 5, Inches(M), Inches(2.98), Inches(CONTENT_W), Inches(3.17))
    table_shape.name = "三项关键指标定义与主结果表"
    table = table_shape.table
    table.first_row = False
    table.horz_banding = False
    widths = [1.72, 4.25, 1.05, 2.48, 2.533]
    for col, width in zip(table.columns, widths):
        col.width = Inches(width)
    table.rows[0].height = Inches(0.53)
    for row in list(table.rows)[1:]:
        row.height = Inches(0.88)

    headers = ["指标", "定义（固定留出集口径）", "方向", "FP32 留出测试集", "INT8 留出测试集"]
    for j, heading in enumerate(headers):
        tf = _style_table_cell(table.cell(0, j), INK,
                               align=PP_ALIGN.LEFT if j in (0, 1) else PP_ALIGN.CENTER)
        set_run(tf.paragraphs[0].add_run(), heading, size=12.6, bold=True, color=WHITE)

    rows = [
        ("闭环 Top-1", "准确率",
         "known 查询中，与已注册原型余弦相似度最高的身份就是真实身份的比例；不设阈值。",
         "越高越好", "305/306 = 99.67%", "305/306 = 99.67%"),
        ("FAR", "误接受率",
         "unknown 查询中，最高相似度达到该模型阈值、被任一已注册原型接受的比例。",
         "越低越好", "16/304 = 5.26%", "12/304 = 3.95%"),
        ("TAR", "正确接受率",
         "known 查询中，最高相似度达到阈值且被接受的身份正确的比例。",
         "越高越好", "303/306 = 99.02%", "301/306 = 98.37%"),
    ]
    for i, (name, cn_name, definition, direction, fp32, int8) in enumerate(rows, start=1):
        bg = WHITE if i % 2 else RGBColor(0xFF, 0xFB, 0xF7)
        tf = _style_table_cell(table.cell(i, 0), PEACH_FILL)
        p = tf.paragraphs[0]
        set_run(p.add_run(), name, size=13.6, bold=True, color=ORANGE_DARK)
        p2 = tf.add_paragraph()
        p2.space_before = Pt(0)
        p2.space_after = Pt(0)
        set_run(p2.add_run(), cn_name, size=12.2, bold=True, color=INK)

        tf = _style_table_cell(table.cell(i, 1), bg)
        set_run(tf.paragraphs[0].add_run(), definition, size=13, color=BODY)
        tf = _style_table_cell(table.cell(i, 2), bg, align=PP_ALIGN.CENTER)
        set_run(tf.paragraphs[0].add_run(), direction, size=12.8, bold=True, color=INK)
        for j, value in ((3, fp32), (4, int8)):
            tf = _style_table_cell(table.cell(i, j), bg, align=PP_ALIGN.CENTER)
            set_run(tf.paragraphs[0].add_run(), value, size=13.4, bold=True, color=INK)

    add_rect(s, M, 6.25, CONTENT_W, 0.62, PEACH_FILL, line=PEACH_BORDER,
             rounded=True, radius=0.12)
    add_rect(s, M + 0.006, 6.355, 0.068, 0.41, ORANGE)
    add_text(s, M + 0.22, 6.42, 0.95, 0.27, "口径注",
             size=10.5, bold=True, color=ORANGE_DARK, anchor=MSO_ANCHOR.MIDDLE)
    add_lines(s, M + 1.16, 6.32, CONTENT_W - 1.33, 0.48, [
        "固定 LFW 人物隔离留出集：known 306 张、unknown 304 张，分母不同。FAR/TAR 用校准集选定的模型阈值；Top-1 不设阈值。",
        "阈值：FP32 0.275、INT8 0.305（均来自校准集）。以上为软件原型主结果，不是摄像头、眼镜整机或部署风险保证。",
    ], size=9.6, color=BODY, line_spacing=1.05)
    s.notes_slide.notes_text_frame.text = (
        "指标口径：docs/main_metrics_and_data_split.md（2026-12-17）与 README.md 主指标节。"
        "固定留出测试集305人/1220张，其中153个known身份、152个unknown身份；known和unknown各取后两张查询，"
        "故known查询306张、unknown查询304张。Top-1不设阈值；FAR/TAR由各模型阈值决定。"
        "以上数值为当前PC软件原型的固定LFW留出集主结果，不能外推为跨库、摄像头或眼镜整机保证。"
    )
    return s


def slide_chapter(prs, number, title):
    """极简大章节分割页：只保留校标、章节序号和章节名。"""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(str(LOGO), Inches(M), Inches(0.24), width=Inches(2.98))
    add_text(s, M + 0.01, 2.86, 1.20, 0.47, number,
             font=TITLE_FONT, size=27, bold=True, color=ORANGE)
    add_text(s, M, 3.29, 11.95, 0.96, title,
             font=TITLE_FONT, size=54, bold=True, color=INK)
    return s


def slide_logo_only(prs):
    """空白内容页：只有校标，其余完全留白。"""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(str(LOGO), Inches(M), Inches(0.24), width=Inches(2.98))
    return s


def slide_section(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    brand_header(s, page_no=page_no)
    add_pill(s, M, 0.89, 1.48, "PART 01")
    add_rect(s, M, 1.35, 2.10, 0.052, ORANGE)
    add_text(s, M, 1.56, 11.90, 0.74, "研究进展",
             font=TITLE_FONT, size=40, bold=True, color=INK)
    add_text(s, M, 2.57, 10.80, 0.40, "在此用一句话概括本章节的主题或核心内容",
             size=15.5, color=MUTED)
    return s


def slide_key_points(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 01", title="研究背景与核心问题", page_no=page_no)
    rows = [
        ("01", "研究背景", "在此填写研究背景、应用场景，以及已有工作尚未解决的问题。"),
        ("02", "方法思路", "在此概述技术路线、实验设计或分析框架。"),
        ("03", "阶段结论", "在此概括对应的阶段成果、主要发现或结论。"),
    ]
    ys = [2.135, 3.275, 4.415]
    for i, ((num, label, desc), y) in enumerate(zip(rows, ys)):
        add_rect(s, M, y + 0.075, 0.068, 0.66, ORANGE)
        add_text(s, M + 0.245, y + 0.065, 0.68, 0.57, num,
                 font=TITLE_FONT, size=22, bold=True, color=ORANGE, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, M + 0.93, y + 0.085, 1.72, 0.49, label,
                 size=17.5, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, M + 2.52, y + 0.09, CONTENT_W - 2.52, 0.56, desc,
                 size=15.0, color=BODY, anchor=MSO_ANCHOR.MIDDLE)
        if i < len(rows) - 1:
            add_rect(s, M + 0.245, y + 0.96, CONTENT_W - 0.245, 0.009, PEACH_BORDER)
    takeaway(s, 5.77, "本页小结", "在此填写本页最重要的一条结论，建议控制在两行以内。",
             h=0.72, label_w=1.10, text_x_delta=1.44)
    return s


def slide_figure(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 01", title="结果展示｜图表与解读", page_no=page_no)

    fx, fy, fw, fh = M, 2.07, 7.40, 3.80
    add_rect(s, fx, fy, fw, fh, RGBColor(0xFF, 0xFB, 0xF7),
             line=PEACH_BORDER, rounded=True, radius=0.055,
             dash=MSO_LINE_DASH_STYLE.DASH)
    cx = fx + fw / 2
    plus = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.29), Inches(fy + 0.92),
                              Inches(0.58), Inches(0.58))
    plus.fill.solid()
    plus.fill.fore_color.rgb = RGBColor(0xFF, 0xE6, 0xD2)
    no_line(plus)
    plus.shadow.inherit = False
    style = plus._element.find(qn("p:style"))
    if style is not None:
        plus._element.remove(style)
    ptf = plus.text_frame
    ptf.clear()
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = paragraph(ptf, first=True, align=PP_ALIGN.CENTER)
    set_run(pp.add_run(), "+", font="Arial", size=25, bold=False, color=ORANGE)
    add_text(s, fx + 0.25, fy + 1.70, fw - 0.50, 0.40, "在此插入图表或图片",
             size=16.5, bold=True, color=INK, align=PP_ALIGN.CENTER)
    add_text(s, fx + 0.25, fy + 2.20, fw - 0.50, 0.29, "将图表置于此处，并在右侧提炼读图要点",
             size=10.5, color=MUTED, align=PP_ALIGN.CENTER)

    rx = 8.30
    add_rect(s, rx, 2.12, 0.062, 0.28, ORANGE)
    add_text(s, rx + 0.19, 2.065, 3.80, 0.38, "图表解读", size=17, bold=True, color=INK,
             anchor=MSO_ANCHOR.MIDDLE)
    items = [
        ("01", "主要趋势", "在此描述主要趋势、关键变化或异常点。"),
        ("02", "证据说明", "在此补充数据来源、对比条件或关键证据。"),
        ("03", "结论启示", "在此说明图表支持的结论与下一步行动。"),
    ]
    rys = [2.79, 3.72, 4.65]
    for i, ((num, label, desc), y) in enumerate(zip(items, rys)):
        add_text(s, rx, y, 0.42, 0.28, num, font=TITLE_FONT, size=14, bold=True, color=ORANGE)
        add_text(s, rx + 0.48, y - 0.025, 3.82, 0.34, label, size=15.5, bold=True, color=INK)
        add_text(s, rx + 0.48, y + 0.39, 3.84, 0.48, desc, size=12.5, color=BODY, line_spacing=1.12)
        if i < len(items) - 1:
            add_rect(s, rx + 0.48, y + 0.92, 3.82, 0.009, PEACH_BORDER)

    takeaway(s, 6.075, "结论", "在此凝练图表支持的核心结论，建议不超过一行。",
             h=0.64, label_w=0.70, text_x_delta=1.05, text_size=15)
    return s


def slide_discussion(prs, page_no):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    content_header(s, tag="PART 02", title="讨论与下一步计划", page_no=page_no)

    gap = 0.29
    cw = (CONTENT_W - gap) / 2
    y, h = 2.075, 3.43

    # 左：待解决的问题
    add_rect(s, M, y, cw, h, WHITE, line=PEACH_BORDER, rounded=True, radius=0.06)
    add_rect(s, M + 0.36, y + 0.32, 0.062, 0.32, ORANGE)
    add_text(s, M + 0.54, y + 0.255, cw - 0.90, 0.44, "待解决的问题", size=19, bold=True, color=INK,
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, M + 0.38, y + 0.92, cw - 0.76, 0.009, PEACH_BORDER)
    left_tf = new_textbox(s, M + 0.38, y + 1.18, cw - 0.72, 2.45).text_frame
    left_items = [
        ("问题一", "在此描述现象、影响与已有尝试。"),
        ("问题二", "在此补充条件、数据或资源方面的限制。"),
        ("风险点", "在此注明影响范围、优先级或潜在风险。"),
        ("需讨论", "在此写下希望得到的建议或需要确认的事项。"),
    ]
    for j, (label, text) in enumerate(left_items):
        p = paragraph(left_tf, first=(j == 0), line_spacing=1.15, space_after=9)
        set_run(p.add_run(), "●  ", font="Arial", size=8, bold=True, color=ORANGE)
        set_run(p.add_run(), label + "　", size=15, bold=True, color=INK)
        set_run(p.add_run(), text, size=13.5, color=BODY)

    # 右：下一步计划（浅橙底，提示行动项）
    rx = M + cw + gap
    add_rect(s, rx, y, cw, h, PEACH_FILL, line=PEACH_BORDER, rounded=True, radius=0.06)
    add_rect(s, rx + 0.36, y + 0.32, 0.062, 0.32, ORANGE)
    add_text(s, rx + 0.54, y + 0.255, cw - 0.90, 0.44, "下一步计划", size=19, bold=True, color=INK,
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, rx + 0.38, y + 0.92, cw - 0.76, 0.009, PEACH_BORDER)
    right_tf = new_textbox(s, rx + 0.38, y + 1.18, cw - 0.72, 2.45).text_frame
    right_items = [
        ("计划一", "在此填写下周要完成的任务与预期产出。"),
        ("计划二", "在此填写对应的验证方式、时间节点或分工。"),
        ("计划三", "在此补充里程碑、交付物或负责人。"),
        ("需支持", "在此注明所需的数据、算力、设备或协作。"),
    ]
    for j, (label, text) in enumerate(right_items):
        p = paragraph(right_tf, first=(j == 0), line_spacing=1.15, space_after=9)
        set_run(p.add_run(), "●  ", font="Arial", size=8, bold=True, color=ORANGE)
        set_run(p.add_run(), label + "　", size=15, bold=True, color=ORANGE_DARK)
        set_run(p.add_run(), text, size=13.5, color=BODY)
    takeaway(s, 5.79, "本周重点", "在此填写优先级最高的任务，以及需要优先解决的关键问题。",
             h=0.70, label_w=1.12, text_x_delta=1.48)
    return s


def slide_closing(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    brand_header(s, page_no=None)
    add_text(s, 0, 2.55, SW, 0.83, "感谢聆听！", font=TITLE_FONT, size=40, bold=True,
             color=ORANGE, align=PP_ALIGN.CENTER)
    add_rect(s, (SW - 1.72) / 2, 3.65, 1.72, 0.058, ORANGE)
    add_text(s, 0, 3.95, SW, 0.45, "欢迎批评指正　｜　Q&A", size=17, bold=True, color=INK,
             align=PP_ALIGN.CENTER)
    return s


def restyle_theme(prs):
    theme_part = prs.slide_masters[0].part.part_related_by(RT.THEME)
    root = etree.fromstring(theme_part.blob)
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    colors = {
        "dk1": "003F43", "lt1": "FFFFFF", "dk2": "283639", "lt2": "FFF4EA",
        "accent1": "ED6C00", "accent2": "C65300", "accent3": "F59A52",
        "accent4": "FAD2B4", "accent5": "FFF0E4", "accent6": "627375",
        "hlink": "B94B00", "folHlink": "627375",
    }
    for el in root.xpath("//a:clrScheme/*", namespaces=ns):
        name = etree.QName(el).localname
        if name not in colors:
            continue
        for child in list(el):
            el.remove(child)
        c = etree.SubElement(el, qn("a:srgbClr"))
        c.set("val", colors[name])
    for kind, face in (("majorFont", TITLE_FONT), ("minorFont", BODY_FONT)):
        for el in root.xpath(f"//a:fontScheme/a:{kind}/a:latin | //a:fontScheme/a:{kind}/a:ea", namespaces=ns):
            el.set("typeface", face)
    theme_part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def build(out):
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    restyle_theme(prs)
    slide_cover(prs)
    slide_overview(prs, 2)
    slide_chapter(prs, "01", "背景：总体架构与指标")
    slide_project_framework(prs, 4)
    slide_tasks(prs, 5)
    slide_metrics(prs, 6)
    for number in ("02", "03", "04"):
        slide_chapter(prs, number, "自定义章节")
        slide_logo_only(prs)

    cp = prs.core_properties
    cp.title = "南方科技大学简洁组会汇报模板（橙色）"
    cp.subject = "组会汇报 / 学术汇报通用模板"
    cp.author = "模板"
    cp.last_modified_by = "模板"
    cp.keywords = "南方科技大学;组会汇报;PPT模板;简洁;橙色"
    cp.comments = "基于所提供的组会汇报稿的版式结构提取，使用南方科技大学官方标识与标准橙色重新设计。"
    prs.save(out)
    print(f"saved {out} ({Path(out).stat().st_size} bytes)")


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    build(output)
