from __future__ import annotations

import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import build_sustech_template as B  # noqa: E402


SOURCE = WORK / "before_add_software_catalog_20261219.pptx"
OUT = WORK / "draft_software_catalog_stage.pptx"

TEAL_FILL = RGBColor(0xE7, 0xF3, 0xEE)
TEAL_TEXT = RGBColor(0x09, 0x6A, 0x59)
AMBER_FILL = RGBColor(0xFF, 0xF1, 0xD8)
ROW_ALT = RGBColor(0xFF, 0xFB, 0xF5)


def set_single_run(shapes, old, new, *, first_only=False):
    hits = [sh for sh in shapes if getattr(sh, "has_text_frame", False) and sh.text.strip() == old]
    if first_only:
        hits = hits[:1]
    assert len(hits) == 1, (old, len(hits))
    r = hits[0].text_frame.paragraphs[0].runs[0]
    r.text = new


def style_cell(cell, fill, *, align=PP_ALIGN.LEFT):
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tc_pr.find(qn(tag))
        if old is not None:
            tc_pr.remove(old)
    border = B.WHITE if fill == B.INK else B.HAIRLINE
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
    cell.margin_left = cell.margin_right = Inches(0.085)
    cell.margin_top = cell.margin_bottom = Inches(0.015)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.clear()
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    p.line_spacing = 1.0
    return tf


def add_rich(tf, text, *, size, base_color=B.BODY, bold_color=B.INK):
    p = tf.paragraphs[0]
    for i, part in enumerate(text.split("**")):
        if not part:
            continue
        strong = i % 2 == 1
        B.set_run(p.add_run(), part, size=size, bold=strong,
                  color=bold_color if strong else base_color)


ROWS = [
    ("S01", "人脸检测", "已完成",
     "冻结 YuNet 接入真实主链；核心留出集 clean 检出 **610/610**，漏检按闭环失败计。"),
    ("S02", "特征提取", "已完成",
     "五点对齐后由冻结 MobileFaceNet 提取 **512 维嵌入**；主协议 2,440 张 CPU 观测约 **23.1 s**。"),
    ("S03", "相似度比对", "已完成",
     "归一化原型与查询做余弦排序，取最高分及候选间隔；200 人闭集 Top-1 **392/400＝98.0%**。"),
    ("S04", "512 维人脸特征", "已完成",
     "输出并持久化 **L2 归一化 512 维嵌入**，供单原型身份库合并与 1:N 余弦检索。"),
    ("S05", "低频优先动态缓存", "已完成",
     "容量 8、滑窗 512；低频组命中 **57/185＝30.81%**（LRU 13.51%），但全体 **5.07%** 低于 LRU／LFU。"),
    ("S06", "TCP 双向认证通信", "已完成",
     "本机回环 TLS 1.3 mTLS：**30/30** 合法会话通过、**20/20** 负例拒绝，4 MiB 回显 69.3 MiB/s；未接入默认识别路径或真实云端。"),
    ("S07", "数据库查询／修改接口", "已完成",
     "SQLite 单原型库支持增删改查、旧库自动迁移；只存**归一化原型与计数**，不存原始嵌入或来源图。"),
    ("S08", "识别算法量化与裁剪", "已完成",
     "静态 INT8 体积 **−73.0%**（12.99→3.51 MiB），结构化通道裁剪 **−18.05%**；Top-1 305/306、TAR 301/306，主收益是体积且特征非等价。"),
    ("S09", "检测→提取→比对接口", "已完成",
     "**GlassIDEngine** 串起检测、五点对齐、嵌入、余弦比对与可靠性决策，供脚本与回环 HTTP 复用。"),
    ("S10", "准确率／实时性／稳定性测试", "已完成",
     "核心 610 留出集 FP32：Top-1 **305/306**、TAR **303/306**、FAR **16/304**；500 帧均值 37.46 ms，22.7 分钟无应用异常，非 24 h 长稳。"),
    ("PS01", "多模态动态加权融合", "部分完成",
     "人脸＋声纹双模态链路已搭并在 CREMA-D 探索动态质量加权；预注册 **NOT_SUPPORTED**，仅部分证据。"),
    ("PS02", "PostgreSQL 多模态主库", "部分完成",
     "实际交付 SQLite 单原型库；PostgreSQL 多模态主库未实现。"),
    ("PS03", "虹膜纹理／声纹特征", "部分完成",
     "已接 WeSpeaker ResNet34-LM 做声纹探索；虹膜纹理尚未实现。"),
    ("PS04", "Android／Linux 端侧程序", "部分完成",
     "WSL2 Ubuntu x86_64 跑通引擎与回环 HTTP；Linux 64/64、对 Windows 13/13 一致；Android、ARM/NPU 与真机未做。"),
    ("PS05", "Python／C++ 数据中间件", "部分完成",
     "已实现 Python 数据访问与服务层；C++ 中间件未实现。"),
    ("PS06", "智能家居／安防集成", "部分完成",
     "真实识别经回环 HTTP 驱动虚拟门锁、灯和警报器；固定场景 8/8、随机试验 256/256 通过；未接真实平台／门锁／MQTT。"),
]


def build(src=SOURCE, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 12
    assert len(ROWS) == 16

    # 02 now has real content: update its chapter divider and overview card.
    s7 = prs.slides[6]
    set_single_run(s7.shapes, "自定义章节", "软件与算法")

    s2 = prs.slides[1]
    set_single_run(s2.shapes, "自定义章节", "软件与算法", first_only=True)
    set_single_run(s2.shapes, "预留章节 · 可按需自定义主题", "检测嵌入 · 鲁棒性 · 原型库 · 效率", first_only=True)

    # Re-use the empty 02 content template as the extra one-page catalog.
    s = prs.slides[7]
    assert len(s.shapes) == 1 and s.shapes[0].shape_type == 13
    for shp in list(s.shapes):
        shp._element.getparent().remove(shp._element)

    B.content_header(s, tag="PART 02", title="软件与算法｜工作成果目录", page_no=8)
    B.takeaway(
        s, 1.975, "软件层总览",
        "软件与算法层 16 项均有交付或证据：已完成 10 项、部分完成 6 项、未完成 0 项。",
        h=0.45, label_w=1.15, text_x_delta=1.48, text_size=12.2,
    )

    nrows = len(ROWS) + 1
    tbl_shape = s.shapes.add_table(nrows, 4, Inches(B.M), Inches(2.515),
                                   Inches(B.CONTENT_W), Inches(4.24))
    tbl_shape.name = "软件与算法层工作成果目录表"
    table = tbl_shape.table
    table.first_row = False
    table.horz_banding = False

    widths = [0.60, 2.03, 8.57, 0.833]
    assert abs(sum(widths) - B.CONTENT_W) < 1e-6
    for col, width in zip(table.columns, widths):
        col.width = Inches(width)
    table.rows[0].height = Inches(0.32)
    for r in list(table.rows)[1:]:
        r.height = Inches(0.245)

    headers = ["编号", "工作项", "一句话结果", "状态"]
    aligns = [PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER]
    for j, (h, al) in enumerate(zip(headers, aligns)):
        tf = style_cell(table.cell(0, j), B.INK, align=al)
        B.set_run(tf.paragraphs[0].add_run(), h, size=9.3, bold=True, color=B.WHITE)

    for i, (code, name, status, sentence) in enumerate(ROWS, start=1):
        bg = B.WHITE if i % 2 else ROW_ALT
        tf = style_cell(table.cell(i, 0), B.PEACH_FILL, align=PP_ALIGN.CENTER)
        B.set_run(tf.paragraphs[0].add_run(), code, size=8.1, bold=True, color=B.ORANGE_DARK)

        tf = style_cell(table.cell(i, 1), bg)
        B.set_run(tf.paragraphs[0].add_run(), name, size=8.5, bold=True, color=B.INK)

        tf = style_cell(table.cell(i, 2), bg)
        add_rich(tf, sentence, size=8.75)

        done = status == "已完成"
        tf = style_cell(table.cell(i, 3), TEAL_FILL if done else AMBER_FILL, align=PP_ALIGN.CENTER)
        B.set_run(tf.paragraphs[0].add_run(), status, size=8.6, bold=True,
                  color=TEAL_TEXT if done else B.ORANGE_DARK)

    B.add_text(
        s, B.M, 6.78, B.CONTENT_W, 0.12,
        "口径：本页只列软件与算法层 16 项；部分完成＝只实现局部／替代能力或已有条件证据，不等于全部验收。依据：工作目录/completed_work_catalog_20261219.md（2026-12-19）。",
        size=7.6, color=B.MUTED,
    )
    s.notes_slide.notes_text_frame.text = (
        "本页为 02 软件与算法部分的工作成果目录（软件层16项），取自工作目录/completed_work_catalog_20261219.md（2026-12-19）。"
        "口径：严格已完成10项、部分完成6项、未完成0项；部分完成不等于全部验收。"
        "为便于单行上屏，表中一句话在保留关键事实、数字和边界的前提下作了压缩；完整原句、依据链接与状态解释见工作目录原文件。"
    )
    prs.save(out)
    print("WROTE", out, out.stat().st_size)
    return out


if __name__ == "__main__":
    build()
