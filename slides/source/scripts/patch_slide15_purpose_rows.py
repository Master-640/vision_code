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

SRC = WORK / "before_slide15_purpose_rows_20261219.pptx"
OUT = WORK / "draft_slide15_purpose_rows.pptx"

M, CW = B.M, B.CONTENT_W
INK, WHITE = B.INK, B.WHITE
ORANGE, ORANGE_DARK = B.ORANGE, B.ORANGE_DARK
TEAL = RGBColor(0x0B, 0x76, 0x6F)
TEAL_DARK = RGBColor(0x08, 0x68, 0x5C)
TEAL_FILL = RGBColor(0xEB, 0xF5, 0xF1)
TEAL_BORDER = RGBColor(0xB5, 0xD6, 0xCD)
INDIGO_DARK = RGBColor(0x2B, 0x3D, 0x6D)
INDIGO_FILL = RGBColor(0xF1, 0xF3, 0xFA)
INDIGO_BORDER = RGBColor(0xC9, 0xD2, 0xE8)


def rect(s, x, y, w, h, fill, line=None, *, rounded=False, radius=0.10, lw=0.8):
    return B.add_rect(s, x, y, w, h, fill, line=line, line_width=lw,
                      rounded=rounded, radius=radius)


def txt(s, x, y, w, h, text, *, size=11.0, color=INK, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    return B.add_text(s, x, y, w, h, text, font=B.BODY_FONT, size=size,
                      bold=bold, color=color, align=align, anchor=anchor)


def multirun(s, x, y, w, h, runs, *, size=21.5, spacing=1.08):
    box = B.new_textbox(s, x, y, w, h, anchor=MSO_ANCHOR.MIDDLE)
    p = B.paragraph(box.text_frame, first=True, align=PP_ALIGN.LEFT,
                    line_spacing=spacing)
    for text, color, bold in runs:
        B.set_run(p.add_run(), text, size=size, bold=bold, color=color)
    return box


def badge(s, x, y, w, h, text, line, color):
    rect(s, x, y, w, h, WHITE, line, rounded=True, radius=0.48, lw=0.85)
    txt(s, x, y + 0.005, w, h - 0.01, text, size=8.8, color=color, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# The three purpose sentences are kept verbatim; only explicit line breaks
# and accent colours are added for clear, scan-friendly reading.
PURPOSES = [
    [
        ("验证固定模型和查询不变时，\n只调曝光与增益", INK, True),
        ("能挽回多少难例识别，\n并量清", INK, True),
        ("拖影和误接受", ORANGE_DARK, True),
        ("要付出的代价。", INK, True),
    ],
    [
        ("算清 BLE 事务的", INK, True),
        ("射频忙时能耗", TEAL_DARK, True),
        ("，\n以及 CR2032 在连续和按需负载下的", INK, True),
        ("电压与续航边界", TEAL_DARK, True),
        ("，\n为低功耗设计定预算。", INK, True),
    ],
    [
        ("验证同一份识别代码和权重不改动，\n能否在 ", INK, True),
        ("ARM64 虚拟目标", INDIGO_DARK, True),
        ("上跑通并得到", INK, True),
        ("一致判定", INDIGO_DARK, True),
        ("，\n为后续真机接入探路。", INK, True),
    ],
]


def patch(src=SRC, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 23
    s = prs.slides[14]
    for sh in list(s.shapes)[9:]:
        sh._element.getparent().remove(sh._element)
    assert len(s.shapes) == 9

    title = s.shapes[7]
    assert title.text == "硬件与仿真：三个亮点"
    title.text_frame.paragraphs[0].runs[0].text = "硬件与仿真：三个实验的目的"
    tag = s.shapes[6]
    assert tag.text.replace(" ", "") == "PART03·亮点"
    tag.text_frame.paragraphs[0].runs[0].text = "PART 03 · 目的"

    top, row_h, gap = 2.00, 1.46, 0.10
    rows = [
        ("01", "成像闭环", "条件仿真", B.PEACH_FILL, B.PEACH_BORDER, ORANGE, ORANGE_DARK),
        ("02", "通信—供电", "条件模型", TEAL_FILL, TEAL_BORDER, TEAL, TEAL_DARK),
        ("03", "接入层 × ARM64", "虚拟目标", INDIGO_FILL, INDIGO_BORDER,
         INDIGO_DARK, INDIGO_DARK),
    ]
    for i, (no, label, boundary, fill, edge, strong, dark) in enumerate(rows):
        y = top + i * (row_h + gap)
        rect(s, M, y, CW, row_h, fill, edge, rounded=True, radius=0.10, lw=1.0)

        circ = 0.72
        cy = y + (row_h - circ) / 2
        circle = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(M + 0.27), Inches(cy),
                                    Inches(circ), Inches(circ))
        circle.fill.solid()
        circle.fill.fore_color.rgb = strong
        circle.line.fill.background()
        circle.shadow.inherit = False
        style = circle._element.find(qn("p:style"))
        if style is not None:
            circle._element.remove(style)
        txt(s, M + 0.27, cy + 0.005, circ, circ - 0.01, no, size=21.0, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

        txt(s, M + 1.08, y + 0.355, 2.64, 0.44, label, size=22.0, color=INK,
            bold=True, anchor=MSO_ANCHOR.MIDDLE)
        badge(s, M + 1.085, y + 0.815, 1.06, 0.29, boundary, edge, dark)

        # A slim divider separates the label from the one-sentence purpose.
        rect(s, M + 3.80, y + 0.245, 0.014, row_h - 0.49, edge, lw=0.2)
        multirun(s, M + 3.995, y + 0.035, 7.823, row_h - 0.07, PURPOSES[i])

    txt(s, M, 6.63, CW, 0.22,
        "注：BLE＝低功耗蓝牙（Bluetooth Low Energy）；CR2032＝直径 20 mm、厚 3.2 mm 的 3 V 锂锰纽扣电池。"
        "二者是条件模型中的通信／供电对象，不是雷鸟 X 的配置或实测。",
        size=9.0, color=B.MUTED, anchor=MSO_ANCHOR.MIDDLE)

    s.notes_slide.notes_text_frame.text = (
        "03 硬件与仿真｜三个实验的目的。"
        "01 成像闭环：固定模型与查询不变，只调曝光与增益，看能挽回多少难例识别，并量清拖影和误接受要付出的代价；"
        "这是数字条件仿真，不是 AE 固件或实物实测，数字结果与边界见第17页。"
        "02 通信—供电：算清 BLE（低功耗蓝牙）事务的射频忙时能耗，以及 CR2032（3 V 锂锰纽扣电池）在连续和按需负载下的电压与续航边界，为低功耗设计定预算；"
        "属于公开规范/手册曲线与显式假设的条件模型，不是手机、电芯或整机实测，结果见第18页。"
        "03 接入层×ARM64：验证同一份识别代码和权重不改动，能否在 ARM64 用户态 QEMU 虚拟目标上跑通并得到一致判定，为后续真机接入探路；"
        "不是 Android、AR1 或真实 ARM 开发板，也不作性能结论，结果见第19页。"
        "三项目标均为条件仿真或虚拟目标中的验证，不代表实物验收；配置、目录和边界见第16–21页。"
    )
    prs.save(out)
    return out


if __name__ == "__main__":
    print(patch())
