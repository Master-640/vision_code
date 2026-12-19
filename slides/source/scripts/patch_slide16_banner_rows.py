from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import build_sustech_template as B  # noqa: E402

# Use the user's current, hand-edited deck as the only source of truth.
SRC = WORK / "before_slide16_banners_20261219.pptx"
OUT = WORK / "draft_slide16_banners.pptx"

M, CW = B.M, B.CONTENT_W
INK = B.INK
ORANGE_DARK = B.ORANGE_DARK
TEAL_DARK = RGBColor(0x08, 0x68, 0x5C)
TEAL_FILL = RGBColor(0xEB, 0xF5, 0xF1)
TEAL_BORDER = RGBColor(0xB5, 0xD6, 0xCD)
INDIGO_DARK = RGBColor(0x2B, 0x3D, 0x6D)
INDIGO_FILL = RGBColor(0xF1, 0xF3, 0xFA)
INDIGO_BORDER = RGBColor(0xC9, 0xD2, 0xE8)
BLUE_DARK = RGBColor(0x2F, 0x5B, 0x82)
BLUE_FILL = RGBColor(0xEE, 0xF4, 0xF8)
BLUE_BORDER = RGBColor(0xC1, 0xD6, 0xE3)

# One inline label + one verbatim sentence per band. All numbers are retained
# from the frozen reports already cited in the original table and notes.
BANDS = [
    (
        "成像退化 P1",
        "39 个条件 × 610 张＝23,790 张，走真实识别链，独立审计 48,834 项 0 问题。",
        B.PEACH_FILL, B.PEACH_BORDER, ORANGE_DARK,
    ),
    (
        "曝光策略 P1-C2",
        "32 条件 × 610 张＝19,520 张，扫曝光、增益、拖影上限；审计 40,960 项 0 问题。",
        B.PEACH_FILL, B.PEACH_BORDER, ORANGE_DARK,
    ),
    (
        "BLE A2-1",
        "204 场景、36,924 轨迹，代表档墙钟 3.0805 s、忙时 1.7266 s、能耗 34.53 mJ。",
        TEAL_FILL, TEAL_BORDER, TEAL_DARK,
    ),
    (
        "CR2032",
        "206 点手册曲线：182 mW 连续 175.2 s 触 2.0 V；按需+初满理想缓冲 48/48 走满 600 s。",
        TEAL_FILL, TEAL_BORDER, TEAL_DARK,
    ),
    (
        "SIL PS06 软件",
        "虚拟设备上固定 8/8、随机 256/256（6,144 事件）均通过，6 类不变量 0 违反。",
        INDIGO_FILL, INDIGO_BORDER, INDIGO_DARK,
    ),
    (
        "接入层 ARM64",
        "同代码、同权重、同输入，x86 与 ARM64 虚拟目标 3 帧一致，Δsim 3.09e-5。",
        BLUE_FILL, BLUE_BORDER, BLUE_DARK,
    ),
]


def patch(src=SRC, out=OUT):
    prs = Presentation(src)
    assert len(prs.slides) == 23
    s = prs.slides[15]
    assert len(s.shapes) == 15
    # Preserve the slide header/footer and remove only the old dense banner,
    # table, and footnote.
    for sh in list(s.shapes)[9:]:
        sh._element.getparent().remove(sh._element)
    assert len(s.shapes) == 9

    top, row_h, gap = 1.99, 0.74, 0.08
    for i, (label, sentence, fill, edge, accent) in enumerate(BANDS):
        y = top + i * (row_h + gap)
        B.add_rect(s, M, y, CW, row_h, fill, line=edge, line_width=1.0,
                   rounded=True, radius=0.10)
        box = B.new_textbox(s, M + 0.24, y + 0.01, CW - 0.45, row_h - 0.02,
                            anchor=MSO_ANCHOR.MIDDLE)
        tf = box.text_frame
        tf.word_wrap = False
        p = B.paragraph(tf, first=True, align=PP_ALIGN.LEFT, line_spacing=1.0)
        B.set_run(p.add_run(), label + "｜", size=17.5, bold=True, color=accent)
        B.set_run(p.add_run(), sentence, size=17.5, bold=True, color=INK)
    prs.save(out)
    return out


if __name__ == "__main__":
    print(patch())
