"""Build the two review DOCX files from their Markdown sources."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
INK = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0F, 0x5E, 0x5A)
MUTED = RGBColor(0x47, 0x55, 0x69)
ACCENT = "0F766E"
LIGHT = "EAF6F4"


def set_run_font(run, name="SimSun", size=None, bold=None, color=None, italic=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_field(paragraph, instr):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, it, fld_end])


MATH = {
    r"$s_1$": "s₁", r"$m=s_1-s_2$": "m = s₁ − s₂", r"$s_1,m$": "s₁、m",
    r"$m=s_1-s_2$": "m = s₁ − s₂", r"$x$": "x", r"$112\times112$": "112 × 112",
    r"$e_0\in\mathbb{R}^{512}$": "e₀ ∈ ℝ⁵¹²", r"$e=e_0/\lVert e_0\rVert_2$": "e = e₀ / ‖e₀‖₂",
    r"$e$": "e", r"$i$": "i", r"$p_i$": "pᵢ", r"$n_i$": "nᵢ", r"$n_i p_i+e$": "nᵢpᵢ + e",
    r"$n_i+1$": "nᵢ + 1", r"$e_1$": "e₁", r"$e_2$": "e₂", r"$\bar e$": "ē", r"$\bar s_i$": "s̄ᵢ",
    r"$p_i^{\mathsf T}e$": "pᵢᵀe", r"$s_1,s_2$": "s₁、s₂", r"$m$": "m", r"$s_1$": "s₁",
    r"$z_i=p_i^{\mathsf T}e$": "zᵢ = pᵢᵀe", r"$>0$": "> 0",
    r"$s_1\ge\tau\quad\text{且}\quad m\ge\gamma ,$": "s₁ ≥ τ 且 m ≥ γ",
    r"$\gamma$": "γ", r"$\tau$": "τ", r"$\alpha$": "α", r"$\alpha=0.05$": "α = 0.05",
    r"$\alpha=0.01$": "α = 0.01", r"$\tau_f$": "τ_f", r"$\gamma_f$": "γ_f",
    r"$\tau=0.275,\gamma=0.09$": "τ = 0.275，γ = 0.09",
    r"$\tau_f=0.05,\gamma_f=0.165$": "τ_f = 0.05，γ_f = 0.165",
    r"$s_1+m$": "s₁ + m", r"$<10^{-6}$": "<10⁻⁶", r"$112\times112$": "112 × 112",
    r"$s_1\ge\tau$": "s₁ ≥ τ", r"$m\ge\gamma$": "m ≥ γ",
    r"$\bar s_1\ge\tau_f$": "s̄₁ ≥ τ_f", r"$\bar s_1-\bar s_2\ge\gamma_f$": "s̄₁ − s̄₂ ≥ γ_f",
    r"$p_i^{\mathsf T}\bar e$": "pᵢᵀē",
    r"$p_i\leftarrow \operatorname{norm}\!\left(\frac{n_i p_i+e}{n_i+1}\right),\qquad n_i\leftarrow n_i+1 .$": "pᵢ ← norm((nᵢpᵢ + e) / (nᵢ + 1))， nᵢ ← nᵢ + 1",
    r"$\bar e=\operatorname{norm}\!\left(\frac{e_1+e_2}{2}\right),\qquad \bar s_i=p_i^{\mathsf T}\bar e .$": "ē = norm((e₁ + e₂) / 2)， s̄ᵢ = pᵢᵀē",
}


def plain_inline(s: str) -> str:
    for k in sorted(MATH, key=len, reverse=True):
        s = s.replace(k, MATH[k])
    for k, v in (("\\Delta", "Δ"), ("\\alpha", "α"), ("\\beta", "β"),
                 ("\\tau", "τ"), ("\\gamma", "γ"), ("\\times", "×")):
        s = s.replace(k, v)
    s = s.replace("$$", "")
    s = s.replace("`", "")
    s = re.sub(r"\$([^$]+)\$", lambda m: m.group(1).replace("_", ""), s)
    s = s.replace("\\", "")
    return s


def add_inline(paragraph, text, *, size=10.5, color=INK, italic=False):
    text = plain_inline(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    pos = 0
    for m in re.finditer(r"\*\*(.+?)\*\*", text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos:m.start()]); set_run_font(r, size=size, color=color, italic=italic)
        r = paragraph.add_run(m.group(1)); set_run_font(r, name="Microsoft YaHei", size=size, bold=True, color=color, italic=italic)
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:]); set_run_font(r, size=size, color=color, italic=italic)


def add_table(doc, lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    rows = [r for i, r in enumerate(rows) if i != 1]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(rows):
        trPr = table.rows[i]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(3)
            if i == 0:
                shade(cell, ACCENT)
                r = p.add_run(plain_inline(value.replace("**", "")))
                set_run_font(r, "Microsoft YaHei", 9, True, RGBColor(255, 255, 255))
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                if i % 2 == 0:
                    shade(cell, "F3F8F7")
                add_inline(p, value, size=9.2)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build(md_path: Path, out_path: Path, running_title: str):
    lines = md_path.read_text("utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.25)
    sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(1.8)
    sec.header_distance = Cm(0.8); sec.footer_distance = Cm(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "SimSun"; normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5); normal.font.color.rgb = INK
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(4)
    for name, size, color, before, after in (("Heading 1", 15, TEAL, 14, 7), ("Heading 2", 12.2, INK, 9, 5)):
        st = doc.styles[name]
        st.font.name = "Microsoft YaHei"; st._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        st.font.size = Pt(size); st.font.bold = True; st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before); st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
    hp = sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(running_title); set_run_font(r, "Microsoft YaHei", 8, color=RGBColor(0x94, 0xA3, 0xB8))
    pPr = hp._p.get_or_add_pPr(); pbdr = OxmlElement("w:pBdr"); bottom = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "4"), ("space", "4"), ("color", "D1D5DB")): bottom.set(qn("w:" + k), v)
    pbdr.append(bottom); pPr.append(pbdr)
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("第 "); set_run_font(r, "Microsoft YaHei", 8, color=MUTED); add_field(fp, "PAGE")
    r = fp.add_run(" 页 · 内部审阅稿，非正式提交件"); set_run_font(r, "Microsoft YaHei", 8, color=MUTED)

    i = 0
    pending_table = []
    first_heading = True
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|"):
            pending_table.append(line); i += 1; continue
        if pending_table:
            add_table(doc, pending_table); pending_table = []
        if not line.strip():
            i += 1; continue
        if line.startswith("# "):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)
            r = p.add_run(line[2:]); set_run_font(r, "Microsoft YaHei", 17.2, True, INK)
        elif line.startswith("## "):
            p = doc.add_paragraph(style="Heading 1"); p.add_run(line[3:])
        elif line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2"); p.add_run(line[4:])
        elif line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                cap, rel = m.groups()
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6)
                p.add_run().add_picture(str((ROOT / rel).resolve()), width=Inches(6.45))
                c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                c.paragraph_format.space_after = Pt(8)
                add_inline(c, cap, size=8.8, color=MUTED)
        elif line.startswith("$$") and line.endswith("$$"):
            key = "$" + line[2:-2].strip() + "$"
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(5)
            r = p.add_run(MATH.get(key, plain_inline(key))); set_run_font(r, "Cambria Math", 11.2, color=TEAL)
        elif line.startswith("**关键词：**"):
            p = doc.add_paragraph(); add_inline(p, line, size=10.1, color=MUTED)
        elif line.startswith("**") and line.endswith("**") and i < 10:
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, line, size=11, color=MUTED, italic=True)
        elif line.startswith("刘睿涵") or line.startswith("项目："):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, line, size=10.2, color=MUTED)
        elif re.match(r"^\[\d+\]", line):
            p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.first_line_indent = Cm(-0.35); p.paragraph_format.space_after = Pt(3)
            add_inline(p, line, size=9.1)
        else:
            p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Cm(0.74)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if re.match(r"^(?:\d+\.|-) ", plain_inline(line)):
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.left_indent = Cm(0.5)
                p.paragraph_format.first_line_indent = Cm(-0.42)
            add_inline(p, line)
        i += 1
    if pending_table:
        add_table(doc, pending_table)
    doc.save(out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    build(ROOT / "docs" / "paper_GlassID.md", ROOT / "docs" / "GlassID_小论文_审阅稿.docx",
          "GlassID · 小论文式研究报告 · 2026-12-17 审阅稿")
