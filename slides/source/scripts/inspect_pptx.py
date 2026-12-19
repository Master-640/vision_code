from pathlib import Path
import sys
from collections import Counter
from zipfile import ZipFile

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.dml.color import RGBColor


NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
}


def color_of(fmt):
    try:
        if fmt.type is None:
            return None
        if fmt.type == 1:
            return f"RGB#{fmt.rgb}"
        return f"type={fmt.type}"
    except Exception:
        return "theme/unknown"


def shape_line(shape, indent=""):
    x = shape.left / 914400
    y = shape.top / 914400
    w = shape.width / 914400
    h = shape.height / 914400
    line = f"{indent}- [{shape.shape_id}] {shape.name} | {shape.shape_type} | x={x:.2f} y={y:.2f} w={w:.2f} h={h:.2f}"
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        line += f" | image={shape.image.filename} {shape.image.size}"
    try:
        if shape.fill.type is not None:
            line += f" | fill={color_of(shape.fill.fore_color) if shape.fill.type == 1 else shape.fill.type}"
    except Exception:
        pass
    try:
        if shape.line.fill.type is not None:
            line += f" | line={shape.line.width.pt:.1f}pt {color_of(shape.line.color)}"
    except Exception:
        pass
    lines = [line]
    if getattr(shape, "has_text_frame", False) and shape.text.strip():
        lines.append(f"{indent}  TEXT: {shape.text!r}")
        for pi, para in enumerate(shape.text_frame.paragraphs):
            if not para.text:
                continue
            pf = para._p.pPr
            align = str(para.alignment)
            level = para.level
            lines.append(f"{indent}    P{pi} align={align} level={level}: {para.text!r}")
            for ri, run in enumerate(para.runs):
                f = run.font
                desc = []
                if f.name:
                    desc.append(f"font={f.name}")
                if f.size:
                    desc.append(f"{f.size.pt:.1f}pt")
                if f.bold is not None:
                    desc.append(f"b={f.bold}")
                if f.italic is not None:
                    desc.append(f"i={f.italic}")
                try:
                    desc.append(f"color={color_of(f.color)}")
                except Exception:
                    pass
                ea = run._r.find("a:rPr/a:ea", NS) if False else None
                rp = run._r.find("{http://schemas.openxmlformats.org/drawingml/2006/main}rPr")
                if rp is not None:
                    ea = rp.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
                    if ea is not None and ea.get("typeface"):
                        desc.append(f"ea={ea.get('typeface')}")
                lines.append(f"{indent}      R{ri}: {run.text!r} {' '.join(desc)}")
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            lines.extend(shape_line(child, indent + "  "))
    return lines


def dump(path, out):
    prs = Presentation(path)
    out.append(f"slide size: {prs.slide_width / 914400:.3f} x {prs.slide_height / 914400:.3f} in")
    out.append(f"slides: {len(prs.slides)} | masters: {len(prs.slide_masters)}")
    for mi, master in enumerate(prs.slide_masters):
        out.append(f"\nMASTER {mi}: {master.name}")
        for layout in master.slide_layouts:
            out.append(f"  LAYOUT {layout.name}: " + ", ".join(f"{s.placeholder_format.type}:{s.name}" for s in layout.shapes if s.is_placeholder))
    for i, slide in enumerate(prs.slides, 1):
        out.append(f"\n===== SLIDE {i} | layout={slide.slide_layout.name} shapes={len(slide.shapes)} =====")
        for shape in slide.shapes:
            out.extend(shape_line(shape))
    with ZipFile(path) as z:
        theme_names = [n for n in z.namelist() if n.startswith("ppt/theme/theme") and n.endswith(".xml")]
        for n in theme_names:
            root = etree.fromstring(z.read(n))
            out.append(f"\n{n} colors:")
            for el in root.xpath("//a:clrScheme/*", namespaces=NS):
                tag = etree.QName(el).localname
                val = next(iter(el), None)
                out.append(f"  {tag}: {etree.QName(val).localname if val is not None else '?'} {val.attrib if val is not None else ''}")
            out.append("  fonts:")
            for el in root.xpath("//a:fontScheme//a:latin | //a:fontScheme//a:ea", namespaces=NS):
                out.append(f"    {etree.QName(el).localname} {el.get('typeface')}")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    lines = []
    dump(src, lines)
    dst.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {dst} ({len(lines)} lines)")
