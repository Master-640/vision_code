"""Render the extended task tree to SVG, PDF and a 2x PNG.

Run with a Python that has PyMuPDF, e.g. the system Python on this machine:
    python -X utf8 figures/render_identity_decision_extension.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SPEC = FIG / "specs" / "identity_decision_tree_extension_20261218.json"
NAME = "identity_decision_tree_extension_20261218"
SKILL_SCRIPTS = Path.home() / ".dsh" / "skills" / "figure-spec" / "scripts"

sys.path.insert(0, str(SKILL_SCRIPTS))
from figure_renderer import render_svg  # noqa: E402


def main():
    svg = render_svg(json.loads(SPEC.read_text(encoding="utf-8")))
    # FigureSpec has solid node borders; mark the three added cards as planned.
    for stroke in ("#2563EB", "#7C3AED", "#EA580C"):
        needle = f'stroke="{stroke}" stroke-width="2" rx="8"'
        assert svg.count(needle) == 1, (stroke, svg.count(needle))
        svg = svg.replace(
            needle,
            f'stroke="{stroke}" stroke-width="2" stroke-dasharray="10,5" rx="8"',
        )
    # Make the dotted ownership edges visible at page-preview scale.
    edge = ('stroke="#0F766E" stroke-width="2.2" fill="none" '
            'marker-end="url(#arrow-c2)" stroke-dasharray="8,4"')
    assert svg.count(edge) == 3, svg.count(edge)
    svg = svg.replace(edge, edge.replace("8,4", "12,7"))
    # FigureSpec draws straight edges only. Route the parent-to-extension
    # connector around the right margin so it cannot cross other original
    # branches. The arrow enters the new teal sub-branch at its right edge.
    connector = (
        '<path id="plan-parent-connector" d="M 1090,136 L 1090,130 '
        'Q 1090,122 1098,122 L 1642,122 Q 1650,122 1650,130 '
        'L 1650,1577 Q 1650,1585 1642,1585 L 1223,1585" '
        'fill="none" stroke="#0F766E" stroke-width="2.4" '
        'stroke-linejoin="round" stroke-dasharray="12,7" '
        'marker-end="url(#arrow-c2)"/>'
    )
    assert svg.count("</svg>") == 1
    svg = svg.replace("</svg>", connector + "\n</svg>")
    svg_path = FIG / f"{NAME}.svg"
    svg_path.write_text(svg, encoding="utf-8")

    import pymupdf

    source = pymupdf.open(str(svg_path))
    pdf = pymupdf.open("pdf", source.convert_to_pdf())
    pdf.save(str(FIG / f"{NAME}.pdf"), garbage=4, deflate=True)
    pix = pdf[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    pix.save(str(FIG / f"{NAME}.png"))
    print("page", pdf[0].rect, "png", pix.width, pix.height)


if __name__ == "__main__":
    main()
