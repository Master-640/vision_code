"""Render the completed/negative-result identity-decision work tree."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SPEC = FIG / "specs" / "identity_decision_tree_executed_20261218.json"
NAME = "identity_decision_tree_executed_20261218"
SKILL_SCRIPTS = Path.home() / ".dsh" / "skills" / "figure-spec" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from figure_renderer import render_svg  # noqa: E402


def main():
    svg = render_svg(json.loads(SPEC.read_text(encoding="utf-8")))
    # Route the original-parent -> new-work ownership link through the right margin.
    connector = (
        '<path id="work-parent-connector" d="M 1090,136 L 1090,130 '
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
