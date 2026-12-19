"""Render the current task tree including the new M1 multimodal exploration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SPEC = FIG / "specs" / "identity_decision_tree_current_20261218.json"
NAME = "identity_decision_tree_current_20261218"
SKILL_SCRIPTS = Path.home() / ".dsh" / "skills" / "figure-spec" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from figure_renderer import render_svg  # noqa: E402


def main():
    svg = render_svg(json.loads(SPEC.read_text(encoding="utf-8")))
    old_connector = (
        '<path id="work-parent-connector" d="M 1090,136 L 1090,130 '
        'Q 1090,122 1098,122 L 1642,122 Q 1650,122 1650,130 '
        'L 1650,1577 Q 1650,1585 1642,1585 L 1223,1585" '
        'fill="none" stroke="#0F766E" stroke-width="2.4" '
        'stroke-linejoin="round" stroke-dasharray="12,7" '
        'marker-end="url(#arrow-c2)"/>'
    )
    new_connector = (
        '<path id="m1-parent-connector" d="M 1220,1585 L 1648,1585 '
        'Q 1656,1585 1656,1593 L 1656,2592 Q 1656,2600 1648,2600 '
        'L 1223,2600" '
        'fill="none" stroke="#0F766E" stroke-width="2.4" '
        'stroke-linejoin="round" stroke-dasharray="12,7" '
        'marker-end="url(#arrow-c2)"/>'
    )
    assert svg.count("</svg>") == 1
    svg = svg.replace("</svg>", old_connector + "\n" + new_connector + "\n</svg>")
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
