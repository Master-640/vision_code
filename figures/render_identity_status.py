"""Render a status view of the original task tree (default: the software-only snapshot)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SPEC = FIG / "specs" / "identity_decision_tree_status_20261219.json"
NAME = sys.argv[1] if len(sys.argv) > 1 else "identity_decision_tree_status_20261219"
if len(sys.argv) > 1:
    SPEC = FIG / "specs" / f"{NAME}.json"
SKILL_SCRIPTS = Path.home() / ".dsh" / "skills" / "figure-spec" / "scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from figure_renderer import render_svg  # noqa: E402


def main():
    svg = render_svg(json.loads(SPEC.read_text(encoding="utf-8")))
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
