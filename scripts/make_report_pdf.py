#!/usr/bin/env python
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the Markdown final report into a simple PDF.")
    parser.add_argument("--input", default="reports/final_report.md")
    parser.add_argument("--output", default="reports/final_report.pdf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = Path(args.input).read_text(encoding="utf-8")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(output), pagesize=letter)
    width, height = letter
    margin = 54
    y = height - margin

    def new_page() -> None:
        nonlocal y
        c.showPage()
        y = height - margin

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            y -= 9
            if y < margin:
                new_page()
            continue

        font = "Times-Roman"
        size = 10
        leading = 13
        prefix = ""
        if line.startswith("# "):
            font, size, leading = "Times-Bold", 16, 20
            line = line[2:]
        elif line.startswith("## "):
            font, size, leading = "Times-Bold", 13, 17
            line = line[3:]
        elif line.startswith("### "):
            font, size, leading = "Times-Bold", 11, 15
            line = line[4:]
        elif line.startswith("- "):
            prefix = "- "
            line = line[2:]
        elif line.startswith("|"):
            font, size, leading = "Courier", 8, 10

        wrapped = textwrap.wrap(line, width=94 if font != "Courier" else 105) or [""]
        for idx, part in enumerate(wrapped):
            if y < margin:
                new_page()
            c.setFont(font, size)
            c.drawString(margin, y, (prefix if idx == 0 else "  ") + part)
            y -= leading

    c.save()
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
