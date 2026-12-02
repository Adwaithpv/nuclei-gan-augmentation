"""Typeset the Kromp manuscript from its checked-in Markdown and figures.

Usage: python research/build_kromp_pdf.py [--source path] [--out path]
Optional dependencies: reportlab and Pillow.
"""

import argparse
from pathlib import Path
import re
from xml.sax.saxutils import escape, quoteattr

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)


TEAL = colors.HexColor("#186867")
INK = colors.HexColor("#17292c")
MUTED = colors.HexColor("#4d6367")
RULE = colors.HexColor("#cad8d6")


def inline(value):
    # Built-in PDF fonts can switch U+2212 to a Symbol glyph that disappears in some viewers.
    value = escape(value.replace("\N{MINUS SIGN}", "-"))
    value = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                   lambda m: f'<link color="#126b70" href={quoteattr(m[2])}>{m[1]}</link>', value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", value)
    value = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', value)
    return value


def build(source, out, title="Matching fluorescence contrast at touching nuclei",
          footer="BBBC039 training  /  Kromp fluorescence microscopy"):
    styles = {
        "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=25, leading=27,
                                textColor=INK, spaceAfter=9),
        "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=14.5, leading=17,
                               textColor=TEAL, spaceBefore=7, spaceAfter=5, keepWithNext=True),
        "sub": ParagraphStyle("sub", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                              textColor=INK, spaceBefore=5, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=11, leading=14,
                               textColor=INK, spaceAfter=6),
        "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.2, leading=10,
                                textColor=MUTED, spaceAfter=5),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=10.8,
                               textColor=INK),
    }
    page_w, page_h = A4
    left = 20 * mm
    width = page_w - 2 * left
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(out), pagesize=A4, title=title,
                          author=" ", leftMargin=left, rightMargin=left)

    def frame_page(canvas, document):
        canvas.setStrokeColor(RULE)
        canvas.line(left, page_h - 15 * mm, page_w - left, page_h - 15 * mm)
        canvas.line(left, 15 * mm, page_w - left, 15 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(left, page_h - 12 * mm, "IMAGE ANALYSIS  /  EXTERNAL VALIDATION")
        canvas.drawString(left, 10 * mm, footer)
        canvas.drawRightString(page_w - left, 10 * mm, f"{document.page}")

    doc.addPageTemplates(PageTemplate(id="article", onPage=frame_page,
        frames=[Frame(left, 19 * mm, width, page_h - 39 * mm,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)]))
    manuscript = source.read_text(encoding="utf-8")
    if re.search(r"\{\{[A-Z_]+\}\}", manuscript):
        raise ValueError("Complete the manuscript results before creating the PDF")
    lines = manuscript.splitlines()
    flow = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line == "<!-- page -->":
            flow.append(PageBreak())
        elif line.startswith("#"):
            mark, title = line.split(" ", 1)
            flow.append(Paragraph(inline(title), styles[{"#": "title", "##": "head", "###": "sub"}[mark]]))
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            image_path = source.parent / match[2]
            with PILImage.open(image_path) as img:
                w, h = img.size
            height_limit = 119 if image_path.name == "group_effects.png" else 93
            scale = min(width / w, (height_limit * mm) / h)
            pic = Image(str(image_path), width=w * scale, height=h * scale)
            pic.hAlign = "CENTER"
            flow.append(KeepTogether([pic, Spacer(1, 4), Paragraph(inline(match[1]), styles["small"])]))
        elif line.startswith("|"):
            rows = [line]
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cells = [[s.strip() for s in row.strip("|").split("|")] for row in rows]
            cells = [r for r in cells if not all(set(s) <= set("-: ") for s in r)]
            n = len(cells[0])
            fractions = {2: [.25, .75], 3: [.31,.345,.345], 4: [.28,.24,.24,.24],
                         5: [.23,.19,.22,.18,.18], 6: [.21,.15,.16,.16,.16,.16]}.get(n, [1/n]*n)
            contents = [[Paragraph(("<b>" if r == 0 else "") + inline(s) +
                                   ("</b>" if r == 0 else ""), styles["cell"]) for s in row]
                        for r, row in enumerate(cells)]
            table = Table(contents, colWidths=[width*f for f in fractions], repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9f1f0")),
                ("LINEBELOW",(0,0),(-1,-1),0.35,RULE), ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
            flow.extend([table, Spacer(1, 6)])
        else:
            para = [line]
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![", "<!--")):
                para.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(para)), styles["body"]))
    doc.build(flow)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("research/kromp_manuscript.md"))
    parser.add_argument("--out", type=Path, default=Path("research/kromp_manuscript.pdf"))
    parser.add_argument("--title", default="Matching fluorescence contrast at touching nuclei")
    parser.add_argument("--footer", default="BBBC039 training  /  Kromp fluorescence microscopy")
    args = parser.parse_args()
    build(args.source, args.out, args.title, args.footer)
