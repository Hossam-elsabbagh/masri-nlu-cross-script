from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle


NAVY = colors.HexColor("#122c45")
BLUE = colors.HexColor("#205789")
GRAY = colors.HexColor("#536578")
PORCELAIN = colors.HexColor("#edf3f8")
BODY = ParagraphStyle(
    "Body", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=8
)
TITLE = ParagraphStyle(
    "Title",
    parent=BODY,
    fontName="Helvetica-Bold",
    fontSize=32,
    leading=37,
    textColor=NAVY,
    spaceAfter=14,
)
SUBTITLE = ParagraphStyle(
    "Subtitle",
    parent=BODY,
    fontName="Helvetica-Bold",
    fontSize=17,
    leading=22,
    textColor=BLUE,
    spaceAfter=14,
)
HEADING = ParagraphStyle(
    "Heading",
    parent=BODY,
    fontName="Helvetica-Bold",
    fontSize=13,
    leading=17,
    textColor=NAVY,
    spaceBefore=9,
    spaceAfter=5,
    keepWithNext=True,
)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8, leading=10, alignment=TA_LEFT)
HEADER_CELL = ParagraphStyle(
    "HeaderCell", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white
)


def decorate(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(PORCELAIN)
    canvas.line(44, 45, width - 44, 45)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(44, 32, "MASRINLU   /   DSAI 353")
    canvas.drawRightString(width - 44, 32, str(doc.page))
    canvas.restoreState()


def markup(text):
    return escape(text.replace("`", "").replace("–", "-").replace("—", " - "))


def flowables(lines):
    items = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            continue
        if line.startswith("| "):
            rows = []
            while line.startswith("| "):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if not all(set(cell) <= {"-"} for cell in cells):
                    style = HEADER_CELL if not rows else CELL
                    rows.append([Paragraph(markup(cell), style) for cell in cells])
                if index == len(lines) or not lines[index].startswith("| "):
                    break
                line = lines[index]
                index += 1
            width = A4[0] - 100
            weights = (
                [71, 104, 61, 38, 63, 51, 51, 63]
                if len(rows[0]) == 8
                else [78, 78, 50, 55, 170]
            )
            widths = (
                [width * weight / sum(weights) for weight in weights]
                if weights
                else None
            )
            items.append(
                Table(
                    rows,
                    colWidths=widths,
                    hAlign="LEFT",
                    repeatRows=1,
                    spaceAfter=12,
                    style=TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                            (
                                "ROWBACKGROUNDS",
                                (0, 1),
                                (-1, -1),
                                [PORCELAIN, colors.white],
                            ),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    ),
                )
            )
        elif line.startswith("#"):
            mark, text = line.split(" ", 1)
            items.append(
                Paragraph(
                    markup(text), {"#": TITLE, "##": SUBTITLE, "###": HEADING}[mark]
                )
            )
        else:
            items.append(Paragraph(markup(line.removeprefix("- ")), BODY))
    return items


def main():
    markdown = Path("docs/academic_report.md")
    output = Path("outputs/pdf/MasriNLU-report.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=44,
        rightMargin=44,
        topMargin=48,
        bottomMargin=60,
        title="MasriNLU Academic Report",
        author="Hossam Elsabbagh and Mohamed Ahmed",
    )
    doc.build(
        flowables(markdown.read_text(encoding="utf-8").splitlines()),
        onFirstPage=decorate,
        onLaterPages=decorate,
    )
    print(output)


if __name__ == "__main__":
    main()
