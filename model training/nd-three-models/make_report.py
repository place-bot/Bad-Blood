"""Render the one-page December evaluation from its aggregate random-window CSV."""

import argparse
import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "results" / "random-window-80-20.csv"
DEFAULT_PDF = HERE / "results" / "ND_Three_Model_Evaluation_20261210.pdf"
METRICS = ("sbp_mae", "dbp_mae", "sbp_rmse", "dbp_rmse")
NAMES = ("ND-1 batch model", "ND-1+2 batch model", "ND-1+2+specific person model")
NAVY, TEAL, MUTED, LINE, PALE = map(
    colors.HexColor, ("#173742", "#0C665D", "#496068", "#B8CBCB", "#EDF5F2")
)


def render(source, dest):
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if tuple(row["model"] for row in rows) != NAMES:
        raise ValueError("Expected the three December models in deployment order")
    dest.parent.mkdir(parents=True, exist_ok=True)
    page = landscape(letter)
    c = Canvas(str(dest), pagesize=page, invariant=1)
    c.setTitle("Random 80/20 window test | Bad Blood")
    c.setAuthor("Bad Blood project team")
    height = page[1]
    left, right = 48, page[0] - 48

    def text(x, y, value, font="Helvetica", size=11, color=NAVY, align_right=False):
        c.setFillColor(color)
        c.setFont(font, size)
        draw = c.drawRightString if align_right else c.drawString
        draw(x, height-y, value)

    def line(y, color=LINE, width=.7):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.line(left, height-y, right, height-y)

    def paragraph(y, value, size=12, leading=17, color=NAVY):
        style = ParagraphStyle("body", fontName="Helvetica", fontSize=size,
                               leading=leading, textColor=color)
        p = Paragraph(value, style)
        _, used = p.wrap(right-left, height)
        p.drawOn(c, left, height-y-used)
        return y + used

    text(left, 36, "BAD BLOOD  /  EMBEDDED MACHINE LEARNING", "Helvetica-Bold", 9, TEAL)
    text(right, 36, "December 10, 2026", size=10, color=MUTED, align_right=True)
    line(49, TEAL, 1)
    text(left, 91, "Random 80/20 window test", "Times-Bold", 34)
    paragraph(108, "Three models estimate systolic (SBP) and diastolic (DBP) blood pressure from a ten-second ECG and PPG recording sampled at 125 Hz.")
    paragraph(153, "The participant-stratified split reserved <b>70 windows for testing</b> and 277 for fitting across 20 study codes. Stage 2 used the 207 second-batch training windows. Each stage-3 model started from the same split-trained stage-2 weights and used only its participant's fitting windows.", size=11.5, leading=16)

    columns = (445, 537, 640, right-8)
    header_y, header_height, row_height = 219, 29, 36
    c.setFillColor(TEAL)
    c.rect(left, height-header_y-header_height, right-left, header_height, stroke=0, fill=1)
    text(left+10, header_y+19, "Model", "Helvetica-Bold", 11, colors.white)
    for x, label in zip(columns, ("SBP MAE", "DBP MAE", "SBP RMSE", "DBP RMSE")):
        text(x, header_y+19, label, "Helvetica-Bold", 11, colors.white, True)
    minima = {key: min(float(r[key]) for r in rows) for key in METRICS}
    y = header_y + header_height
    for row in rows:
        if all(float(row[key]) == minima[key] for key in METRICS):
            c.setFillColor(PALE)
            c.rect(left, height-y-row_height, right-left, row_height, stroke=0, fill=1)
        text(left+10, y+23, row["model"], "Helvetica", 12)
        for x, key in zip(columns, METRICS):
            value = float(row[key])
            font = "Helvetica-Bold" if value == minima[key] else "Helvetica"
            text(x, y+23, f"{value:.2f}", font, 15, TEAL if font.endswith("Bold") else NAVY, True)
        y += row_height
        line(y)

    y = paragraph(y+12, "Errors are in mmHg. MAE is mean absolute error. RMSE is root mean squared error. Each metric was computed within each person and then averaged with equal weight across people.", 10, 14, MUTED)
    y = paragraph(y+6, "Each test window shares a cuff reading with a fitting window. The original ND-1 fit also included the 18 first-batch windows in this test.", 10, 14, MUTED)
    text(left, y+36, "Final weights for the Raspberry Pi", "Times-Bold", 20)
    entries = (
        ("ND-1", "Original general model, calibrated on 102 first-batch windows from 17 cuff readings."),
        ("ND-1+2", "Starting from ND-1, the output layer was refit on all 259 retained second-batch windows."),
        ("Personalized", "Starting from the full ND-1+2 fit, the demo copy used all 17 retained S001 windows."),
    )
    y += 60
    for label, description in entries:
        text(left, y, label, "Helvetica-Bold", 11, TEAL)
        text(left+94, y, description, size=11)
        y += 21
    if y >= height-25:
        raise ValueError("Evaluation page overflow")
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args()
    render(args.input, args.output)
