"""Generate a clean, simple A4 PDF report (<= 15 pages): structure, source code, and output."""

import textwrap
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class FooterCanvas(canvas.Canvas):
    """Adds simple header and 'Page X of Y' footer on every A4 page."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pages = []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            w, h = A4
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#475569"))
            self.drawString(15 * mm, h - 11 * mm, "Student Performance Prediction — Simple ML Project")
            self.drawRightString(w - 15 * mm, h - 11 * mm, "A4 Report")
            self.drawRightString(w - 15 * mm, 9 * mm, f"Page {self._pageNumber} of {total}")
            super().showPage()
        super().save()


def add_line_numbers(code: str, width: int = 102) -> str:
    lines = []
    for i, line in enumerate(code.splitlines(), 1):
        prefix = f"{i:03d} | "
        if len(line) <= width - len(prefix):
            lines.append(prefix + line)
        else:
            parts = textwrap.wrap(line, width=width - len(prefix), replace_whitespace=False, drop_whitespace=False)
            lines.append(prefix + parts[0])
            for p in parts[1:]:
                lines.append("    | " + p)
    return "\n".join(lines)


def make_table(rows: list[list[str]], widths: list[float], body_style: ParagraphStyle, hdr_style: ParagraphStyle) -> Table:
    data = [[Paragraph(str(c), hdr_style if r == 0 else body_style) for c in row] for r, row in enumerate(rows)]
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def build_report() -> int:
    pdf_path = Path("docs/Student_Performance_Prediction_Report.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    margin = 15 * mm
    avail_w = A4[0] - 2 * margin
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=17 * mm, bottomMargin=15 * mm)

    s = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=s["Title"], fontName="Helvetica-Bold", fontSize=17, textColor=colors.HexColor("#0F172A"), alignment=0, spaceAfter=4)
    h1_s = ParagraphStyle("H1", parent=s["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=6, spaceAfter=4)
    body_s = ParagraphStyle("B", parent=s["Normal"], fontName="Helvetica", fontSize=9, leading=13, textColor=colors.HexColor("#1E293B"), spaceAfter=5)
    tbl_h = ParagraphStyle("TH", parent=s["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.white)
    tbl_b = ParagraphStyle("TB", parent=s["Normal"], fontName="Helvetica", fontSize=8.5, textColor=colors.HexColor("#0F172A"))
    code_s = ParagraphStyle("C", parent=s["Code"], fontName="Courier", fontSize=7.4, leading=9.3, textColor=colors.HexColor("#0F172A"))
    file_s = ParagraphStyle("F", parent=s["Normal"], fontName="Helvetica-Bold", fontSize=9, textColor=colors.white)

    story = []

    # --- SECTION 1: OVERALL STRUCTURE ---
    story.append(Paragraph("Student Performance Prediction — Simple ML Project", title_s))
    story.append(Paragraph("A beginner-friendly supervised Machine Learning project that cleans raw student data, trains regression models, predicts final scores, and outputs a summary chart.", body_s))
    story.append(Paragraph("1. Overall Project Structure", h1_s))

    tree = (
        "Student performance prediction/\n"
        "|-- data/\n"
        "|   |-- raw/student_performance_raw.csv          # Raw CSV (510 rows with missing values & duplicates)\n"
        "|   +-- processed/student_performance_cleaned.csv # Cleaned CSV (495 rows, 0 missing)\n"
        "|-- outputs/\n"
        "|   |-- model.joblib                             # Saved best ML model\n"
        "|   |-- metrics.csv                              # Linear Regression vs Random Forest scores\n"
        "|   |-- results.png                              # Study Hours & Actual vs Predicted chart\n"
        "|   +-- output.txt                               # Captured console output\n"
        "|-- docs/Student_Performance_Prediction_Report.pdf\n"
        "|-- make_data.py                                 # Generates raw CSV dataset\n"
        "|-- main.py                                      # Loads, cleans, trains, plots & predicts\n"
        "|-- make_report.py                               # Builds this A4 PDF report\n"
        "+-- requirements.txt, README.md"
    )
    tree_box = Table([[Preformatted(tree, code_s)]], colWidths=[avail_w])
    tree_box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    story.append(tree_box)
    story.append(Spacer(1, 8))

    story.append(Paragraph("2. Workflow Steps", h1_s))
    steps_tbl = make_table([
        ["Step", "File", "What It Does"],
        ["1. Raw Data", "make_data.py", "Creates 500 student records + noise (missing cells & 10 duplicates)."],
        ["2. Clean", "main.py", "Removes duplicates/null targets, fills missing numbers with median, encodes Yes/No."],
        ["3. Train", "main.py", "Splits 80/20 train-test, trains Linear Regression & Random Forest, saves best model."],
        ["4. Output", "outputs/", "Generates metrics.csv, results.png plot, output.txt, and sample predictions."],
    ], [24 * mm, 30 * mm, avail_w - 54 * mm], tbl_b, tbl_h)
    story.append(steps_tbl)

    # --- SECTION 2: SOURCE CODE ---
    story.append(PageBreak())
    story.append(Paragraph("3. Project Source Code", h1_s))

    for fname in ["make_data.py", "main.py"]:
        code_text = add_line_numbers(Path(fname).read_text(encoding="utf-8"))
        lines = code_text.splitlines()
        for start in range(0, len(lines), 62):
            chunk = "\n".join(lines[start:start + 62])
            suffix = "" if start == 0 else " (cont.)"
            hdr = Table([[Paragraph(f"File: {fname}{suffix}", file_s)]], colWidths=[avail_w])
            hdr.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E293B")), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
            box = Table([[Preformatted(chunk, code_s)]], colWidths=[avail_w])
            box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 5)]))
            story.append(KeepTogether([hdr, box, Spacer(1, 6)]))

    # --- SECTION 3: OUTPUT AT THE LAST ---
    story.append(PageBreak())
    story.append(Paragraph("4. Program Output & Visual Results", h1_s))

    out_txt = Path("outputs/output.txt").read_text(encoding="utf-8").strip()
    out_box = Table([[Preformatted(out_txt, code_s)]], colWidths=[avail_w])
    out_box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#64748B")), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
    story.append(out_box)
    story.append(Spacer(1, 8))

    mdf = pd.read_csv("outputs/metrics.csv")
    m_rows = [list(mdf.columns)] + [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in mdf.to_numpy()]
    story.append(make_table(m_rows, [70 * mm, 55 * mm, avail_w - 125 * mm], tbl_b, tbl_h))
    story.append(Spacer(1, 8))

    img_path = Path("outputs/results.png")
    if img_path.exists():
        img = Image(str(img_path))
        scale = min(avail_w / img.drawWidth, 72 * mm / img.drawHeight)
        img.drawWidth *= scale
        img.drawHeight *= scale
        story.append(KeepTogether([Paragraph("Figure: Study Hours Relationship & Model Predictions", body_s), img]))

    doc.build(story, canvasmaker=FooterCanvas)
    pages = len(PdfReader(str(pdf_path)).pages)
    if pages > 15:
        raise RuntimeError(f"PDF exceeded 15 pages ({pages})")
    print(f"Report generated: {pdf_path} ({pages} A4 pages)")
    return pages


if __name__ == "__main__":
    build_report()
