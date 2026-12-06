"""Generate an easy-to-read, well-filled A4 PDF report (<= 15 pages)."""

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
    """Draws clean top header and bottom 'Page X of Y' footer on each A4 page."""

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
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(14 * mm, h - 13 * mm, w - 14 * mm, h - 13 * mm)
            self.line(14 * mm, 12 * mm, w - 14 * mm, 12 * mm)
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#475569"))
            self.drawString(14 * mm, h - 10.5 * mm, "Student Performance Prediction — Simple ML Project")
            self.drawRightString(w - 14 * mm, h - 10.5 * mm, "A4 Document")
            self.drawString(14 * mm, 8 * mm, "Project Structure | Source Code | Final Output")
            self.drawRightString(w - 14 * mm, 8 * mm, f"Page {self._pageNumber} of {total}")
            super().showPage()
        super().save()


def add_line_numbers(code: str, width: int = 92) -> list[str]:
    """Return line-numbered and cleanly wrapped lines."""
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
    return lines


def make_table(rows: list[list[str]], widths: list[float], body_s: ParagraphStyle, hdr_s: ParagraphStyle, pad: int = 5) -> Table:
    data = [[Paragraph(str(c), hdr_s if r == 0 else body_s) for c in row] for r, row in enumerate(rows)]
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def make_code_card(title: str, lines: list[str], avail_w: float, file_s: ParagraphStyle, code_s: ParagraphStyle) -> list:
    """Render a full-width header + monospace code box."""
    hdr = Table([[Paragraph(title, file_s)]], colWidths=[avail_w])
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    box = Table([[Preformatted("\n".join(lines), code_s)]], colWidths=[avail_w])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [KeepTogether([hdr, box])]


def build_report() -> int:
    pdf_path = Path("docs/Student_Performance_Prediction_Report.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    margin = 14 * mm
    avail_w = A4[0] - 2 * margin
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=margin, rightMargin=margin, topMargin=17 * mm, bottomMargin=15 * mm,
    )

    s = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=s["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#0F172A"), alignment=0, spaceAfter=4)
    sub_s = ParagraphStyle("Sub", parent=s["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor("#475569"), spaceAfter=8)
    h1_s = ParagraphStyle("H1", parent=s["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=colors.HexColor("#1E3A8A"), spaceBefore=7, spaceAfter=4)
    body_s = ParagraphStyle("B", parent=s["Normal"], fontName="Helvetica", fontSize=9.2, leading=13.2, textColor=colors.HexColor("#1E293B"), spaceAfter=5)
    tbl_h = ParagraphStyle("TH", parent=s["Normal"], fontName="Helvetica-Bold", fontSize=8.6, leading=11, textColor=colors.white)
    tbl_b = ParagraphStyle("TB", parent=s["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#0F172A"))
    code_s = ParagraphStyle("C", parent=s["Code"], fontName="Courier", fontSize=7.9, leading=10.5, textColor=colors.HexColor("#0F172A"))
    out_s = ParagraphStyle("O", parent=s["Code"], fontName="Courier", fontSize=7.5, leading=10.2, textColor=colors.HexColor("#0F172A"))
    file_s = ParagraphStyle("F", parent=s["Normal"], fontName="Helvetica-Bold", fontSize=9.2, leading=12, textColor=colors.white)

    story = []

    # ==================== PAGE 1: OVERALL PROJECT STRUCTURE ====================
    story.append(Paragraph("Student Performance Prediction — Simple ML Project", title_s))
    story.append(Paragraph(
        "An easy-to-follow Machine Learning project that takes raw student data, cleans mistakes automatically, "
        "trains two prediction models, and shows how accurately we can predict a student's final exam score (0–100).",
        sub_s,
    ))

    story.append(Paragraph("1. Overall Project Structure", h1_s))
    tree = (
        "Student performance prediction/\n"
        "|-- data/\n"
        "|   |-- raw/student_performance_raw.csv          # Raw CSV (510 rows, with noise)\n"
        "|   +-- processed/student_performance_cleaned.csv # Cleaned CSV (495 valid rows)\n"
        "|-- outputs/\n"
        "|   |-- model.joblib                             # Saved best ML model\n"
        "|   |-- metrics.csv                              # Model accuracy comparison\n"
        "|   |-- results.png                              # 2-panel visualization chart\n"
        "|   +-- output.txt                               # Full terminal output text\n"
        "|-- docs/Student_Performance_Prediction_Report.pdf # This A4 project document\n"
        "|-- make_data.py                                 # Step 1: Generates raw dataset\n"
        "|-- main.py                                      # Step 2: Cleans, trains & predicts\n"
        "|-- make_report.py                               # Step 3: Builds this A4 report\n"
        "+-- requirements.txt, README.md"
    )
    tree_box = Table([[Preformatted(tree, out_s)]], colWidths=[avail_w])
    tree_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(tree_box)
    story.append(Spacer(1, 6))

    story.append(Paragraph("2. How the Project Works (4 Simple Steps)", h1_s))
    story.append(make_table([
        ["Step", "Script", "Easy Explanation"],
        ["1. Create Raw Data", "make_data.py", "Creates 500 student records plus realistic errors (blank cells and 10 duplicate rows)."],
        ["2. Clean the Data", "main.py", "Deletes duplicates and blank targets, fills missing numbers with median, turns Yes/No into 1/0."],
        ["3. Train & Compare", "main.py", "Uses 80% data to train Linear Regression & Random Forest, then tests both on the remaining 20%."],
        ["4. Save Outputs", "main.py", "Saves the winning model, prints sample predictions, and draws a 2-panel result graph."],
    ], [30 * mm, 27 * mm, avail_w - 57 * mm], tbl_b, tbl_h, pad=5))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3. Dataset Columns Explained (7 Simple Columns)", h1_s))
    story.append(make_table([
        ["Column Name", "Type", "What It Means"],
        ["student_id", "ID", "Unique ID for each student (e.g., S1001). Used to find and remove duplicates."],
        ["study_hours", "Input", "Weekly study hours (2 to 35 hours)."],
        ["attendance", "Input", "Class attendance percentage (45% to 100%)."],
        ["previous_score", "Input", "Student's past exam score (30 to 99 marks)."],
        ["sleep_hours", "Input", "Average sleep per night (4 to 10 hours)."],
        ["internet_access", "Input", "Home internet availability ('Yes' or 'No', converted to 1 or 0)."],
        ["final_score", "Target", "Final exam score (0 to 100) that the ML model learns to predict."],
    ], [34 * mm, 18 * mm, avail_w - 52 * mm], tbl_b, tbl_h, pad=4))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4. Tools & Libraries Used", h1_s))
    story.append(Paragraph(
        "<b>Python 3</b> with <b>Pandas</b> (data loading & cleaning), <b>Scikit-Learn</b> (Linear Regression, "
        "Random Forest, train/test split, R² & MAE metrics), <b>Matplotlib</b> (charts), <b>Joblib</b> (saving the "
        "trained model), and <b>ReportLab</b> (generating this A4 PDF report).",
        body_s,
    ))

    # ==================== PAGE 2: SOURCE CODE (make_data.py) ====================
    story.append(PageBreak())
    story.append(Paragraph("5. Project Source Code", h1_s))
    story.append(Paragraph(
        "<b>Part A — Raw Dataset Generator (make_data.py):</b> Creates realistic student records and intentionally "
        "adds missing values and duplicate rows so the main script can demonstrate raw data cleaning.",
        body_s,
    ))
    make_data_lines = add_line_numbers(Path("make_data.py").read_text(encoding="utf-8"), width=94)
    story.extend(make_code_card("File: make_data.py (Complete Source Code)", make_data_lines, avail_w, file_s, code_s))

    # ==================== PAGES 3–4: SOURCE CODE (main.py) ====================
    story.append(PageBreak())
    story.append(Paragraph(
        "<b>Part B — Main ML Pipeline (main.py):</b> Loads the raw CSV, cleans missing and duplicate entries, "
        "trains Linear Regression and Random Forest, saves the best model and chart, and predicts 3 sample students.",
        body_s,
    ))
    main_lines = add_line_numbers(Path("main.py").read_text(encoding="utf-8"), width=94)
    mid = len(main_lines) // 2
    story.extend(make_code_card("File: main.py (Part 1 of 2)", main_lines[:mid], avail_w, file_s, code_s))

    story.append(PageBreak())
    story.extend(make_code_card("File: main.py (Part 2 of 2)", main_lines[mid:], avail_w, file_s, code_s))

    # ==================== PAGE 5 (LAST): FINAL OUTPUT & CHART ====================
    story.append(PageBreak())
    story.append(Paragraph("6. Final Output & Visual Results", h1_s))
    story.append(Paragraph("Below is the exact terminal output, model accuracy table, result chart, and simple takeaway.", body_s))

    out_txt = Path("outputs/output.txt").read_text(encoding="utf-8").strip()
    out_box = Table([[Preformatted(out_txt, out_s)]], colWidths=[avail_w])
    out_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#64748B")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(out_box)
    story.append(Spacer(1, 6))

    mdf = pd.read_csv("outputs/metrics.csv")
    m_rows = [list(mdf.columns)] + [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in mdf.to_numpy()]
    story.append(make_table(m_rows, [65 * mm, 55 * mm, avail_w - 120 * mm], tbl_b, tbl_h, pad=4))
    story.append(Spacer(1, 6))

    img_path = Path("outputs/results.png")
    if img_path.exists():
        img = Image(str(img_path))
        scale = min(avail_w / img.drawWidth, 72 * mm / img.drawHeight)
        img.drawWidth *= scale
        img.drawHeight *= scale
        story.append(KeepTogether([Paragraph("<b>Result Graph:</b> Study Hours Relationship (Left) & Actual vs Predicted Scores (Right)", body_s), img]))
        story.append(Spacer(1, 6))

    takeaway = Table([[Paragraph(
        "<b>Simple Conclusion:</b> Cleaning removed 10 duplicates and 5 missing-target rows, leaving 495 clean records. "
        "<b>Linear Regression</b> performed best (<b>R² = 0.8343</b>, average error <b>2.59 marks</b>), closely matching actual scores.",
        body_s,
    )]], colWidths=[avail_w])
    takeaway.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#3B82F6")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(takeaway)

    doc.build(story, canvasmaker=FooterCanvas)
    pages = len(PdfReader(str(pdf_path)).pages)
    if pages > 15:
        raise RuntimeError(f"PDF exceeded 15 pages ({pages})")
    print(f"Report generated: {pdf_path} ({pages} A4 pages)")
    return pages


if __name__ == "__main__":
    build_report()
