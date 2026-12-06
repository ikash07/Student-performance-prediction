"""Generate an A4-formatted project report PDF (<= 15 pages) with structure, source code, and outputs."""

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

from src.config import (
    BASE_DIR,
    FIGURES_DIR,
    METRICS_CSV_PATH,
    REPORT_PDF_PATH,
    RUN_OUTPUT_PATH,
)

SOURCE_FILES = [
    "main.py",
    "src/config.py",
    "src/generate_raw_data.py",
    "src/data_preprocessing.py",
    "src/eda.py",
    "src/train_evaluate.py",
    "src/predict.py",
    "tests/test_pipeline.py",
]


class NumberedA4Canvas(canvas.Canvas):
    """Canvas that renders running headers and 'Page X of Y' footers on A4 pages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        w, h = A4
        self.saveState()
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.6)
        self.line(14 * mm, h - 13 * mm, w - 14 * mm, h - 13 * mm)
        self.line(14 * mm, 12 * mm, w - 14 * mm, 12 * mm)

        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#475569"))
        self.drawString(14 * mm, h - 11 * mm, "Student Performance Prediction — Machine Learning Project Report")
        self.drawRightString(w - 14 * mm, h - 11 * mm, "Format: A4 (210 x 297 mm)")
        self.drawString(14 * mm, 8 * mm, "Repository Structure | Source Code | Execution Outputs")
        self.drawRightString(w - 14 * mm, 8 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def build_styles() -> dict[str, ParagraphStyle]:
    """Create typography styles tailored for compact A4 documentation."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17,
            leading=21, textColor=colors.HexColor("#0F172A"), spaceAfter=4, alignment=0,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
            leading=13, textColor=colors.HexColor("#475569"), spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "SectionH1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.5,
            leading=16, textColor=colors.HexColor("#1E3A8A"), spaceBefore=6, spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "SectionH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10,
            leading=13, textColor=colors.HexColor("#0F172A"), spaceBefore=5, spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "BodyTextCompact", parent=base["Normal"], fontName="Helvetica", fontSize=8.5,
            leading=12, textColor=colors.HexColor("#1E293B"), spaceAfter=4,
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8,
            leading=10, textColor=colors.white,
        ),
        "tbl_cell": ParagraphStyle(
            "TblCell", parent=base["Normal"], fontName="Helvetica", fontSize=7.6,
            leading=10, textColor=colors.HexColor("#0F172A"),
        ),
        "code": ParagraphStyle(
            "CodeBlock", parent=base["Code"], fontName="Courier", fontSize=6.8,
            leading=8.3, textColor=colors.HexColor("#0F172A"), leftIndent=4, rightIndent=4,
        ),
        "tree": ParagraphStyle(
            "TreeBlock", parent=base["Code"], fontName="Courier", fontSize=7.8,
            leading=10.2, textColor=colors.HexColor("#0F172A"),
        ),
        "file_hdr": ParagraphStyle(
            "FileHdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.5,
            leading=11, textColor=colors.white,
        ),
    }


def make_table(
    data: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    header_bg: str = "#1E3A8A",
) -> Table:
    """Create a styled ReportLab table with wrapped Paragraph cells."""
    wrapped_rows = []
    for r_idx, row in enumerate(data):
        cell_style = styles["tbl_hdr"] if r_idx == 0 else styles["tbl_cell"]
        wrapped_rows.append([Paragraph(str(val), cell_style) for val in row])
    tbl = Table(wrapped_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def wrap_source_code(text: str, width: int = 104) -> str:
    """Add line numbers and wrap long lines cleanly to stay inside A4 margins."""
    out_lines: list[str] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        prefix = f"{idx:03d} | "
        if len(line) <= width - len(prefix):
            out_lines.append(prefix + line)
        else:
            wrapped = textwrap.wrap(line, width=width - len(prefix), replace_whitespace=False, drop_whitespace=False)
            out_lines.append(prefix + wrapped[0])
            for cont in wrapped[1:]:
                out_lines.append("    | " + cont)
    return "\n".join(out_lines)


def build_structure_section(styles: dict[str, ParagraphStyle], avail_w: float) -> list:
    """Build Section 1: Project Overview & Overall Structure."""
    story = []
    story.append(Paragraph("Student Performance Prediction — ML Project", styles["title"]))
    story.append(
        Paragraph(
            "End-to-End Supervised Regression Pipeline with Raw Data Cleaning, EDA, Model Benchmarking, "
            "Automated Verification, and Reproducible Reporting",
            styles["subtitle"],
        )
    )

    story.append(Paragraph("1. Overall Project Structure & Architecture", styles["h1"]))
    story.append(
        Paragraph(
            "This project predicts a student's final academic score (0–100 scale) from demographic, behavioral, "
            "and historical academic indicators. Starting from a messy raw CSV dataset containing missing values, "
            "duplicate records, inconsistent category labels, and out-of-range outliers, the pipeline cleans the "
            "data, engineers an engagement feature, benchmarks five regression algorithms via 5-fold cross-validation, "
            "and persists the winning scikit-learn pipeline for inference.",
            styles["body"],
        )
    )

    tree_text = (
        "Student performance prediction/\n"
        "|-- data/\n"
        "|   |-- raw/student_performance_raw.csv          # 1,200 raw records, 15 columns (with noise)\n"
        "|   +-- processed/student_performance_cleaned.csv # 1,170 cleaned records + engagement_index\n"
        "|-- src/\n"
        "|   |-- config.py                                # Paths, feature lists, CV & split constants\n"
        "|   |-- generate_raw_data.py                     # Reproducible raw dataset generator\n"
        "|   |-- data_preprocessing.py                    # Cleaning, outlier bounds, ColumnTransformer\n"
        "|   |-- eda.py                                   # Distribution, correlation, driver plots\n"
        "|   |-- train_evaluate.py                        # 5-model CV benchmark & diagnostic charts\n"
        "|   |-- predict.py                               # Inference helper & grade classification\n"
        "|   +-- generate_document.py                     # Builds this A4 PDF report (<= 15 pages)\n"
        "|-- models/best_student_performance_model.joblib # Serialized preprocessing + Ridge pipeline\n"
        "|-- outputs/\n"
        "|   |-- figures/*.png                            # 4 high-resolution EDA & evaluation figures\n"
        "|   |-- metrics_summary.csv                      # Benchmark metrics across all 5 models\n"
        "|   |-- evaluation_report.json                   # Structured run metadata & test metrics\n"
        "|   +-- run_output.txt                           # Captured pipeline console output\n"
        "|-- tests/test_pipeline.py                       # Automated pytest verification suite\n"
        "|-- docs/Student_Performance_Prediction_Report.pdf\n"
        "|-- main.py                                      # End-to-end pipeline entry point\n"
        "+-- requirements.txt, README.md, .gitignore"
    )
    tree_tbl = Table([[Preformatted(tree_text, styles["tree"])]], colWidths=[avail_w])
    tree_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(tree_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("2. Pipeline Stages & Module Responsibilities", styles["h2"]))
    stage_rows = [
        ["Stage", "Module", "Key Operations & Output"],
        ["1. Raw Data", "src/generate_raw_data.py", "Generates 1,200 rows with missingness, duplicates, typos, and bounds errors."],
        ["2. Cleaning", "src/data_preprocessing.py", "Drops missing targets, deduplicates IDs, normalizes categories, builds ColumnTransformer."],
        ["3. EDA", "src/eda.py", "Plots score distribution, correlation matrix, and key behavioral drivers."],
        ["4. Modeling", "src/train_evaluate.py", "Runs 5-fold CV & holdout evaluation on Linear, Ridge, Tree, RF, and GBR models."],
        ["5. Inference", "src/predict.py", "Loads best joblib pipeline, predicts final_score, assigns letter grade & Pass/Risk."],
        ["6. Testing", "tests/test_pipeline.py", "Verifies data cleaning invariants, saved artifacts, and prediction sanity."],
    ]
    story.append(make_table(stage_rows, [22 * mm, 44 * mm, avail_w - 66 * mm], styles))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3. Raw Dataset Schema (14 Inputs + 1 Target)", styles["h2"]))
    schema_rows = [
        ["Feature Group", "Columns", "Preprocessing Applied"],
        ["Identifiers & Target", "student_id (ID), final_score (0–100 target)", "Drop null target; deduplicate on student_id"],
        ["Numeric (8 raw + 1 eng.)", "age, study_hours_per_week, attendance_pct, previous_score, sleep_hours, tutoring_sessions, assignments_completed_pct, screen_time_hours, engagement_index", "Bounds validation -> Median Imputer -> StandardScaler"],
        ["Categorical (5)", "gender, parental_education, internet_access, extracurricular, family_support", "Case/alias mapping -> Mode Imputer -> OneHotEncoder"],
    ]
    story.append(make_table(schema_rows, [34 * mm, 82 * mm, avail_w - 116 * mm], styles))
    return story


def build_source_code_section(styles: dict[str, ParagraphStyle], avail_w: float) -> list:
    """Build Section 2: Complete Source Code formatted cleanly across A4 pages."""
    story = [PageBreak()]
    story.append(Paragraph("4. Complete Project Source Code", styles["h1"]))
    story.append(
        Paragraph(
            "Below is the complete source code for configuration, raw data creation, preprocessing, EDA, "
            "model training/evaluation, inference, orchestration, and automated tests.",
            styles["body"],
        )
    )

    for rel_path in SOURCE_FILES:
        file_path = BASE_DIR / rel_path
        code_text = wrap_source_code(file_path.read_text(encoding="utf-8"), width=106)
        lines = code_text.splitlines()

        # Chunk long files into ~64-line slices so ReportLab can paginate cleanly without overflowing a single frame
        chunk_size = 64
        for part_idx in range(0, len(lines), chunk_size):
            chunk = "\n".join(lines[part_idx : part_idx + chunk_size])
            suffix = "" if part_idx == 0 else " (cont.)"
            hdr_tbl = Table([[Paragraph(f"File: {rel_path}{suffix}", styles["file_hdr"])]], colWidths=[avail_w])
            hdr_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            code_tbl = Table([[Preformatted(chunk, styles["code"])]], colWidths=[avail_w])
            code_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(KeepTogether([hdr_tbl, code_tbl, Spacer(1, 5)]))

    return story


def build_output_section(styles: dict[str, ParagraphStyle], avail_w: float) -> list:
    """Build Section 3 (placed last): Execution Logs, Metrics Tables, and Visual Plots."""
    story = [PageBreak()]
    story.append(Paragraph("5. Execution Output, Model Metrics & Visual Results", styles["h1"]))

    run_text = RUN_OUTPUT_PATH.read_text(encoding="utf-8").strip() if RUN_OUTPUT_PATH.exists() else "No run output."
    story.append(Paragraph("5.1 Captured Console Execution Output (python main.py)", styles["h2"]))
    out_tbl = Table([[Preformatted(run_text, styles["code"])]], colWidths=[avail_w])
    out_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#64748B")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(out_tbl)
    story.append(Spacer(1, 6))

    if METRICS_CSV_PATH.exists():
        story.append(Paragraph("5.2 Model Benchmark Table (Holdout Test & 5-Fold CV)", styles["h2"]))
        mdf = pd.read_csv(METRICS_CSV_PATH)
        rows = [list(mdf.columns)] + [
            [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in mdf.to_numpy()
        ]
        story.append(make_table(rows, [42 * mm, 28 * mm, 26 * mm, 26 * mm, 28 * mm, avail_w - 150 * mm], styles, "#0F766E"))
        story.append(Spacer(1, 6))

    story.append(Paragraph("5.3 Exploratory Data Analysis & Evaluation Visualizations", styles["h2"]))
    fig_files = [
        ("Figure 1: Final Score Distribution & Feature Correlation Matrix", FIGURES_DIR / "eda_distribution_correlation.png", 66 * mm),
        ("Figure 2: Key Behavioral & Demographic Drivers vs Final Score", FIGURES_DIR / "eda_key_drivers.png", 58 * mm),
        ("Figure 3: Model R2 Benchmark & Actual vs Predicted (Ridge Regression)", FIGURES_DIR / "model_comparison_predictions.png", 64 * mm),
        ("Figure 4: Residual Error Distribution & Top 10 Feature Importances", FIGURES_DIR / "residuals_feature_importance.png", 64 * mm),
    ]
    for caption, img_path, max_h in fig_files:
        if img_path.exists():
            img = Image(str(img_path))
            scale = min(avail_w / img.drawWidth, max_h / img.drawHeight)
            img.drawWidth *= scale
            img.drawHeight *= scale
            story.append(KeepTogether([Paragraph(caption, styles["body"]), img, Spacer(1, 4)]))

    return story


def generate_pdf(output_path: Path = REPORT_PDF_PATH) -> int:
    """Build the A4 PDF report and verify page count <= 15."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    left_m = right_m = 14 * mm
    top_m = 17 * mm
    bot_m = 15 * mm
    avail_w = A4[0] - left_m - right_m

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=left_m,
        rightMargin=right_m,
        topMargin=top_m,
        bottomMargin=bot_m,
        title="Student Performance Prediction ML Report",
        author="Bikash Sarkar",
    )
    styles = build_styles()
    story = (
        build_structure_section(styles, avail_w)
        + build_source_code_section(styles, avail_w)
        + build_output_section(styles, avail_w)
    )
    doc.build(story, canvasmaker=NumberedA4Canvas)

    reader = PdfReader(str(output_path))
    num_pages = len(reader.pages)
    if num_pages > 15:
        raise RuntimeError(f"Generated PDF has {num_pages} pages, exceeding max limit of 15 pages.")
    return num_pages


if __name__ == "__main__":
    pages = generate_pdf()
    print(f"Generated A4 PDF report at {REPORT_PDF_PATH} ({pages} pages)")
