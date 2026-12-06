"""Central configuration for paths, features, and model settings."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = BASE_DIR / "data" / "raw" / "student_performance_raw.csv"
DATA_CLEAN_PATH = BASE_DIR / "data" / "processed" / "student_performance_cleaned.csv"
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_student_performance_model.joblib"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_CSV_PATH = OUTPUTS_DIR / "metrics_summary.csv"
REPORT_JSON_PATH = OUTPUTS_DIR / "evaluation_report.json"
RUN_OUTPUT_PATH = OUTPUTS_DIR / "run_output.txt"
DOCS_DIR = BASE_DIR / "docs"
REPORT_PDF_PATH = DOCS_DIR / "Student_Performance_Prediction_Report.pdf"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET_COL = "final_score"

NUMERIC_FEATURES = [
    "age",
    "study_hours_per_week",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "tutoring_sessions",
    "assignments_completed_pct",
    "screen_time_hours",
    "engagement_index",
]

CATEGORICAL_FEATURES = [
    "gender",
    "parental_education",
    "internet_access",
    "extracurricular",
    "family_support",
]
