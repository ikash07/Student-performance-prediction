"""End-to-end orchestrator for the Student Performance Prediction ML pipeline."""

import io
from contextlib import redirect_stdout

from src.config import DATA_RAW_PATH, RUN_OUTPUT_PATH
from src.data_preprocessing import load_and_prepare_data
from src.eda import generate_eda_plots
from src.generate_raw_data import save_raw_dataset
from src.predict import SAMPLE_STUDENTS, predict_students
from src.train_evaluate import train_and_evaluate


def run_pipeline() -> None:
    """Execute data generation (if needed), cleaning, EDA, training, and inference."""
    print("=" * 68)
    print("STUDENT PERFORMANCE PREDICTION - END-TO-END ML PIPELINE")
    print("=" * 68)

    if not DATA_RAW_PATH.exists():
        raw_df = save_raw_dataset()
        print(f"[1/5] Generated raw dataset: {DATA_RAW_PATH.name} ({raw_df.shape[0]} rows, {raw_df.shape[1]} cols)")
    else:
        print(f"[1/5] Loaded existing raw dataset: {DATA_RAW_PATH.name}")

    X_train, X_test, y_train, y_test, cleaned_df, stats = load_and_prepare_data()
    print("\n[2/5] Data Cleaning & Feature Engineering Summary:")
    for key, val in stats.items():
        print(f"  - {key}: {val}")
    print(f"  - Train/Test split: {len(X_train)} train / {len(X_test)} test samples")

    eda_plots = generate_eda_plots(cleaned_df)
    print(f"\n[3/5] Generated {len(eda_plots)} EDA plots in outputs/figures/")

    train_out = train_and_evaluate(X_train, X_test, y_train, y_test)
    print("\n[4/5] Model Evaluation Benchmark (5-Fold CV + Holdout Test):")
    print(train_out["metrics_df"].to_string(index=False))
    print(f"\n  >> Selected Best Model: {train_out['best_name']}")

    preds_df = predict_students(SAMPLE_STUDENTS)
    print("\n[5/5] Sample Student Predictions:")
    print(preds_df.to_string(index=False))
    print("=" * 68)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_pipeline()
    output_text = buf.getvalue()
    RUN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN_OUTPUT_PATH.write_text(output_text, encoding="utf-8")
    print(output_text)
