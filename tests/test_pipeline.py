"""Automated tests for Student Performance Prediction pipeline."""

from pathlib import Path

from src.config import BEST_MODEL_PATH, DATA_CLEAN_PATH, DATA_RAW_PATH, METRICS_CSV_PATH
from src.data_preprocessing import clean_raw_data, load_and_prepare_data
from src.generate_raw_data import generate_raw_dataset
from src.predict import SAMPLE_STUDENTS, predict_students


def test_raw_data_cleaning_removes_anomalies():
    raw_df = generate_raw_dataset(n_students=200, seed=7)
    cleaned_df, stats = clean_raw_data(raw_df)

    assert stats["duplicates_removed"] > 0
    assert cleaned_df["student_id"].is_unique
    assert cleaned_df["final_score"].isna().sum() == 0
    assert set(cleaned_df["gender"].dropna().unique()).issubset({"Male", "Female"})
    assert (cleaned_df["age"].dropna() <= 25.0).all()
    assert (cleaned_df["attendance_pct"].dropna() <= 100.0).all()


def test_end_to_end_artifacts_and_prediction():
    assert DATA_RAW_PATH.exists(), "Raw dataset CSV should exist"
    assert DATA_CLEAN_PATH.exists(), "Cleaned dataset CSV should exist"
    assert BEST_MODEL_PATH.exists(), "Trained model artifact should exist"
    assert METRICS_CSV_PATH.exists(), "Evaluation metrics CSV should exist"

    X_train, X_test, y_train, y_test, _, _ = load_and_prepare_data()
    assert len(X_train) > len(X_test) > 0

    preds = predict_students(SAMPLE_STUDENTS)
    assert len(preds) == len(SAMPLE_STUDENTS)
    assert preds["predicted_score"].between(0, 100).all()
    assert preds.loc[0, "predicted_score"] > preds.loc[2, "predicted_score"]
