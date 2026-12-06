"""Inference utility to predict final scores for new student profiles."""

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH
from src.data_preprocessing import engineer_features


def assign_grade(score: float) -> str:
    """Convert numerical final score into letter grade."""
    if score >= 90:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def predict_students(records: list[dict[str, Any]], model_path=BEST_MODEL_PATH) -> pd.DataFrame:
    """Load trained pipeline and return predicted score and grade for each student."""
    pipeline = joblib.load(model_path)
    input_df = pd.DataFrame(records)
    enriched_df = engineer_features(input_df)
    preds = np.clip(pipeline.predict(enriched_df), 0.0, 100.0)

    result = input_df[["student_id", "study_hours_per_week", "attendance_pct", "previous_score"]].copy()
    result["predicted_score"] = np.round(preds, 2)
    result["predicted_grade"] = [assign_grade(s) for s in result["predicted_score"]]
    result["status"] = ["Pass" if s >= 50.0 else "At Risk" for s in result["predicted_score"]]
    return result


SAMPLE_STUDENTS: list[dict[str, Any]] = [
    {
        "student_id": "NEW_01", "gender": "Female", "age": 17, "study_hours_per_week": 20.0,
        "attendance_pct": 91.0, "previous_score": 81.0, "sleep_hours": 7.5,
        "tutoring_sessions": 2, "parental_education": "Master", "internet_access": "Yes",
        "extracurricular": "Yes", "family_support": "High",
        "assignments_completed_pct": 92.0, "screen_time_hours": 2.2,
    },
    {
        "student_id": "NEW_02", "gender": "Male", "age": 18, "study_hours_per_week": 14.0,
        "attendance_pct": 80.0, "previous_score": 68.0, "sleep_hours": 6.5,
        "tutoring_sessions": 1, "parental_education": "Bachelor", "internet_access": "Yes",
        "extracurricular": "No", "family_support": "Medium",
        "assignments_completed_pct": 78.0, "screen_time_hours": 4.2,
    },
    {
        "student_id": "NEW_03", "gender": "Male", "age": 19, "study_hours_per_week": 5.5,
        "attendance_pct": 58.0, "previous_score": 44.0, "sleep_hours": 5.0,
        "tutoring_sessions": 0, "parental_education": "High School", "internet_access": "No",
        "extracurricular": "No", "family_support": "Low",
        "assignments_completed_pct": 50.0, "screen_time_hours": 7.5,
    },
]


if __name__ == "__main__":
    print(predict_students(SAMPLE_STUDENTS).to_string(index=False))
