"""Raw data cleaning, feature engineering, and sklearn preprocessing pipeline."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_CLEAN_PATH,
    DATA_RAW_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)

CATEGORY_NORMALIZERS: dict[str, dict[str, str]] = {
    "gender": {"m": "Male", "male": "Male", "f": "Female", "female": "Female"},
    "internet_access": {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"},
    "extracurricular": {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"},
    "parental_education": {
        "high school": "High School",
        "associate": "Associate",
        "bachelor": "Bachelor",
        "master": "Master",
        "phd": "PhD",
    },
    "family_support": {"low": "Low", "medium": "Medium", "high": "High"},
}

VALID_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (14.0, 25.0),
    "attendance_pct": (0.0, 100.0),
    "study_hours_per_week": (0.0, 60.0),
    "previous_score": (0.0, 100.0),
    "sleep_hours": (3.0, 12.0),
    "assignments_completed_pct": (0.0, 100.0),
    "screen_time_hours": (0.0, 16.0),
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven composite features."""
    out = df.copy()
    study = out["study_hours_per_week"].fillna(out["study_hours_per_week"].median())
    attend = out["attendance_pct"].fillna(out["attendance_pct"].median())
    assign = out["assignments_completed_pct"].fillna(out["assignments_completed_pct"].median())
    out["engagement_index"] = np.round((0.4 * attend + 0.4 * assign + 0.2 * (study * 2.5)), 2)
    return out


def clean_raw_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw dataset: deduplicate, standardize labels, validate bounds, and save."""
    raw_rows = len(df)
    raw_missing = int(df.isna().sum().sum())

    cleaned = df.dropna(subset=[TARGET_COL]).copy()
    dropped_missing_target = raw_rows - len(cleaned)

    cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)
    duplicates_removed = raw_rows - dropped_missing_target - len(cleaned)

    for col, mapping in CATEGORY_NORMALIZERS.items():
        series = cleaned[col].astype("string").str.strip().str.lower()
        cleaned[col] = series.map(mapping)

    outliers_replaced = 0
    for col, (low, high) in VALID_BOUNDS.items():
        mask = (cleaned[col] < low) | (cleaned[col] > high)
        outliers_replaced += int(mask.sum())
        cleaned.loc[mask, col] = np.nan

    cleaned = engineer_features(cleaned)

    stats = {
        "raw_rows": raw_rows,
        "raw_missing_cells": raw_missing,
        "dropped_missing_target": dropped_missing_target,
        "duplicates_removed": duplicates_removed,
        "outliers_replaced_with_nan": outliers_replaced,
        "cleaned_rows": len(cleaned),
        "remaining_missing_cells": int(cleaned.isna().sum().sum()),
    }
    return cleaned, stats


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, clean and persist it, then return train/test splits."""
    raw_df = pd.read_csv(DATA_RAW_PATH)
    cleaned_df, stats = clean_raw_data(raw_df)

    DATA_CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(DATA_CLEAN_PATH, index=False)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = cleaned_df[feature_cols]
    y = cleaned_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test, cleaned_df, stats


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
