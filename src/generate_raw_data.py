"""Generate a realistic raw student performance dataset with real-world noise."""

import numpy as np
import pandas as pd

from src.config import DATA_RAW_PATH, RANDOM_STATE


def generate_raw_dataset(n_students: int = 1180, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create raw student data with missingness, duplicates, outliers, and messy labels."""
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{1001 + i}" for i in range(n_students)]
    gender = rng.choice(["Male", "Female"], size=n_students, p=[0.49, 0.51])
    age = rng.integers(15, 21, size=n_students).astype(float)
    study_hours = np.round(np.clip(rng.normal(16.5, 6.2, n_students), 1.0, 38.0), 1)
    attendance = np.round(np.clip(rng.normal(82.0, 11.5, n_students), 40.0, 100.0), 1)
    previous_score = np.round(np.clip(rng.normal(70.0, 13.5, n_students), 25.0, 99.0), 1)
    sleep_hours = np.round(np.clip(rng.normal(7.0, 1.1, n_students), 4.0, 10.0), 1)
    tutoring = rng.integers(0, 7, size=n_students).astype(float)
    parental_edu = rng.choice(
        ["High School", "Associate", "Bachelor", "Master", "PhD"],
        size=n_students,
        p=[0.30, 0.20, 0.30, 0.14, 0.06],
    )
    internet = rng.choice(["Yes", "No"], size=n_students, p=[0.82, 0.18])
    extracurricular = rng.choice(["Yes", "No"], size=n_students, p=[0.45, 0.55])
    family_support = rng.choice(["Low", "Medium", "High"], size=n_students, p=[0.22, 0.48, 0.30])
    assignments = np.round(np.clip(0.55 * attendance + rng.normal(35.0, 9.0, n_students), 25.0, 100.0), 1)
    screen_time = np.round(np.clip(rng.normal(3.6, 1.5, n_students), 0.5, 9.5), 1)

    edu_bonus = pd.Series(parental_edu).map(
        {"High School": 0.0, "Associate": 1.2, "Bachelor": 2.5, "Master": 3.8, "PhD": 5.0}
    ).to_numpy()
    support_bonus = pd.Series(family_support).map({"Low": -1.5, "Medium": 0.8, "High": 2.6}).to_numpy()
    internet_bonus = np.where(internet == "Yes", 2.0, 0.0)
    extra_bonus = np.where(extracurricular == "Yes", 1.2, 0.0)
    sleep_penalty = -0.9 * np.abs(sleep_hours - 7.5)

    signal = (
        8.5
        + 0.48 * previous_score
        + 0.62 * study_hours
        + 0.21 * attendance
        + 0.14 * assignments
        + 0.75 * tutoring
        - 0.85 * screen_time
        + edu_bonus
        + support_bonus
        + internet_bonus
        + extra_bonus
        + sleep_penalty
    )
    final_score = np.round(np.clip(signal + rng.normal(0.0, 3.2, n_students), 0.0, 100.0), 1)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "gender": gender,
            "age": age,
            "study_hours_per_week": study_hours,
            "attendance_pct": attendance,
            "previous_score": previous_score,
            "sleep_hours": sleep_hours,
            "tutoring_sessions": tutoring,
            "parental_education": parental_edu,
            "internet_access": internet,
            "extracurricular": extracurricular,
            "family_support": family_support,
            "assignments_completed_pct": assignments,
            "screen_time_hours": screen_time,
            "final_score": final_score,
        }
    )

    # Inject realistic raw data imperfections
    messy_gender = {"Male": ["male", "M", " Male "], "Female": ["female", "F", "Female "]}
    for idx in rng.choice(n_students, size=45, replace=False):
        df.loc[idx, "gender"] = rng.choice(messy_gender[df.loc[idx, "gender"]])
    for idx in rng.choice(n_students, size=35, replace=False):
        df.loc[idx, "parental_education"] = f" {df.loc[idx, 'parental_education'].lower()} "
    for idx in rng.choice(n_students, size=30, replace=False):
        val = df.loc[idx, "internet_access"]
        df.loc[idx, "internet_access"] = "yes" if val == "Yes" else "n"

    # Inject missing values across feature columns and a few missing targets
    missing_cols = [
        ("gender", 18),
        ("age", 15),
        ("study_hours_per_week", 38),
        ("attendance_pct", 34),
        ("previous_score", 28),
        ("sleep_hours", 26),
        ("tutoring_sessions", 22),
        ("parental_education", 32),
        ("family_support", 25),
        ("assignments_completed_pct", 24),
        ("screen_time_hours", 20),
        ("final_score", 10),
    ]
    for col, count in missing_cols:
        miss_idx = rng.choice(n_students, size=count, replace=False)
        df.loc[miss_idx, col] = np.nan

    # Inject out-of-range numeric anomalies and duplicate rows
    df.loc[rng.choice(n_students, size=4, replace=False), "age"] = [99.0, -2.0, 120.0, 5.0]
    df.loc[rng.choice(n_students, size=4, replace=False), "attendance_pct"] = [118.0, 145.0, -10.0, 109.5]
    df.loc[rng.choice(n_students, size=3, replace=False), "study_hours_per_week"] = [110.0, 95.0, -4.0]

    dup_rows = df.sample(n=20, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def save_raw_dataset() -> pd.DataFrame:
    """Generate and persist the raw CSV dataset."""
    DATA_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_raw_dataset()
    df.to_csv(DATA_RAW_PATH, index=False)
    return df


if __name__ == "__main__":
    raw_df = save_raw_dataset()
    print(f"Saved raw dataset to {DATA_RAW_PATH} with shape {raw_df.shape}")
