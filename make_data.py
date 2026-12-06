"""Create a simple raw dataset for Student Performance Prediction."""

from pathlib import Path
import numpy as np
import pandas as pd


def create_raw_data(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    study_hours = np.round(np.clip(rng.normal(16, 5.5, n_rows), 2, 35), 1)
    attendance = np.round(np.clip(rng.normal(82, 10, n_rows), 45, 100), 1)
    previous_score = np.round(np.clip(rng.normal(70, 13, n_rows), 30, 99), 1)
    sleep_hours = np.round(np.clip(rng.normal(7, 1.0, n_rows), 4, 10), 1)
    internet = rng.choice(["Yes", "No"], size=n_rows, p=[0.8, 0.2])

    internet_bonus = np.where(internet == "Yes", 2.5, 0.0)
    final_score = (
        10.0
        + 0.50 * previous_score
        + 0.70 * study_hours
        + 0.25 * attendance
        + 0.80 * sleep_hours
        + internet_bonus
        + rng.normal(0, 3.0, n_rows)
    )
    final_score = np.round(np.clip(final_score, 0, 100), 1)

    df = pd.DataFrame({
        "student_id": [f"S{1001 + i}" for i in range(n_rows)],
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "internet_access": internet,
        "final_score": final_score,
    })

    # Add realistic raw-data noise (missing values + 10 duplicate rows)
    for col in ["study_hours", "attendance", "previous_score", "sleep_hours"]:
        df.loc[rng.choice(n_rows, size=12, replace=False), col] = np.nan
    df.loc[rng.choice(n_rows, size=5, replace=False), "final_score"] = np.nan
    df = pd.concat([df, df.sample(10, random_state=seed)], ignore_index=True)

    out_path = Path("data/raw/student_performance_raw.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Raw dataset saved: {out_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    return df


if __name__ == "__main__":
    create_raw_data()
