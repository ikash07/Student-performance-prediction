"""Simple end-to-end Student Performance Prediction ML script."""

import io
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from make_data import create_raw_data

RAW_PATH = Path("data/raw/student_performance_raw.csv")
CLEAN_PATH = Path("data/processed/student_performance_cleaned.csv")
OUT_DIR = Path("outputs")


def run() -> None:
    print("=== STUDENT PERFORMANCE PREDICTION (SIMPLE ML PROJECT) ===")

    # 1. Load (or generate) raw data
    if not RAW_PATH.exists():
        create_raw_data()
    raw_df = pd.read_csv(RAW_PATH)
    print(f"\n[1] Raw Data Loaded: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    print(f"    Missing values: {int(raw_df.isna().sum().sum())}, Duplicates: {int(raw_df.duplicated().sum())}")

    # 2. Clean data
    df = raw_df.drop_duplicates(subset=["student_id"]).dropna(subset=["final_score"]).copy()
    for col in ["study_hours", "attendance", "previous_score", "sleep_hours"]:
        df[col] = df[col].fillna(df[col].median())
    df["internet_access"] = df["internet_access"].map({"Yes": 1, "No": 0}).fillna(1)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"[2] Cleaned Data Saved: {df.shape[0]} rows (0 missing values)")

    # 3. Train / Test split
    features = ["study_hours", "attendance", "previous_score", "sleep_hours", "internet_access"]
    X_train, X_test, y_train, y_test = train_test_split(df[features], df["final_score"], test_size=0.2, random_state=42)
    print(f"[3] Split: {len(X_train)} train / {len(X_test)} test samples")

    # 4. Train and compare two simple models
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    results = []
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results.append({
            "Model": name,
            "R2 Score": round(r2_score(y_test, preds), 4),
            "MAE": round(mean_absolute_error(y_test, preds), 4),
        })
        trained[name] = (model, preds)

    results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    best_name = results_df.loc[0, "Model"]
    best_model, best_preds = trained[best_name]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, OUT_DIR / "model.joblib")
    results_df.to_csv(OUT_DIR / "metrics.csv", index=False)
    print("\n[4] Model Comparison:")
    print(results_df.to_string(index=False))
    print(f"    Best Model: {best_name}")

    # 5. Save simple 2-panel result chart
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].scatter(df["study_hours"], df["final_score"], alpha=0.5, s=20, color="#2563eb")
    axes[0].set_title("Study Hours vs Final Score")
    axes[0].set_xlabel("Study Hours / Week")
    axes[0].set_ylabel("Final Score")

    axes[1].scatter(y_test, best_preds, alpha=0.6, s=22, color="#059669")
    lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
    axes[1].plot(lims, lims, "r--", lw=1.5, label="Ideal Fit")
    axes[1].set_title(f"Actual vs Predicted ({best_name})")
    axes[1].set_xlabel("Actual Score")
    axes[1].set_ylabel("Predicted Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(OUT_DIR / "results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 6. Sample predictions
    sample = pd.DataFrame([
        {"study_hours": 22, "attendance": 92, "previous_score": 82, "sleep_hours": 7.5, "internet_access": 1},
        {"study_hours": 14, "attendance": 78, "previous_score": 66, "sleep_hours": 6.5, "internet_access": 1},
        {"study_hours": 6,  "attendance": 55, "previous_score": 45, "sleep_hours": 5.0, "internet_access": 0},
    ])
    sample["predicted_score"] = best_model.predict(sample).round(2).clip(0, 100)
    print("\n[5] Sample Student Predictions:")
    print(sample.to_string(index=False))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        run()
    text = buf.getvalue()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "output.txt").write_text(text, encoding="utf-8")
    print(text)
