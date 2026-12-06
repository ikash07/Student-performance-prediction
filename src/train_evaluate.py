"""Train, cross-validate, compare, and evaluate ML regression models."""

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_CSV_PATH,
    RANDOM_STATE,
    REPORT_JSON_PATH,
)
from src.data_preprocessing import build_preprocessor


def get_candidate_models() -> dict[str, Any]:
    """Return dictionary of regression estimators to benchmark."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(max_depth=7, min_samples_leaf=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.06, max_depth=3, random_state=RANDOM_STATE),
    }


def plot_model_evaluation(
    metrics_df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    best_pipeline: Pipeline,
    best_name: str,
) -> list[str]:
    """Generate model benchmark, actual vs predicted, residuals, and feature importance charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # 1. Model comparison & Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    sns.barplot(data=metrics_df, x="Test R2", y="Model", hue="Model", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_xlim(0, 1.0)
    axes[0].set_title("Model Benchmark (Test R2 Score)", fontweight="bold")
    for idx, val in enumerate(metrics_df["Test R2"]):
        axes[0].text(val + 0.015, idx, f"{val:.3f}", va="center", fontsize=9)

    axes[1].scatter(y_test, y_pred, alpha=0.5, s=22, color="#2563eb", edgecolors="white", linewidth=0.4)
    lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
    axes[1].plot(lims, lims, "r--", lw=1.5, label="Ideal Fit (y = x)")
    axes[1].set_title(f"Actual vs Predicted ({best_name})", fontweight="bold")
    axes[1].set_xlabel("Actual Final Score")
    axes[1].set_ylabel("Predicted Final Score")
    axes[1].legend()
    plt.tight_layout()
    p1 = FIGURES_DIR / "model_comparison_predictions.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))

    # 2. Residuals & Top Feature Importances
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    residuals = y_test - y_pred
    sns.histplot(residuals, bins=25, kde=True, color="#059669", ax=axes[0])
    axes[0].axvline(0, color="#dc2626", linestyle="--")
    axes[0].set_title("Residual Error Distribution", fontweight="bold")
    axes[0].set_xlabel("Prediction Error (Actual - Predicted)")

    estimator = best_pipeline.named_steps["model"]
    feat_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    else:
        importances = np.abs(estimator.coef_)
    imp_df = pd.DataFrame({"Feature": clean_names, "Importance": importances}).sort_values("Importance", ascending=False).head(10)
    sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", legend=False, palette="mako", ax=axes[1])
    axes[1].set_title(f"Top 10 Feature Importances ({best_name})", fontweight="bold")
    plt.tight_layout()
    p2 = FIGURES_DIR / "residuals_feature_importance.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))
    return paths


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Train all models, log metrics, save best pipeline and evaluation charts."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in get_candidate_models().items():
        pipe = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        results.append(
            {
                "Model": name,
                "CV R2 Mean": round(float(cv_r2.mean()), 4),
                "CV R2 Std": round(float(cv_r2.std()), 4),
                "Test R2": round(float(r2_score(y_test, preds)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
                "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
            }
        )
        pipelines[name] = pipe

    metrics_df = pd.DataFrame(results).sort_values(by=["Test R2", "RMSE"], ascending=[False, True]).reset_index(drop=True)
    best_name = str(metrics_df.loc[0, "Model"])
    best_pipeline = pipelines[best_name]
    best_preds = best_pipeline.predict(X_test)

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)

    plot_paths = plot_model_evaluation(metrics_df, y_test, best_preds, best_pipeline, best_name)

    report = {
        "best_model": best_name,
        "best_metrics": metrics_df.iloc[0].to_dict(),
        "all_models": results,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "plot_paths": plot_paths,
    }
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"metrics_df": metrics_df, "best_name": best_name, "best_pipeline": best_pipeline, "report": report}
