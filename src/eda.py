"""Exploratory Data Analysis (EDA) visualizations for student performance."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COL

sns.set_theme(style="whitegrid", palette="deep")


def generate_eda_plots(df: pd.DataFrame) -> list[str]:
    """Create EDA figures and return list of saved image file paths."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # 1. Target score distribution & correlation heatmap side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
    sns.histplot(df[TARGET_COL], bins=24, kde=True, color="#2563eb", ax=axes[0])
    axes[0].axvline(df[TARGET_COL].mean(), color="#dc2626", linestyle="--", label=f"Mean: {df[TARGET_COL].mean():.1f}")
    axes[0].set_title("Final Score Distribution", fontweight="bold")
    axes[0].set_xlabel("Final Score (0-100)")
    axes[0].legend()

    corr_labels = {
        "previous_score": "prev_score",
        "study_hours_per_week": "study_hrs",
        "attendance_pct": "attendance",
        "assignments_completed_pct": "assignments",
        "screen_time_hours": "screen_time",
        "engagement_index": "engagement",
        TARGET_COL: "final_score",
    }
    corr = df[list(corr_labels.keys())].rename(columns=corr_labels).corr()
    sns.heatmap(
        corr, annot=True, fmt=".2f", annot_kws={"size": 8},
        cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8}, ax=axes[1],
    )
    axes[1].set_title("Feature Correlation Matrix", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    p1 = FIGURES_DIR / "eda_distribution_correlation.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Key behavioral drivers vs Final Score
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    sns.regplot(data=df, x="study_hours_per_week", y=TARGET_COL, scatter_kws={"alpha": 0.35, "s": 18}, line_kws={"color": "#dc2626"}, ax=axes[0])
    axes[0].set_title("Study Hours vs Final Score", fontweight="bold")

    sns.regplot(data=df, x="previous_score", y=TARGET_COL, scatter_kws={"alpha": 0.35, "s": 18, "color": "#059669"}, line_kws={"color": "#dc2626"}, ax=axes[1])
    axes[1].set_title("Previous Score vs Final Score", fontweight="bold")

    order = ["High School", "Associate", "Bachelor", "Master", "PhD"]
    sns.boxplot(data=df, x="parental_education", y=TARGET_COL, order=order, hue="parental_education", legend=False, ax=axes[2])
    axes[2].set_title("Parental Education vs Score", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p2 = FIGURES_DIR / "eda_key_drivers.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p2))

    return saved_paths
