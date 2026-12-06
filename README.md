# Student Performance Prediction (ML Project)

An end-to-end supervised Machine Learning regression project that predicts student final academic scores (`0–100`) starting from a realistic messy raw dataset (`data/raw/student_performance_raw.csv`).

## Project Structure

```text
Student performance prediction/
├── data/
│   ├── raw/student_performance_raw.csv          # Raw dataset (1,200 rows, 15 columns)
│   └── processed/student_performance_cleaned.csv # Cleaned dataset (1,170 rows)
├── src/
│   ├── config.py                                # Paths, feature definitions, constants
│   ├── generate_raw_data.py                     # Reproducible raw dataset generator
│   ├── data_preprocessing.py                    # Data cleaning, feature engineering, ColumnTransformer
│   ├── eda.py                                   # Exploratory Data Analysis plots
│   ├── train_evaluate.py                        # 5-fold CV benchmark & evaluation plots
│   ├── predict.py                               # Inference helper & grade classification
│   └── generate_document.py                     # Generates A4 PDF report (<= 15 pages)
├── models/best_student_performance_model.joblib # Saved Ridge Regression pipeline
├── outputs/
│   ├── figures/                                 # EDA & model evaluation charts
│   ├── metrics_summary.csv                      # Model comparison table
│   ├── evaluation_report.json                   # Structured evaluation summary
│   └── run_output.txt                           # Captured pipeline output
├── tests/test_pipeline.py                       # Automated pytest suite
├── docs/Student_Performance_Prediction_Report.pdf
├── main.py                                      # End-to-end orchestrator
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
python -m src.generate_document
pytest -v
```

## Results Summary

- **Raw Data Cleaned**: 1,200 raw rows → 11 missing targets dropped, 19 duplicates removed, 11 out-of-range values replaced with `NaN` → 1,170 clean student records.
- **Best Model**: `Ridge Regression` (5-Fold CV R² = `0.8331`, Holdout Test R² = `0.8618`, RMSE = `3.2725`, MAE = `2.5611`).
- **Documentation**: `docs/Student_Performance_Prediction_Report.pdf` (A4 format, `<= 15` pages) with project structure, source code, and execution outputs.
