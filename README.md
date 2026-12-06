# Student Performance Prediction (Simple ML Project)

A super simple, beginner-friendly Machine Learning project that predicts student final scores (`0–100`) from raw CSV data.

## Project Structure

```text
Student performance prediction/
├── data/
│   ├── raw/student_performance_raw.csv          # Raw dataset (with missing values & duplicates)
│   └── processed/student_performance_cleaned.csv # Cleaned dataset
├── outputs/
│   ├── model.joblib                             # Saved best model
│   ├── metrics.csv                              # Model accuracy table
│   ├── results.png                              # Visualization chart
│   └── output.txt                               # Console output
├── docs/
│   └── Student_Performance_Prediction_Report.pdf # A4 PDF report (structure + code + output)
├── make_data.py                                 # Generates raw data
├── main.py                                      # Cleans, trains, plots & predicts
├── make_report.py                               # Builds A4 PDF report
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python make_data.py
python main.py
python make_report.py
```
