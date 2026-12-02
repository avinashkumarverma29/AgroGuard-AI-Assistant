# AGROGUARD AI Architecture

## Entry point

`app.py` initializes Streamlit, the SQLite database, CSS/theme state, sidebar
navigation and page routing.

## Service modules

- `agroguard/database.py`: SQLite persistence
- `agroguard/data_io.py`: upload and field/type validation
- `agroguard/preprocessing.py`: cleaning and feature engineering
- `agroguard/data_dictionary.py`: units and field definitions
- `agroguard/recommendations.py`: configurable rule-based advisories
- `agroguard/models.py`: shared model utilities
- `agroguard/model_store.py`: Joblib model persistence
- `agroguard/ml/`: yield, soil risk, pond risk, clustering and importance
- `agroguard/pages.py`: feature page UI logic
- `agroguard/dashboard.py`: overview and chart data preparation
- `agroguard/reports.py`: safe CSV and HTML report generation

## Request flow

1. User uploads one or more datasets or opens a packaged source.
2. File format, size, columns and row limits are validated.
3. Missing/duplicate/outlier reports are generated.
4. Cleaning is explicit and reproducible.
5. Clean records are stored in SQLite.
6. Optional model training uses preprocessing pipelines and held-out/CV metrics.
7. Predictions and recommendation results are stored only when the user acts.

## Important boundaries

Correlation and cluster membership do not imply causation. Model output does
not constitute scientific or field validation. Recommendation thresholds are
configuration assumptions and require domain/sampling context.
