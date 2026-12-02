# AGROGUARD AI

A Python + Streamlit decision-support project for exploring India-focused agriculture and water data:
- State-level Soil Health Card nutrient records
- Official Soil Health Cards issuance records
- CPCB surface-water observations
- State/UT inland fish-production records

## Modular architecture

- `app.py` — Streamlit entry point, shared UI shell, navigation and route selection.
- `agroguard/database.py` — SQLite uploads, cleaned records, analysis runs and recommendation history.
- `agroguard/data_io.py` — CSV/Excel upload and basic dataset validation.
- `agroguard/data_catalog.py` — manifest validation and safe resolution of registered packaged CSV files.
- `agroguard/assistant.py` — local, transparent question routing and source-grounded summaries; no external LLM/API.
- `agroguard/preprocessing.py` — duplicate removal and missing-value preprocessing.
- `agroguard/models.py` — regression, classification and K-Means model training with held-out evaluation.
- `agroguard/recommendations.py` — transparent rule-based screening recommendations.
- `agroguard/reports.py` — CSV and HTML report generation.
- `agroguard/pages.py` — reusable Streamlit feature pages.
- `agroguard/ml/yield_prediction.py` — yield comparison, full regression metrics and persisted best model.
- `agroguard/ml/soil_risk.py` — configurable soil pH-derived risk classification.
- `agroguard/ml/pond_risk.py` — pond pH and dissolved-oxygen risk classification.
- `agroguard/ml/clustering.py` — farm/pond K-Means clustering and silhouette evaluation.
- `agroguard/ml/feature_importance.py` — tree feature importance and coefficient magnitude analysis.
- `agroguard/model_store.py` — joblib model persistence and loading.
- `recommendation_engine/` — existing reference-rule evaluator and source-backed rules.
- `data_quality.py` and `what_if.py` — lightweight data-quality and scenario helpers.

## Dataset integration

`agroguard/data_io.py` supports CSV and Excel ingestion, including multiple uploaded
files, data-type summaries, missing-value analysis, duplicate detection and
outlier screening. `agroguard/data_dictionary.py` defines the requested field
schema, units and purpose.

The repository manifest identifies accessible observed datasets. It does not
download web pages or infer that a webpage contains a dataset. Some requested
fields are unavailable in the supplied files, including complete fertilizer,
rainfall, fish-density, water-chestnut-yield and linked farm/pond records.
The Dataset Explorer shows source metadata but keeps dataset values, rows and
charts hidden. The AI Assistant can answer source-grounded questions and only
returns raw rows after an explicit records request, subject to the configured
display limit. Sources are not joined without verified linkage keys; the
demonstration template stays separately labelled.

The **AI Assistant** page answers questions using the dashboard overview,
selected local dataset, or catalog. It reports source-scoped summaries and
data-quality checks; raw rows are shown only after an explicit records request,
and the preview is capped.
This built-in assistant is not a general generative model and does not claim
validated predictions.

`datasets/demonstration/agroguard_demonstration_template.csv` is explicitly for
software testing. It must remain separate from observed/research datasets.

## Important data note

The included processed datasets come from the supplied Soil Health Card record,
data.gov.in and the Central Pollution Control Board through the National Water
Data Portal. Use source metadata and sampling context when interpreting records.
No prediction model is enabled unless a valid supervised target is added and
independently validated.

## 1. Install Python

Use Python 3.10 or newer. Open a terminal in this project folder.

## 2. Create and activate a virtual environment (recommended)

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Start the website

```bash
streamlit run app.py
```

Streamlit will print a local address, usually `http://localhost:8501`.

## 5. Run tests

```bash
python -m unittest discover -s tests -v
```

## 6. Add your own datasets

Place CSV files in the matching folder:
- `datasets/processed/soil/`
- `datasets/processed/pond/`
- `datasets/processed/farming/`

Update `datasets/dataset_manifest.csv` with the relative path, domain, data type
(`observed` or `unverified`), source, notes, geographic scope, time coverage,
and any header rows to skip. Registered CSV paths must remain under
`datasets/processed/`.

Keep soil and pond measurements in separate datasets. Record units and sampling
details in your project documentation.

## Current features
 
- Professional overview with data-backed KPI cards
- Focused sidebar navigation for Home, AI Assistant, Dashboard Analytics, My Reports, Dataset Explorer, AI Predictions, Data Visualization, Recent Activity, Saved Results, Settings, User Profile, and Help & Support
- Minimal Home dashboard inspired by the supplied visual reference, with a working assistant search and quick actions to the user-facing sections
- Research-focused Project Impact page describing users, workflow, potential benefits, sources and limitations
- Collapsible sidebar, top navigation, notification/profile controls and a light theme
- Soil, pond, nutrient, fish, pesticide and what-if pages
- CSV and Excel upload with multiple-file support
- Integrated source catalog for packaged data, saved uploads, and a separately labelled test template
- Local AI Assistant page for source-aware questions, summaries, and on-request row inspection
- Column detection, data typing, missing values, duplicates and outlier screening
- Cleaning and SQLite persistence
- Yield regression and model comparison
- Soil/pond risk classifiers with cross-validation
- K-Means clustering and feature-importance analysis
- Configurable rule-based recommendations
- Sanitized CSV exports and HTML/CSV reports

Generated HTML reports, analysis results, settings, and local profile preferences
are stored in SQLite. User profile details are local workspace information only;
this prototype does not provide sign-in or cloud account management.

The project is a decision-support prototype, not a validated diagnostic system.
Its potential benefits have not been measured in a field deployment. Packaged
soil, water and fish datasets have different geographic scales and are not
automatically linked to individual farms or ponds; the dashboard keeps these
limitations visible and does not infer causation.

## Database documentation

SQLite is stored at `data/agroguard.db`. Its domain tables cover uploads,
uploaded records, farms, ponds, soil records, water-quality records, fertilizer
usage, fish farming, water-chestnut farming, analysis runs, prediction history
and recommendations. Inserts use parameterized SQL.

## Dataset documentation

The manifest at `datasets/dataset_manifest.csv` identifies accessible source
datasets and whether they are observed or unverified. The data dictionary at
the Data Upload page lists supported fields, units and purposes. Uploaded data
is separated from packaged observed and demonstration sources through source
classification metadata.

## Current limitations
 
- No model should be treated as scientifically validated until independently
  collected and field-validated.
- The supplied sources do not provide a complete linked farm/pond yield target.
- Rainfall, fertilizer, fish density, water-chestnut yield and some pond fields
  may be unavailable and are shown as missing rather than estimated.
- Reference thresholds are configurable screening assumptions and are not
  universal crop-, location-, species- or regulation-specific limits.
- What-If analysis remains arithmetic and does not predict biological outcomes.

## Suggested next development steps

1. Add more Indian datasets with documented collection and laboratory methods.
2. Record column definitions, units, source, date, location and sampling method.
3. Perform exploratory analysis and data cleaning.
4. Add clustering only after reviewing feature suitability and data quality.
5. Add supervised learning only when genuine, correctly linked target labels exist.
6. Validate and document every recommendation rule.
7. Test the app with missing, malformed and out-of-range data.
