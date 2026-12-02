<div align="center">
  <h1>AgroGuard AI</h1>
  <p><strong>A field-aware workspace for exploring soil, water, and farming data.</strong></p>
  <p>Review packaged observations or your own files, check data quality, and keep analysis in context.</p>
  <img src="assets/dashboard-overview.png" alt="AgroGuard home dashboard with an assistant prompt, soil and water indicators, suggested questions, and quick actions." width="960">
</div>

<p align="center">
  <em>A local decision-support prototype built with Python and Streamlit.</em>
</p>

> Dashboard indicators are calculated from the included datasets. They are screening summaries, not validated farm measurements or diagnoses.

## On this page

[What it does](#what-it-does) · [How it works](#how-it-works) · [Project structure](#project-structure) · [Get started](#get-started) · [Verify](#verify) · [Data and limitations](#data-and-limitations)

## What it does

AgroGuard AI helps people explore agriculture and water records in one place. Start on Home with a question or move to **Assistant** for a source-aware conversation, **Insights** to review dataset summaries or check a measurement, **Briefings** to save an HTML summary, or **Library** to revisit earlier guidance.

You can use the packaged sources or upload CSV and Excel files. Uploads are checked for supported format, size, columns, and data types. The app can report missing values, duplicates, and outliers; cleaning is an explicit step. Raw dataset rows are only shown in response to a records request and are capped in the preview.

## How it works

```mermaid
flowchart LR
    A["Choose a packaged source"] --> C["Review a source-aware summary"]
    B["Upload CSV or Excel"] --> D["Validate and inspect data quality"]
    D --> E["Clean when needed"]
    E --> F["Store uploaded records locally"]
    C --> G["Ask questions or explore insights"]
    F --> G
    G --> H["Save guidance or export a report"]
```

Packaged datasets are registered in [`datasets/dataset_manifest.csv`](datasets/dataset_manifest.csv). Uploads, saved settings, and analysis history use a local SQLite database. For general agriculture questions, the assistant can also look up public sources through Wikipedia and DuckDuckGo; those lookups require an internet connection.

## Project structure

| Path | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Streamlit entry point, page setup, navigation, and routing. |
| [`agroguard/product_ui.py`](agroguard/product_ui.py) | Home, Assistant, Insights, Briefings, Library, Account, and Help screens. |
| [`agroguard/data_io.py`](agroguard/data_io.py) and [`agroguard/data_catalog.py`](agroguard/data_catalog.py) | Upload validation and safe access to registered packaged CSV files. |
| [`agroguard/database.py`](agroguard/database.py) | SQLite storage for uploads, settings, analyses, recommendations, and reports. |
| [`agroguard/dashboard.py`](agroguard/dashboard.py) | Dashboard summaries derived from the packaged data. |
| [`agroguard/ml/`](agroguard/ml/) and [`agroguard/models.py`](agroguard/models.py) | Optional model and analysis utilities. |
| [`agroguard/recommendations.py`](agroguard/recommendations.py) and [`recommendation_engine/`](recommendation_engine/) | Rule-based screening and reference rules. |
| [`agroguard/reports.py`](agroguard/reports.py) | CSV and HTML report generation. |
| [`datasets/`](datasets/) | Dataset manifest, processed source files, and a separate demonstration template. |
| [`docs/`](docs/) | Architecture, database, and dataset notes. |
| [`tests/`](tests/) | Python `unittest` test suite. |

<details>
<summary>Technology</summary>

- Python 3.10 or newer
- Streamlit for the application interface
- Pandas and NumPy for data handling
- scikit-learn for model and clustering utilities
- SQLite for local persistence
- Plotly for visualizations

The interface and application services run together in the Streamlit app; there is no separate frontend build step.

</details>

## Get started

From the repository root, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the app:

```powershell
streamlit run app.py
```

Open the local address printed by Streamlit (usually `http://localhost:8501`).

## Verify

Run the test suite with:

```powershell
python -m unittest discover -s tests -v
```

The repository does not define a separate production build or deployment command.

## Data and limitations

The manifest describes packaged sources including Soil Health Card nutrient and issuance records, 2024–25 soil observations, Central Pollution Control Board surface-water samples from Bihar, and state/UT inland fish-production totals. These sources differ in geography, dates, and sampling context; they are not linked farm-to-pond records and should not be joined as if they were.

[`datasets/demonstration/agroguard_demonstration_template.csv`](datasets/demonstration/agroguard_demonstration_template.csv) is synthetic test data and must remain distinct from observed sources. Some fields—such as complete rainfall, fertilizer, fish density, water-chestnut yield, and linked farm/pond records—are not available in the packaged data.

Risk thresholds are screening assumptions, not universal regulatory or agronomic limits. Model utilities and What-If comparisons do not constitute scientific or field validation. SQLite and the local profile are intended for this prototype; the app does not provide sign-in or cloud account management.

For details, see the [architecture](docs/ARCHITECTURE.md), [dataset notes](docs/DATASETS.md), and [database notes](docs/DATABASE.md).
