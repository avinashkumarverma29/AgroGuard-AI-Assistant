from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from what_if import compare_measurement
from agroguard.assistant import answer_catalog_question, answer_dataset_question
from agroguard.data_io import read_upload, validate_dataframe
from agroguard.database import AgroDatabase
from agroguard.data_catalog import load_dataset_manifest, resolve_registered_csv
from agroguard.models import (
    feature_importance,
    run_kmeans,
    suitability_check,
    train_classification_models,
    train_regression_models,
)
from agroguard.preprocessing import (
    clean_dataframe,
    duplicate_report,
    identify_outliers,
    missing_value_report,
)
from agroguard.recommendations import generate_recommendations
from agroguard.reports import dataframe_csv_report, html_report
from agroguard.data_dictionary import (
    export_data_dictionary_csv,
    get_data_dictionary,
)
from agroguard.data_io import (
    describe_columns,
    identify_available_fields,
    read_multiple_uploads,
)
from agroguard.model_store import ModelStore
from agroguard.ml.yield_prediction import train_yield_models, predict_yield
from agroguard.ml.pond_risk import train_pond_risk_model
from agroguard.ml.soil_risk import train_soil_risk_model
from agroguard.ml.feature_importance import get_feature_importance
from agroguard.ml.clustering import cluster_records
from agroguard.dashboard import get_dashboard_summary, show_saved_result

SettingValue = TypeVar("SettingValue", str, int)


@st.cache_data(ttl="1h", max_entries=8, show_spinner="Loading selected data source...")
def _read_catalog_csv(
    path: str,
    skip_rows: int,
    row_limit: int | None,
    modified_at_ns: int,
) -> pd.DataFrame:
    return pd.read_csv(path, skiprows=skip_rows, nrows=row_limit)


def page_header(title: str, eyebrow: str) -> None:
    st.markdown(
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f'<h1 class="page-title">{title}</h1>',
        unsafe_allow_html=True,
    )


def _configured_setting(
    db: AgroDatabase,
    key: str,
    allowed_values: tuple[SettingValue, ...],
    default: SettingValue,
) -> SettingValue:
    value = db.get_setting(key, default)
    if type(value) is not type(default) or value not in allowed_values:
        raise ValueError(f"Stored setting {key!r} has an unsupported value.")
    return value


def _queue_ai_question(question_key: str, context: str, error_key: str) -> None:
    question = st.session_state.get(question_key, "")
    if not isinstance(question, str) or not question.strip():
        st.session_state[error_key] = "Enter a question for the AI Assistant."
        return
    st.session_state.pop(error_key, None)
    st.session_state["ai_assistant_pending_question"] = question.strip()
    st.session_state["ai_assistant_data_context"] = context
    st.session_state["nav_selection"] = "💬 AI Assistant"


def _render_ai_question(question_key: str, context: str, button_key: str) -> None:
    error_key = f"{button_key}_error"
    st.text_input(
        "Ask AI about this source",
        placeholder="For example: summarize the key columns and data quality",
        key=question_key,
    )
    st.button(
        "Ask AI",
        type="primary",
        key=button_key,
        on_click=_queue_ai_question,
        args=(question_key, context, error_key),
    )
    error = st.session_state.pop(error_key, None)
    if error:
        st.error(error)


def project_impact_page(root: Path) -> None:
    page_header("Project impact", "University research prototype")
    st.markdown(
        """
        <section class="project-hero">
          <div class="project-hero-tag">Data-driven analysis of soil and pond-water degradation</div>
          <div class="project-hero-layout">
            <div>
              <h2>Turn environmental records into better questions for the field</h2>
              <p>
                AGROGUARD AI explores soil-nutrient and water-quality observations
                alongside agricultural and aquaculture data. It helps users screen
                records, spot patterns worth checking, and prepare evidence for
                follow-up with farmers, laboratories, or extension professionals.
              </p>
            </div>
            <div class="project-hero-note">
              <strong>Decision support, not diagnosis</strong>
              <span>
                The prototype prioritizes review. Local sampling and qualified
                advice are still needed before changing farm or pond practices.
              </span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("How it can help in real-world work")
    benefits = [
        (
            "Prioritize follow-up",
            "Configured screening rules can flag measurements for rechecking, helping a team decide where a field visit or laboratory test may be most useful.",
        ),
        (
            "Make data easier to use",
            "Upload validation, missing-value checks, duplicate detection, and visual summaries reduce manual preparation before a researcher reviews records.",
        ),
        (
            "Keep decisions traceable",
            "Reports and recommendations retain their measurements, source context, and assumptions so users can review why a result was shown.",
        ),
    ]
    benefit_columns = st.columns(3)
    for column, (title, description) in zip(benefit_columns, benefits):
        with column:
            st.markdown(
                f'<article class="feature-card"><h3>{title}</h3>'
                f'<p>{description}</p></article>',
                unsafe_allow_html=True,
            )

    st.subheader("A practical workflow")
    workflow = [
        ("1", "Collect", "Use packaged public observations or upload a local CSV/Excel field dataset."),
        ("2", "Check", "Review columns, units, missing values, duplicates, and source classification."),
        ("3", "Screen", "Explore patterns and configured risk indicators; inspect the assumptions and references."),
        ("4", "Follow up", "Confirm concerning measurements locally, discuss them with a qualified advisor, and export a reviewable report."),
    ]
    workflow_columns = st.columns(4)
    for column, (number, title, description) in zip(workflow_columns, workflow):
        with column:
            st.markdown(
                f'<article class="impact-step"><span class="impact-step-number">'
                f'{number}</span><strong>{title}</strong><p>{description}</p></article>',
                unsafe_allow_html=True,
            )

    st.subheader("Evidence currently available")
    manifest_path = root / "datasets" / "dataset_manifest.csv"
    if not manifest_path.exists():
        st.error("The dataset manifest is missing; provenance cannot be displayed.")
    else:
        try:
            manifest = pd.read_csv(manifest_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            st.error("The dataset manifest could not be read.")
            st.caption(str(exc))
        else:
            required_columns = {"domain", "data_type", "source", "notes"}
            missing_columns = required_columns.difference(manifest.columns)
            if missing_columns:
                st.error(
                    "The dataset manifest is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )
            else:
                observed = manifest[
                    manifest["data_type"].astype(str).str.lower() == "observed"
                ]
                source_metrics = st.columns(3)
                source_metrics[0].metric("Registered observed datasets", len(observed))
                source_metrics[1].metric(
                    "Data domains represented",
                    observed["domain"].nunique(),
                )
                source_metrics[2].metric("Linked farm-to-pond records", "Unavailable")
                display_columns = ["domain", "source"]
                for column in ["geographic_scope", "time_coverage", "notes"]:
                    if column in observed.columns:
                        display_columns.append(column)
                st.dataframe(
                    observed[display_columns],
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "These datasets have different geographic and time coverage. "
                    "They are not automatically joined into farm-level records."
                )

    st.subheader("Research safeguards and current limits")
    safeguard_left, safeguard_right = st.columns(2)
    with safeguard_left:
        st.markdown(
            """
            - **Association is not causation.** Observational patterns cannot prove that a particular input caused a water or soil change.
            - **Thresholds are screening assumptions.** Check the configured source and local standards before acting.
            - **Models need fit-for-purpose data.** Training and evaluation require sufficient, relevant records and a valid target.
            """
        )
    with safeguard_right:
        st.warning(
            "The packaged sources do not provide a complete linked farm–pond "
            "dataset or all requested fertilizer, rainfall, fish-density, and "
            "water-chestnut measurements. No verified yield prediction or measured "
            "environmental impact is claimed."
        )
    st.info(
        "Potential benefits are presented as intended uses, not measured outcomes. "
        "A future field study should test usability, data quality, and whether "
        "screening improves follow-up decisions."
    )


def metric_card(label: str, value: str, color: str = "#238454") -> None:
    st.markdown(
        f'<div class="metric-card"><span>{label}</span>'
        f'<strong style="color:{color}">{value}</strong></div>',
        unsafe_allow_html=True,
    )


def load_saved_upload(db: AgroDatabase, widget_key: str) -> pd.DataFrame | None:
    uploads = db.list_uploads()
    if uploads.empty:
        return None
    selected = st.selectbox(
        "Saved upload",
        uploads["id"].tolist(),
        key=widget_key,
        format_func=lambda upload_id: (
            f"{uploads.loc[uploads['id'] == upload_id, 'name'].iloc[0]} "
            f"(ID {upload_id})"
        ),
    )
    return db.load_upload(int(selected))


def upload_management_page(db: AgroDatabase, show_header: bool = True) -> None:
    if show_header:
        page_header("Data upload and management", "Validated dataset workspace")
    st.subheader("Available and demonstration datasets")
    data_left, data_right = st.columns(2)
    with data_left:
        st.info(
            "Available observed datasets are listed in the repository manifest. "
            "Fertilizer, rainfall, fish density, water-chestnut yield and linked "
            "farm/pond identifiers are not complete in the accessible supplied files."
        )
    with data_right:
        st.warning(
            "The supplied demonstration CSV is for testing only. "
            "It must not be treated as research or field-observed data."
        )

    demonstration_path = (
        Path(__file__).resolve().parents[1]
        / "datasets"
        / "demonstration"
        / "agroguard_demonstration_template.csv"
    )
    if demonstration_path.exists():
        st.download_button(
            "Download clearly-labelled demonstration template",
            demonstration_path.read_bytes(),
            "DEMONSTRATION_agroguard_template.csv",
            "text/csv",
        )

    with st.expander("Supported data fields"):
        st.dataframe(get_data_dictionary(), use_container_width=True)
        st.download_button(
            "Download data dictionary",
            export_data_dictionary_csv(),
            "agroguard_data_dictionary.csv",
            "text/csv",
        )
    uploaded_files = st.file_uploader(
        "Upload one or multiple CSV/Excel datasets",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
    )
    domain_options = [
        "Soil", "Pond-Water", "Fertilizer/Chemical", "Fish/Water-Chestnut", "Mixed"
    ]
    default_domain = str(
        _configured_setting(
            db,
            "default_dataset_domain",
            tuple(domain_options),
            "Soil",
        )
    )
    domain = st.selectbox(
        "Dataset domain",
        domain_options,
        index=domain_options.index(default_domain),
        key="upload_dataset_domain",
    )
    source_type = st.selectbox(
        "Source classification",
        ["Observed / uploaded", "Demonstration", "Unverified"],
    )

    if uploaded_files:
        loaded_files = read_multiple_uploads(uploaded_files)
        for file_index, loaded in enumerate(loaded_files):
            st.subheader(loaded["name"])
            if loaded["error"]:
                st.error(f"Could not read {loaded['name']}: {loaded['error']}")
                continue
            df = loaded["data"]
            validation = validate_dataframe(df)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", validation["rows"])
            c2.metric("Columns", validation["columns"])
            c3.metric("Missing cells", validation["missing_cells"])
            c4.metric("Duplicates", validation["duplicate_rows"])
            if validation["issues"]:
                for issue in validation["issues"]:
                    st.error(issue)
            else:
                st.success("The file passed the basic upload validation.")

            st.caption(
                "Column names, sample rows, and detailed quality reports stay hidden "
                "here. Save the dataset, then ask the AI Assistant for the details you need."
            )

            st.subheader("Outlier screening")
            outlier_method = st.selectbox(
                "Outlier method",
                ["iqr", "zscore"],
                key=f"upload_outlier_method_{file_index}",
            )
            numeric_columns = df.select_dtypes(include="number").columns.tolist()
            if numeric_columns:
                outlier_columns = st.multiselect(
                    "Outlier columns",
                    numeric_columns,
                    default=numeric_columns[: min(3, len(numeric_columns))],
                    key=f"upload_outlier_columns_{file_index}",
                )
                if outlier_columns:
                    outliers, _ = identify_outliers(
                        df,
                        outlier_columns,
                        outlier_method,
                    )
                    st.metric("Rows flagged", len(outliers))
                    st.caption("Outlier detail is withheld from this upload screen.")

            st.subheader("Preprocessing")
            remove_duplicates = st.checkbox(
                "Remove duplicate rows",
                value=True,
                key=f"remove_duplicates_{file_index}",
            )
            numeric_method = st.selectbox(
                "Numeric missing-value method",
                ["median", "mean", "zero"],
                key=f"numeric_method_{file_index}",
            )
            categorical_method = st.selectbox(
                "Categorical missing-value method",
                ["mode", "unknown"],
                key=f"categorical_method_{file_index}",
            )
            if st.button(
                f"Clean and save: {loaded['name']}",
                type="primary",
                key=f"save_upload_{file_index}",
            ):
                cleaned, report = clean_dataframe(
                    df,
                    remove_duplicates=remove_duplicates,
                    numeric_imputation=numeric_method,
                    categorical_imputation=categorical_method,
                )
                upload_id = db.save_upload(
                    loaded["name"],
                    domain,
                    source_type,
                    cleaned,
                )
                st.success(
                    f"Saved {len(cleaned):,} cleaned records as upload #{upload_id}. "
                    f"Removed {report['duplicates_removed']} duplicate rows."
                )

    st.subheader("Saved uploads")
    uploads = db.list_uploads()
    if uploads.empty:
        st.info("No datasets have been saved in SQLite yet.")
    else:
        upload_id = st.selectbox(
            "Choose a saved dataset",
            uploads["id"].astype(int).tolist(),
            key="saved_upload_for_ai",
            format_func=lambda selected_id: (
                f"{uploads.loc[uploads['id'] == selected_id, 'name'].iloc[0]} "
                f"(ID {selected_id})"
            ),
        )
        selected_upload = uploads.loc[uploads["id"] == upload_id].iloc[0]
        context = (
            f"UPLOAD · {selected_upload['source_type']} · "
            f"{selected_upload['name']} (ID {upload_id})"
        )
        _render_ai_question(
            "saved_upload_ai_question",
            context,
            "ask_ai_about_saved_upload",
        )


def _legacy_integrated_data_page(root: Path, db: AgroDatabase, show_header: bool = True) -> None:
    if show_header:
        page_header("Integrated data workspace", "Source-aware India evidence catalog")
    preview_rows = int(
        _configured_setting(
            db,
            "dataset_preview_rows",
            (25, 50, 100, 250),
            100,
        )
    )
    st.info(
        "This workspace brings the application's observed datasets, test template, "
        "and saved uploads into one catalog. Each source remains identifiable; "
        "unmatched records are not joined."
    )
    st.warning(
        "The packaged sources do not share verified farm_id, pond_id, and date "
        "keys. Their geography and time periods differ, so a row-by-row combined "
        "dataset would be misleading."
    )

    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error("The registered dataset catalog could not be loaded.")
        st.caption(str(exc))
        return

    catalog_rows = []
    sources: dict[str, dict[str, object]] = {}
    observed_available = 0
    for row in manifest.to_dict(orient="records"):
        relative_path = str(row["relative_path"])
        try:
            source_path = resolve_registered_csv(root, relative_path)
            raw_skip_rows = row.get("header_rows_to_skip", 0)
            skip_rows = 0 if pd.isna(raw_skip_rows) else int(raw_skip_rows)
            if skip_rows < 0:
                raise ValueError("Header rows to skip cannot be negative.")
            size_bytes = source_path.stat().st_size
        except (OSError, TypeError, ValueError) as exc:
            catalog_rows.append({
                "Dataset": Path(relative_path).name,
                "Classification": str(row["data_type"]),
                "Domain": str(row["domain"]),
                "Source": str(row["source"]),
                "Geographic scope": str(row.get("geographic_scope", "Unspecified")),
                "Time coverage": str(row.get("time_coverage", "Unspecified")),
                "Notes": str(row["notes"]),
                "Availability": f"Unavailable: {exc}",
            })
            continue

        classification = str(row["data_type"]).strip()
        if classification.lower() == "observed":
            observed_available += 1
        source_key = f"packaged:{relative_path}"
        label = (
            f"{classification.upper()} · {row['domain']} · "
            f"{source_path.name} — {row['source']}"
        )
        sources[label] = {
            "kind": "packaged",
            "key": source_key,
            "path": source_path,
            "skip_rows": skip_rows,
            "size_bytes": size_bytes,
            "source": str(row["source"]),
            "domain": str(row["domain"]),
            "classification": classification,
            "geographic_scope": str(row.get("geographic_scope", "Unspecified")),
            "time_coverage": str(row.get("time_coverage", "Unspecified")),
            "notes": str(row["notes"]),
        }
        catalog_rows.append({
            "Dataset": source_path.name,
            "Classification": classification,
            "Domain": str(row["domain"]),
            "Source": str(row["source"]),
            "Geographic scope": str(row.get("geographic_scope", "Unspecified")),
            "Time coverage": str(row.get("time_coverage", "Unspecified")),
            "Notes": str(row["notes"]),
            "Availability": f"Available ({size_bytes / (1024 * 1024):.1f} MB)",
        })

    uploads = db.list_uploads()
    demonstration_path = (
        Path(root) / "datasets" / "demonstration" / "agroguard_demonstration_template.csv"
    )
    demo_available = demonstration_path.is_file()
    source_metrics = st.columns(3)
    source_metrics[0].metric("Available observed sources", observed_available)
    source_metrics[1].metric("Saved user uploads", len(uploads))
    source_metrics[2].metric(
        "Separate test template",
        "Available" if demo_available else "Not found",
    )

    st.subheader("Packaged source registry")
    if catalog_rows:
        st.dataframe(pd.DataFrame(catalog_rows), hide_index=True, use_container_width=True)
    else:
        st.info("No packaged datasets are registered.")

    if not uploads.empty:
        st.subheader("User-uploaded datasets")
        st.dataframe(
            uploads[["id", "name", "domain", "source_type", "rows", "created_at"]],
            hide_index=True,
            use_container_width=True,
        )
        for upload in uploads.to_dict(orient="records"):
            label = (
                f"UPLOAD · {upload['source_type']} · {upload['name']} "
                f"(ID {upload['id']})"
            )
            sources[label] = {
                "kind": "upload",
                "key": f"upload:{upload['id']}",
                "upload_id": int(upload["id"]),
                "source": f"User upload: {upload['name']}",
                "domain": str(upload["domain"]),
                "classification": str(upload["source_type"]),
                "geographic_scope": "As supplied",
                "time_coverage": "As supplied",
                "notes": "User-provided dataset saved in the local application database.",
            }

    if demo_available:
        demo_size = demonstration_path.stat().st_size
        demo_label = f"DEMONSTRATION · {demonstration_path.name} (test data only)"
        sources[demo_label] = {
            "kind": "demonstration",
            "key": "demonstration:template",
            "path": demonstration_path,
            "skip_rows": 0,
            "size_bytes": demo_size,
            "source": "Clearly labelled demonstration template",
            "domain": "Mixed",
            "classification": "Demonstration",
            "geographic_scope": "Synthetic template",
            "time_coverage": "Template example",
            "notes": "For software testing only; not observed or research data.",
        }

    if not sources:
        st.warning("No packaged, uploaded, or demonstration datasets are available to inspect.")
        return

    st.subheader("Inspect one source at a time")
    selected_label = st.selectbox(
        "Choose a dataset",
        list(sources),
        key="integrated_source_selection",
    )
    source = sources[selected_label]
    source_kind = str(source["kind"])
    preview_limit = None
    if source_kind == "upload":
        df = db.load_upload_preview(int(source["upload_id"]), limit=5000)
        inspection_scope = "First 5,000 saved uploaded rows at most"
    else:
        source_path = Path(source["path"])
        size_bytes = int(source["size_bytes"])
        if size_bytes > 50 * 1024 * 1024:
            preview_limit = 5000
        try:
            df = _read_catalog_csv(
                str(source_path),
                int(source["skip_rows"]),
                preview_limit,
                source_path.stat().st_mtime_ns,
            )
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read the selected source: {exc}")
            return
        inspection_scope = (
            f"First {preview_limit:,} rows only; large-file preview"
            if preview_limit is not None
            else "Complete packaged file"
        )

    st.caption(
        f"Classification: {source['classification']} · Domain: {source['domain']} · "
        f"Geography: {source['geographic_scope']} · Period: {source['time_coverage']}"
    )
    st.write(f"**Source:** {source['source']}")
    st.write(f"**Inspection scope:** {inspection_scope}")
    st.caption(str(source["notes"]))
    if str(source["classification"]).lower() == "demonstration":
        st.warning("This is test-only demonstration data. Do not report it as observed evidence.")

    validation = validate_dataframe(df)
    quality_metrics = st.columns(4)
    quality_metrics[0].metric("Rows inspected", validation["rows"])
    quality_metrics[1].metric("Columns", validation["columns"])
    quality_metrics[2].metric("Missing cells inspected", validation["missing_cells"])
    quality_metrics[3].metric("Duplicate rows inspected", validation["duplicate_rows"])

    location_columns = [
        column
        for column in df.columns
        if any(
            name in str(column).lower()
            for name in ("state", "district", "block", "village", "station")
        )
        and df[column].nunique(dropna=True) <= 100
    ]
    filtered_df = df
    widget_suffix = str(source["key"]).replace(":", "_").replace("/", "_").replace("\\", "_")
    if location_columns:
        location_column = st.selectbox(
            "Optional location filter",
            ["No filter"] + location_columns,
            key=f"integrated_location_column_{widget_suffix}",
        )
        if location_column != "No filter":
            location_values = sorted(df[location_column].dropna().astype(str).unique())
            selected_location = st.selectbox(
                f"Select {location_column}",
                ["All values"] + location_values,
                key=f"integrated_location_value_{widget_suffix}",
            )
            if selected_location != "All values":
                filtered_df = df[
                    df[location_column].astype(str) == selected_location
                ].copy()

    st.subheader("Dataset preview")
    st.dataframe(filtered_df.head(preview_rows), hide_index=True, use_container_width=True)
    st.subheader("Detected columns")
    st.dataframe(describe_columns(df), hide_index=True, use_container_width=True)
    st.download_button(
        "Download inspected rows",
        dataframe_csv_report(filtered_df, "integrated_source_preview"),
        "agroguard_inspected_source.csv",
        "text/csv",
    )

    numeric_columns = [
        column
        for column in df.select_dtypes(include="number").columns
        if "sl__no" not in str(column).lower()
    ]
    if numeric_columns:
        selected_numeric = st.selectbox(
            "Explore a numeric field",
            numeric_columns,
            key=f"integrated_numeric_column_{widget_suffix}",
        )
        chart = px.histogram(
            filtered_df,
            x=selected_numeric,
            nbins=25,
            title=f"Distribution of {selected_numeric}",
            color_discrete_sequence=["#238454"],
        )
        st.plotly_chart(chart, use_container_width=True)
    else:
        st.info("This source has no numeric fields suitable for a distribution chart.")

    st.subheader("How to combine these records safely")
    st.info(
        "Compare sources only after confirming matching geography, time period, "
        "units, and sampling context. No source-to-source row join is performed "
        "here. Add validated farm_id, pond_id, and date fields in a linked field "
        "dataset before attempting farm-level analysis."
    )


def source_catalog_page(root: Path, db: AgroDatabase) -> None:
    st.info(
        "Dataset records, values, and charts are hidden on this page. Choose a "
        "source and ask the AI Assistant for the details you need."
    )
    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error("The dataset catalog could not be loaded.")
        st.caption(str(exc))
        return

    sources: dict[str, dict[str, str]] = {
        "Dashboard catalog": {
            "assistant_context": "Dashboard catalog",
            "source": "All registered sources",
            "classification": "Catalog",
            "domain": "All",
            "geographic_scope": "Multiple",
            "time_coverage": "Multiple",
            "notes": "Source-grounded overview; datasets are not joined.",
        }
    }
    unavailable_sources = 0
    for row in manifest.to_dict(orient="records"):
        try:
            path = resolve_registered_csv(root, str(row["relative_path"]))
        except (OSError, TypeError, ValueError):
            unavailable_sources += 1
            continue
        classification = str(row["data_type"]).strip()
        context = f"{classification.upper()} · {row['domain']} · {path.name}"
        sources[context] = {
            "assistant_context": context,
            "source": str(row["source"]),
            "classification": classification,
            "domain": str(row["domain"]),
            "geographic_scope": str(row.get("geographic_scope", "Unspecified")),
            "time_coverage": str(row.get("time_coverage", "Unspecified")),
            "notes": str(row["notes"]),
        }

    uploads = db.list_uploads()
    for upload in uploads.to_dict(orient="records"):
        context = (
            f"UPLOAD · {upload['source_type']} · {upload['name']} "
            f"(ID {upload['id']})"
        )
        sources[context] = {
            "assistant_context": context,
            "source": f"User upload: {upload['name']}",
            "classification": str(upload["source_type"]),
            "domain": str(upload["domain"]),
            "geographic_scope": "As supplied",
            "time_coverage": "As supplied",
            "notes": "User-provided data saved in the local application database.",
        }

    demo_path = (
        Path(root) / "datasets" / "demonstration" / "agroguard_demonstration_template.csv"
    )
    if demo_path.is_file():
        demo_context = f"DEMONSTRATION · {demo_path.name} (test data only)"
        sources[demo_context] = {
            "assistant_context": demo_context,
            "source": "Clearly labelled demonstration template",
            "classification": "Demonstration",
            "domain": "Mixed",
            "geographic_scope": "Synthetic template",
            "time_coverage": "Template example",
            "notes": "For software testing only; not observed research data.",
        }

    if unavailable_sources:
        st.warning(
            f"{unavailable_sources} registered source(s) are unavailable and cannot "
            "be selected."
        )
    selected_label = st.selectbox(
        "Select a source for an AI question",
        list(sources),
        key="dataset_explorer_source",
    )
    selected = sources[selected_label]
    st.caption(
        f"Classification: {selected['classification']} · Domain: {selected['domain']} · "
        f"Geography: {selected['geographic_scope']} · Period: {selected['time_coverage']}"
    )
    st.write(f"**Source:** {selected['source']}")
    st.caption(selected["notes"])
    if selected["classification"].lower() == "demonstration":
        st.warning("Demonstration data is for software testing, not research evidence.")
    _render_ai_question(
        "dataset_explorer_ai_question",
        selected["assistant_context"],
        "ask_ai_from_dataset_explorer",
    )


def integrated_data_page(root: Path, db: AgroDatabase, show_header: bool = True) -> None:
    if show_header:
        page_header("Integrated data workspace", "Ask the AI Assistant about registered sources")
    source_catalog_page(root, db)


def dataset_explorer_page(root: Path, db: AgroDatabase) -> None:
    page_header("Dataset Explorer", "Browse, upload, and analyze agricultural data")
    task = st.radio(
        "Dataset task",
        ["Browse source catalog", "Upload and analyze"],
        horizontal=True,
        key="dataset_explorer_task",
    )
    if task == "Browse source catalog":
        source_catalog_page(root, db)
    else:
        upload_management_page(db, show_header=False)


def data_visualization_page(root: Path, db: AgroDatabase) -> None:
    page_header("Data Visualization", "Ask for a source-grounded visual summary")
    st.caption(
        "Dataset values and charts are not rendered directly here. Choose a source "
        "and ask the AI Assistant for the specific summary or comparison you need."
    )
    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error("The dataset catalog could not be loaded.")
        st.caption(str(exc))
        return

    sources: dict[str, str] = {"Dashboard catalog": "Dashboard catalog"}
    unavailable_sources = 0
    for row in manifest.to_dict(orient="records"):
        relative_path = str(row["relative_path"])
        try:
            path = resolve_registered_csv(root, relative_path)
            raw_skip_rows = row.get("header_rows_to_skip", 0)
            skip_rows = 0 if pd.isna(raw_skip_rows) else int(raw_skip_rows)
            if skip_rows < 0:
                raise ValueError("Header rows to skip cannot be negative.")
        except (OSError, TypeError, ValueError):
            unavailable_sources += 1
            continue
        source_label = (
            f"{str(row['data_type']).strip().upper()} · {row['domain']} · {path.name}"
        )
        sources[source_label] = source_label

    uploads = db.list_uploads()
    for upload in uploads.to_dict(orient="records"):
        source_label = (
            f"UPLOAD · {upload['source_type']} · {upload['name']} "
            f"(ID {upload['id']})"
        )
        sources[source_label] = source_label

    demo_path = (
        Path(root) / "datasets" / "demonstration" / "agroguard_demonstration_template.csv"
    )
    if demo_path.is_file():
        demo_label = f"DEMONSTRATION · {demo_path.name} (test data only)"
        sources[demo_label] = demo_label

    if unavailable_sources:
        st.warning(
            f"{unavailable_sources} registered source(s) are unavailable and were "
            "excluded from the source selector."
        )
    if not sources:
        st.info("No packaged or uploaded sources are available.")
        return

    selected_label = st.selectbox(
        "Choose an AI data context",
        list(sources),
        key="visualization_source",
    )
    _render_ai_question(
        "visualization_ai_question",
        sources[selected_label],
        "ask_ai_from_visualization",
    )


def ai_assistant_page(root: Path, db: AgroDatabase) -> None:
    page_header("AGROGUARD AI assistant", "Local, source-grounded data help")
    st.info(
        "This built-in assistant uses transparent local question routing and "
        "calculations; it does not send your data to an external AI service."
    )
    with st.expander("What it can answer and how data is shown"):
        st.markdown(
            "- Ask about available sources, a selected dataset's columns, simple "
            "numeric summaries, missing values, or duplicate rows.\n"
            "- Raw records stay hidden unless you explicitly request rows or records. "
            "Displayed rows and downloads are capped to the currently loaded preview.\n"
            "- Predictions and recommendations are not invented here. Use the "
            "dedicated analysis pages and validate results before relying on them."
        )

    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        st.error("The dataset catalog could not be loaded.")
        st.caption(str(exc))
        return

    uploads = db.list_uploads()
    demo_path = (
        Path(root) / "datasets" / "demonstration" / "agroguard_demonstration_template.csv"
    )
    sources: dict[str, dict[str, object]] = {
        "Dashboard catalog": {"kind": "catalog"}
    }

    for row in manifest.to_dict(orient="records"):
        relative_path = str(row["relative_path"])
        try:
            path = resolve_registered_csv(root, relative_path)
            raw_skip_rows = row.get("header_rows_to_skip", 0)
            skip_rows = 0 if pd.isna(raw_skip_rows) else int(raw_skip_rows)
            if skip_rows < 0:
                continue
        except (OSError, TypeError, ValueError):
            continue
        classification = str(row["data_type"]).strip()
        label = f"{classification.upper()} · {row['domain']} · {path.name}"
        sources[label] = {
            "kind": "packaged",
            "path": path,
            "skip_rows": skip_rows,
            "source": str(row["source"]),
            "classification": classification,
            "notes": str(row["notes"]),
        }

    for upload in uploads.to_dict(orient="records"):
        label = (
            f"UPLOAD · {upload['source_type']} · {upload['name']} "
            f"(ID {upload['id']})"
        )
        sources[label] = {
            "kind": "upload",
            "upload_id": int(upload["id"]),
            "total_rows": int(upload["rows"]),
            "source": str(upload["name"]),
            "classification": str(upload["source_type"]),
            "notes": "User-provided data saved in the local application database.",
        }

    if demo_path.is_file():
        sources[f"DEMONSTRATION · {demo_path.name} (test data only)"] = {
            "kind": "demonstration",
            "path": demo_path,
            "skip_rows": 0,
            "source": "Demonstration template",
            "classification": "Demonstration",
            "notes": "Synthetic test data; not observed research evidence.",
        }

    selection_column, clear_column = st.columns([4, 1])
    with selection_column:
        selected_label = st.selectbox(
            "Data context",
            list(sources),
            key="ai_assistant_data_context",
        )
    with clear_column:
        st.write("")
        if st.button("Clear chat", key="ai_assistant_clear"):
            st.session_state["ai_assistant_messages"] = []
            st.rerun()

    history_key = "ai_assistant_messages"
    if history_key not in st.session_state:
        st.session_state[history_key] = []
    messages = st.session_state[history_key]
    pending_question = st.session_state.pop("ai_assistant_pending_question", None)

    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("records") is not None:
                with st.expander("Requested records", expanded=True):
                    st.table(message["records"])
                    st.download_button(
                        "Download currently loaded rows",
                        dataframe_csv_report(message["download_frame"], "assistant_rows"),
                        "agroguard_assistant_rows.csv",
                        "text/csv",
                        key=f"ai_assistant_download_{index}",
                    )

    question = st.chat_input(
        "Ask about sources, columns, summaries, or data quality..."
    )
    question = question or pending_question
    if not question:
        return

    messages.append({"role": "user", "content": question})
    selected_source = sources[selected_label]
    records = None
    download_frame = None

    if selected_source["kind"] == "catalog":
        overview_terms = (
            "dashboard",
            "overview",
            "overall",
            "health",
            "village",
            "monitoring station",
            "water screening",
            "card total",
            "risk",
            "soil",
            "pond",
            "water",
        )
        overview_metrics = (
            get_dashboard_summary(root)
            if any(term in question.lower() for term in overview_terms)
            else None
        )
        answer = answer_catalog_question(
            question,
            manifest,
            uploads,
            demo_path.is_file(),
            overview_metrics,
        )
    else:
        record_limit = int(
            _configured_setting(
                db,
                "dataset_preview_rows",
                (25, 50, 100, 250),
                100,
            )
        )
        try:
            if selected_source["kind"] == "upload":
                frame = db.load_upload_preview(int(selected_source["upload_id"]))
                sampled = int(selected_source["total_rows"]) > len(frame)
            else:
                source_path = Path(selected_source["path"])
                frame = _read_catalog_csv(
                    str(source_path),
                    int(selected_source["skip_rows"]),
                    5001,
                    source_path.stat().st_mtime_ns,
                )
                sampled = len(frame) > 5000
                if sampled:
                    frame = frame.head(5000).copy()
            answer, records = answer_dataset_question(
                question,
                frame,
                str(selected_source["source"]),
                str(selected_source["classification"]),
                str(selected_source["notes"]),
                sampled,
                record_limit=record_limit,
            )
            if records is not None:
                download_frame = records.copy()
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
            answer = f"I could not read this source: {exc}"

    messages.append({
        "role": "assistant",
        "content": answer,
        "records": records,
        "download_frame": download_frame,
    })
    if len(messages) > 20:
        del messages[:-20]
    st.rerun()


def ml_page(db: AgroDatabase) -> None:
    page_header("AI Predictions", "Supervised and unsupervised models")
    model_store = ModelStore(Path(__file__).resolve().parents[1] / "models")
    st.info(
        "Models are only trained from a user-selected column. "
        "No real-world accuracy or prediction is claimed without sufficient, validated data."
    )

    tab_regression, tab_classification, tab_clustering, tab_importance = st.tabs(
        ["Yield prediction", "Soil / pond risk", "Farm / pond clustering", "Feature importance"]
    )

    with tab_regression:
        df = load_saved_upload(db, "ml_saved_upload_regression")
        if df is None:
            st.info("Save an upload in Data Upload and Management before training.")
        else:
            target = st.selectbox("Regression target", df.columns.tolist(), key="reg_target")
            check = suitability_check(df, target, "regression")
            st.caption(check["reason"])
            numeric_target = pd.to_numeric(df[target], errors="coerce")
            if not numeric_target.dropna().shape[0]:
                st.error("The selected target contains no numeric values.")
            elif st.button("Compare regression models", type="primary"):
                frame = df.copy()
                frame[target] = numeric_target
                try:
                    yield_result = train_yield_models(
                        frame,
                        target,
                        model_store=model_store,
                    )
                    db.save_analysis(
                        "regression",
                        target,
                        yield_result["results"],
                    )
                    rows = [
                        {"Model": name, **metrics}
                        for name, metrics in yield_result["results"].items()
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    cv_rows = []
                    for name, metrics in yield_result["results"].items():
                        cv_rows.append({
                            "Model": name,
                            "CV MAE": metrics["CV MAE"],
                            "CV RMSE": metrics["CV RMSE"],
                            "CV R2": metrics["CV R2"],
                        })
                    st.subheader("Cross-validation")
                    st.dataframe(pd.DataFrame(cv_rows), use_container_width=True)
                    st.success(
                        f"Best held-out RMSE: {yield_result['best_model']} "
                        f"({yield_result['results'][yield_result['best_model']]['RMSE']:.4f}). "
                        "This is a data-fit measure, not a field accuracy guarantee."
                    )
                    st.caption(
                        "Features used: " + ", ".join(yield_result["features"])
                        + ". Never interpret model association as causation."
                    )
                except Exception as exc:
                    st.error(str(exc))

    with tab_classification:
        df = load_saved_upload(db, "ml_saved_upload_classification")
        if df is None:
            st.info("Save an upload in Data Upload and Management before training.")
        else:
            risk_type = st.radio(
                "Risk model",
                ["Soil risk", "Pond-water risk"],
                horizontal=True,
                key="risk_model_type",
            )
            if risk_type == "Soil risk":
                if st.button("Train soil risk classifier", type="primary"):
                    try:
                        result = train_soil_risk_model(df, model_store=model_store)
                        db.save_analysis("soil_risk", "soil_risk", result["metrics"])
                        rows = [
                            {"Model": name, **{
                                key: value for key, value in metrics.items()
                                if key not in {"Confusion Matrix", "Labels"}
                            }}
                            for name, metrics in result["results"].items()
                        ]
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                        st.success(f"Best cross-validated model: {result['best_model']}")
                        for name, metrics in result["results"].items():
                            with st.expander(f"{name} confusion matrix"):
                                cm = pd.DataFrame(
                                    metrics["Confusion Matrix"],
                                    index=[f"Actual {label}" for label in metrics["Labels"]],
                                    columns=[f"Predicted {label}" for label in metrics["Labels"]],
                                )
                                st.dataframe(cm, use_container_width=True)
                        st.caption("Soil risk labels are derived only from configured pH screening limits.")
                    except Exception as exc:
                        st.error(str(exc))
            else:
                if st.button("Train pond-water risk classifier", type="primary"):
                    try:
                        result = train_pond_risk_model(df, model_store=model_store)
                        db.save_analysis("pond_risk", "pond_risk", result["metrics"])
                        rows = [
                            {"Model": name, **{
                                key: value for key, value in metrics.items()
                                if key not in {"Confusion Matrix", "Labels"}
                            }}
                            for name, metrics in result["results"].items()
                        ]
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                        st.success(f"Best cross-validated model: {result['best_model']}")
                        for name, metrics in result["results"].items():
                            with st.expander(f"{name} confusion matrix"):
                                cm = pd.DataFrame(
                                    metrics["Confusion Matrix"],
                                    index=[f"Actual {label}" for label in metrics["Labels"]],
                                    columns=[f"Predicted {label}" for label in metrics["Labels"]],
                                )
                                st.dataframe(cm, use_container_width=True)
                        st.caption("Pond risk labels use configured pH and dissolved-oxygen assumptions.")
                    except Exception as exc:
                        st.error(str(exc))

    with tab_clustering:
        df = load_saved_upload(db, "ml_saved_upload_clustering")
        if df is None:
            st.info("Save an upload in Data Upload and Management before clustering.")
        else:
            numeric = df.select_dtypes(include="number").columns.tolist()
            if len(numeric) < 2:
                st.warning("K-Means requires at least two numeric columns.")
            else:
                features = st.multiselect(
                    "Clustering features",
                    numeric,
                    default=numeric[: min(3, len(numeric))],
                )
                clusters = st.slider("Cluster count", 2, 10, 3)
                if st.button("Run K-Means", type="primary") and len(features) >= 2:
                    try:
                        cluster_result = cluster_records(
                            df,
                            features,
                            clusters,
                            model_store=model_store,
                        )
                        clustered = cluster_result["clustered"]
                        db.save_analysis(
                            "kmeans",
                            None,
                            {
                                "Silhouette Score": cluster_result["Silhouette Score"],
                                "Inertia": cluster_result["Inertia"],
                            },
                        )
                        m1, m2 = st.columns(2)
                        m1.metric("Silhouette score", cluster_result["Silhouette Score"])
                        m2.metric("Inertia", cluster_result["Inertia"])
                        st.caption(
                            "Cluster membership is descriptive. It does not establish "
                            "similar environmental causes or quality status."
                        )
                        distribution = pd.DataFrame({
                            "Cluster": list(cluster_result["Distribution"].keys()),
                            "Records": list(cluster_result["Distribution"].values()),
                        })
                        st.subheader("Cluster distribution")
                        dist_fig = px.bar(
                            distribution,
                            x="Cluster",
                            y="Records",
                            color="Cluster",
                            title="Rows by cluster",
                        )
                        st.plotly_chart(dist_fig, use_container_width=True)

                        st.subheader("Cluster characteristics")
                        characteristic_rows = [
                            {"Cluster": cluster, **characteristics}
                            for cluster, characteristics in cluster_result["Characteristics"].items()
                        ]
                        st.dataframe(
                            pd.DataFrame(characteristic_rows),
                            use_container_width=True,
                        )
                        st.caption(
                            "Row-level cluster assignments and measurement plots are "
                            "available only through a specific AI Assistant request."
                        )
                    except Exception as exc:
                        st.error(str(exc))

    with tab_importance:
        df = load_saved_upload(db, "ml_saved_upload_importance")
        if df is None:
            st.info("Save an upload in Data Upload and Management before analyzing feature importance.")
        else:
            numeric = df.select_dtypes(include="number").columns.tolist()
            if len(numeric) < 2:
                st.warning("Feature importance requires at least one numeric feature and target.")
            else:
                target = st.selectbox(
                    "Importance target",
                    numeric,
                    key="importance_target",
                )
                features = [
                    column for column in numeric
                    if column != target
                ]
                if st.button("Analyze feature importance", type="primary"):
                    try:
                        yield_result = train_yield_models(
                            df,
                            target,
                            model_store=model_store,
                        )
                        loaded = model_store.load("yield_prediction")
                        importance = None
                        if loaded:
                            estimator, metadata = loaded
                            importance = get_feature_importance(
                                estimator,
                                metadata["features"],
                            )
                        if importance is None:
                            st.info(
                                "Interactive feature importance is unavailable for this "
                                "selected model. Tree-based models provide feature_importances_; "
                                "linear coefficients are also available through coefficient magnitude."
                            )
                        else:
                            fig = px.bar(
                                importance,
                                x="Importance",
                                y="Feature",
                                orientation="h",
                                color="Importance",
                                color_continuous_scale=["#DDF4E4", "#14532D"],
                                title="Model feature importance",
                            )
                            fig.update_layout(yaxis={"categoryorder": "total ascending"})
                            st.plotly_chart(fig, use_container_width=True)
                            st.dataframe(importance, use_container_width=True)
                        st.caption(
                            "Feature importance describes model use of variables; "
                            "it does not establish scientific causation."
                        )
                    except Exception as exc:
                        st.error(str(exc))


def fertilizer_page() -> None:
    page_header("Fertilizer and chemical monitoring", "Application and exposure review")
    st.warning(
        "Use the label, approved local recommendations and local agronomist guidance. "
        "This page does not prescribe doses."
    )
    col1, col2, col3 = st.columns(3)
    fertilizer = col1.number_input("Fertilizer application (kg/ha)", 0.0, 10000.0, 0.0)
    chemical = col2.number_input("Pesticide application (L/ha)", 0.0, 1000.0, 0.0)
    distance = col3.number_input("Distance from pond/waterbody (m)", 0.0, 10000.0, 0.0)
    soil_ec = st.number_input("Soil electrical conductivity (dS/m)", 0.0, 20.0, 0.0)

    if st.button("Assess monitoring priority", type="primary"):
        risk = []
        if soil_ec > 1:
            risk.append("Review salinity indicators and verify electrical-conductivity sampling.")
        if fertilizer > 300:
            risk.append("High entered fertilizer level: review runoff controls and local nutrient balance.")
        if chemical > 2:
            risk.append("High entered pesticide volume: confirm label application and drift controls.")
        if distance < 20:
            risk.append("Waterbody is close to the entered application area: inspect buffer and runoff controls.")
        if not risk:
            risk.append("No configured demonstration threshold was exceeded; continue routine monitoring.")
        for item in risk:
            st.write("• " + item)
        st.caption("These are configurable screening prompts, not causality or regulatory limits.")


def _legacy_farming_page(root: Path) -> None:
    page_header("Fish and water-chestnut farming", "Production and management records")
    fish_path = root / "datasets" / "processed" / "farming" / "india_inland_fish_production_2018_2023.csv"
    if fish_path.exists():
        fish = pd.read_csv(fish_path)
        year_columns = [column for column in fish.columns if column.startswith("_")]
        if year_columns:
            selected_year = st.selectbox("Production year", year_columns)
            chart = fish[["state_uts", selected_year]].copy()
            chart[selected_year] = pd.to_numeric(chart[selected_year], errors="coerce")
            chart = chart.dropna().sort_values(selected_year, ascending=False).head(15)
            fig = px.bar(
                chart,
                x=selected_year,
                y="state_uts",
                orientation="h",
                title="State/UT inland fish production",
                color=selected_year,
                color_continuous_scale=["#DDF4E4", "#14532D"],
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
            st.download_button(
                "Download fish-production dataset",
                dataframe_csv_report(fish, "fish"),
                "india_inland_fish_production.csv",
                "text/csv",
            )
    st.warning(
        "Water-chestnut production and practice records were not found in the existing "
        "verified datasets. No production value is estimated here."
    )


def farming_page(root: Path) -> None:
    page_header("Fish and water-chestnut farming", "Ask about the registered production sources")
    st.info(
        "Production records and charts are kept out of this page. Ask the AI "
        "Assistant for a source-grounded summary or specific records."
    )
    _render_ai_question(
        "farming_ai_question",
        "Dashboard catalog",
        "ask_ai_from_farming",
    )


def risk_page(db: AgroDatabase) -> None:
    page_header("Environmental risk assessment", "Rule-based monitoring")
    soil_ph = st.number_input("Soil pH", 0.0, 14.0, 7.0)
    soil_ec = st.number_input("Soil EC (dS/m)", 0.0, 20.0, 0.5)
    water_ph = st.number_input("Pond pH", 0.0, 14.0, 7.5)
    oxygen = st.number_input("Dissolved oxygen (mg/L)", 0.0, 30.0, 6.0)
    nitrate = st.number_input("Nitrate (mg/L)", 0.0, 500.0, 10.0)
    ammonia = st.number_input("Ammonia (mg/L)", 0.0, 100.0, 0.1)
    if st.button("Generate risk assessment", type="primary"):
        items = generate_recommendations(
            soil_ph=soil_ph,
            soil_ec=soil_ec,
            water_ph=water_ph,
            dissolved_oxygen=oxygen,
            nitrate=nitrate,
            ammonia=ammonia,
        )
        db.save_analysis(
            "risk_assessment",
            "soil_and_pond",
            {
                "inputs": {
                    "soil_ph": soil_ph,
                    "soil_ec": soil_ec,
                    "water_ph": water_ph,
                    "dissolved_oxygen": oxygen,
                    "nitrate": nitrate,
                    "ammonia": ammonia,
                },
                "results": items,
            },
        )
        for item in items:
            st.write(f"**{item['domain']} — {item['level']}**")
            st.write(item["recommendation"])
        st.caption("Risk labels are screening aids; they are not regulatory determinations.")


def recommendation_page(db: AgroDatabase) -> None:
    page_header("Evidence-based recommendations", "Transparent rule-based advisory")
    st.info(
        "The advisory engine uses transparent, configurable thresholds. "
        "It does not claim to use an AI model or causal inference."
    )
    domain = st.selectbox("Domain", ["Soil", "Pond-Water", "Fertilizer", "Aquaculture"])
    measurements: dict[str, float] = {}
    if domain in {"Soil", "Pond-Water"}:
        measurements["pH"] = st.number_input("pH", 0.0, 14.0, 7.0)
    if domain == "Pond-Water":
        measurements["Dissolved oxygen"] = st.number_input("Dissolved oxygen (mg/L)", 0.0, 30.0, 6.0)
        measurements["Nitrate"] = st.number_input("Nitrate (mg/L)", 0.0, 500.0, 10.0)
        measurements["Ammonia"] = st.number_input("Ammonia (mg/L)", 0.0, 100.0, 0.1)
    if domain == "Soil":
        measurements["EC"] = st.number_input("EC (dS/m)", 0.0, 20.0, 0.5)
    if domain in {"Fertilizer", "Aquaculture"}:
        measurements["Observation"] = st.number_input("Reported value", 0.0, 100000.0, 0.0)
    if st.button("Create recommendation", type="primary"):
        if domain == "Soil":
            items = generate_recommendations(
                soil_ph=measurements["pH"],
                soil_ec=measurements["EC"],
            )
        elif domain == "Pond-Water":
            items = generate_recommendations(
                water_ph=measurements["pH"],
                dissolved_oxygen=measurements["Dissolved oxygen"],
                nitrate=measurements["Nitrate"],
                ammonia=measurements["Ammonia"],
            )
        else:
            items = [{
                "domain": domain,
                "level": "Monitor",
                "recommendation": "Review against a registered label or domain-specific approved benchmark.",
            }]
        for item in items:
            st.success(f"{item['domain']} — {item['level']}: {item['recommendation']}")
            st.caption(
                f"Source/assumption: {item.get('source', 'Not separately configured')} "
                f"— {item.get('assumption', 'No additional assumption recorded')}."
            )
            db.save_recommendation(domain, measurements, item["recommendation"])


def what_if_page(db: AgroDatabase) -> None:
    page_header("What-if scenario comparison", "Hypothetical arithmetic only")
    st.write(
        "Compare a baseline with a hypothetical value. This is arithmetic, "
        "not a biological or yield prediction."
    )
    domain = st.selectbox("Domain", ["soil", "pond", "farming"], key="what_if_domain")
    parameter = st.text_input(
        "Parameter name",
        "fertilizer_quantity",
        key="what_if_parameter",
    )
    unit = st.text_input("Unit", "kg/ha", key="what_if_unit")
    col1, col2 = st.columns(2)
    baseline = col1.number_input(
        "Baseline value",
        value=100.0,
        key="what_if_baseline",
    )
    scenario = col2.number_input(
        "Hypothetical value",
        value=120.0,
        key="what_if_scenario",
    )
    if st.button("Compare scenario", key="what_if_compare"):
        try:
            result = compare_measurement(domain, parameter, baseline, scenario, unit)
        except ValueError as exc:
            st.error(str(exc))
            return
        db.save_analysis("what_if", parameter, result)
        metric_columns = st.columns(3)
        metric_columns[0].metric("Baseline", f"{result['baseline']:g} {unit}")
        metric_columns[1].metric("Scenario", f"{result['scenario']:g} {unit}")
        delta = result["percentage_change"]
        metric_columns[2].metric(
            "Change",
            f"{result['difference']:+g} {unit}",
            "Not calculable from zero baseline"
            if delta is None else f"{delta:+.2f}%",
        )
        st.info(result["interpretation"])


def dashboard_analytics_page(root: Path, db: AgroDatabase) -> None:
    section = st.radio(
        "Analytics workspace",
        ["Overview", "Risk analysis", "Recommendations", "What-if analysis"],
        horizontal=True,
        key="analytics_workspace_section",
    )
    if section == "Risk analysis":
        risk_page(db)
        return
    if section == "Recommendations":
        recommendation_page(db)
        return
    if section == "What-if analysis":
        what_if_page(db)
        return

    page_header("Dashboard Analytics", "Dataset insights are private by default")
    st.info(
        "No packaged or uploaded measurements, charts, or dataset-derived totals "
        "are shown on this page. Ask the AI Assistant for the specific summary you need."
    )
    _render_ai_question(
        "analytics_ai_question",
        "Dashboard catalog",
        "ask_ai_from_analytics",
    )


def recent_activity_page(db: AgroDatabase) -> None:
    page_header("Recent Activity", "Recent searches and saved workspace actions")
    limit = int(
        _configured_setting(db, "recent_activity_limit", (5, 10, 20, 30), 10)
    )
    messages = st.session_state.get("ai_assistant_messages", [])
    recent_questions = [
        message.get("content", "")
        for message in messages
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ][-limit:]
    if recent_questions:
        st.subheader("Assistant searches in this session")
        for question in reversed(recent_questions):
            st.markdown(f"- {question}")
    st.caption(
        "Assistant search text is kept only in the current Streamlit session. "
        "Saved analyses, predictions, recommendations, and uploads are stored locally."
    )

    results = db.list_recent_results(limit=limit)
    uploads = db.list_uploads().head(limit)
    activity = []
    for row in results.to_dict(orient="records"):
        activity.append({
            "Activity": row["result_type"],
            "Description": row["title"],
            "Recorded": row["created_at"],
        })
    for row in uploads.to_dict(orient="records"):
        activity.append({
            "Activity": "Dataset upload",
            "Description": f"{row['name']} · {row['rows']:,} rows",
            "Recorded": row["created_at"],
        })
    if activity:
        activity_frame = pd.DataFrame(activity)
        activity_frame["_sort"] = pd.to_datetime(
            activity_frame["Recorded"],
            errors="coerce",
        )
        activity_frame = activity_frame.sort_values(
            "_sort",
            ascending=False,
            na_position="last",
        ).drop(columns="_sort")
        st.subheader("Saved workspace activity")
        st.dataframe(activity_frame, hide_index=True, use_container_width=True)
    elif not recent_questions:
        st.info("No searches or saved workspace activity are available yet.")


def saved_results_page(db: AgroDatabase) -> None:
    page_header("Saved Results", "Completed analyses, predictions, and recommendations")
    results = db.list_recent_results(limit=100)
    if results.empty:
        st.info(
            "No results are saved yet. Run an analysis, prediction, or "
            "recommendation to see it here."
        )
        return

    result_types = ["All results"] + sorted(results["result_type"].dropna().unique())
    selected_type = st.selectbox("Filter result type", result_types)
    filtered = (
        results
        if selected_type == "All results"
        else results[results["result_type"] == selected_type]
    )
    st.caption(f"Showing {len(filtered):,} of {len(results):,} most recent saved results.")
    for index, (_, row) in enumerate(filtered.iterrows()):
        show_saved_result(row, expanded=index == 0)


def settings_page(db: AgroDatabase) -> None:
    page_header("Settings", "Local application preferences")
    domain_options = [
        "Soil", "Pond-Water", "Fertilizer/Chemical", "Fish/Water-Chestnut", "Mixed"
    ]
    default_domain = str(
        _configured_setting(
            db,
            "default_dataset_domain",
            tuple(domain_options),
            "Soil",
        )
    )
    preview_rows = int(
        _configured_setting(db, "dataset_preview_rows", (25, 50, 100, 250), 100)
    )
    activity_limit = int(
        _configured_setting(db, "recent_activity_limit", (5, 10, 20, 30), 10)
    )
    with st.form("application_settings_form"):
        selected_domain = st.selectbox(
            "Default upload domain",
            domain_options,
            index=domain_options.index(default_domain),
        )
        selected_preview_rows = st.selectbox(
            "Rows shown when AI is asked for records",
            [25, 50, 100, 250],
            index=[25, 50, 100, 250].index(preview_rows),
        )
        selected_activity_limit = st.selectbox(
            "Recent activity items",
            [5, 10, 20, 30],
            index=[5, 10, 20, 30].index(activity_limit),
        )
        submitted = st.form_submit_button("Save settings", type="primary")
    if submitted:
        db.save_setting("default_dataset_domain", selected_domain)
        db.save_setting("dataset_preview_rows", selected_preview_rows)
        db.save_setting("recent_activity_limit", selected_activity_limit)
        st.session_state["upload_dataset_domain"] = selected_domain
        st.success("Preferences saved locally for this AGROGUARD workspace.")
    st.caption("Preferences are stored in the local SQLite database. No theme toggle is provided.")


def user_profile_page(db: AgroDatabase) -> None:
    page_header("User Profile", "Local workspace identity")
    st.info(
        "This prototype has no sign-in, cloud account, or password management. "
        "These profile details are stored only in the local SQLite database."
    )
    name = db.get_setting("profile_name", "")
    organization = db.get_setting("profile_organization", "")
    role = db.get_setting("profile_role", "")
    if not all(isinstance(value, str) for value in (name, organization, role)):
        raise ValueError("Stored profile fields must be text.")
    with st.form("local_profile_form"):
        updated_name = st.text_input("Display name", value=name, max_chars=80)
        updated_organization = st.text_input(
            "Organization or workspace",
            value=organization,
            max_chars=120,
        )
        updated_role = st.text_input("Role", value=role, max_chars=80)
        submitted = st.form_submit_button("Save profile", type="primary")
    if submitted:
        db.save_setting("profile_name", updated_name.strip())
        db.save_setting("profile_organization", updated_organization.strip())
        db.save_setting("profile_role", updated_role.strip())
        st.success("Local profile saved.")


def _navigate_to_app_page(page_label: str) -> None:
    st.session_state["nav_selection"] = page_label


def help_support_page(root: Path) -> None:
    view = st.radio(
        "Help section",
        ["Help & Support", "Project impact"],
        horizontal=True,
        key="help_support_section",
    )
    if view == "Project impact":
        project_impact_page(root)
        return

    page_header("Help & Support", "Guidance for using the AGROGUARD workspace")
    with st.expander("How do I ask a question?"):
        st.write(
            "Open AI Assistant and ask about available sources, column names, "
            "numeric summaries, or data quality. The local assistant does not "
            "send data to an external AI service."
        )
    with st.expander("How do I upload or explore a dataset?"):
        st.write(
            "Open Dataset Explorer, choose Browse source catalog to inspect "
            "registered sources, or choose Upload and analyze to validate and "
            "save a CSV or Excel file."
        )
    with st.expander("Can I rely on a prediction or recommendation?"):
        st.write(
            "No result is a field diagnosis. Confirm data quality, sampling "
            "context, units, and model sufficiency with a qualified domain expert."
        )
    with st.expander("Where is my data stored?"):
        st.write(
            "Uploads, saved reports, results, settings, and profile preferences "
            "are stored in the local SQLite database. Assistant searches are "
            "kept in the current session only."
        )
    st.caption(
        "No external help desk or account service is connected to this educational prototype."
    )
    action_columns = st.columns(3)
    action_columns[0].button(
        "Open AI Assistant",
        on_click=_navigate_to_app_page,
        args=("💬 AI Assistant",),
        use_container_width=True,
    )
    action_columns[1].button(
        "Open Dataset Explorer",
        on_click=_navigate_to_app_page,
        args=("📁 Dataset Explorer",),
        use_container_width=True,
    )
    action_columns[2].button(
        "Open My Reports",
        on_click=_navigate_to_app_page,
        args=("📂 My Reports",),
        use_container_width=True,
    )


def reports_page(db: AgroDatabase) -> None:
    page_header("My Reports", "Generate and revisit saved analytical reports")
    uploads = db.list_uploads()
    summary = {
        "Saved uploads": len(uploads),
        "Total uploaded rows": int(uploads["rows"].sum()) if not uploads.empty else 0,
        "Generated recommendations": len(db.list_recommendations()),
    }
    c1, c2, c3 = st.columns(3)
    c1.metric("Saved uploads", summary["Saved uploads"])
    c2.metric("Uploaded rows", summary["Total uploaded rows"])
    c3.metric("Recommendations", summary["Generated recommendations"])

    if st.button("Generate HTML report", type="primary", key="generate_html_report"):
        report_name = f"AGROGUARD AI Analysis Report {pd.Timestamp.now():%Y-%m-%d %H:%M}"
        report_content = html_report(report_name, summary)
        report_id = db.save_report(report_name, report_content)
        st.success(f"Report saved locally as #{report_id}.")
        st.download_button(
            "Download generated HTML report",
            report_content.encode("utf-8"),
            "agroguard_ai_report.html",
            "text/html",
            key=f"download_generated_report_{report_id}",
        )
    st.subheader("Previously generated reports")
    saved_reports = db.list_saved_reports(limit=100)
    if saved_reports.empty:
        st.info("Generated reports will be available here after you create one.")
        return
    st.dataframe(saved_reports, hide_index=True, use_container_width=True)
    report_ids = saved_reports["id"].astype(int).tolist()
    report_names = dict(zip(saved_reports["id"].astype(int), saved_reports["name"]))
    selected_report_id = st.selectbox(
        "Choose a saved report",
        report_ids,
        format_func=lambda report_id: report_names[report_id],
        key="saved_report_selection",
    )
    saved_content = db.load_saved_report(int(selected_report_id))
    if saved_content is None:
        st.error("The selected saved report is no longer available.")
    else:
        st.download_button(
            "Download selected saved report",
            saved_content.encode("utf-8"),
            f"agroguard_report_{selected_report_id}.html",
            "text/html",
            key=f"download_saved_report_{selected_report_id}",
        )
