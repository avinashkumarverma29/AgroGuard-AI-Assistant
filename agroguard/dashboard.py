from html import escape as escape_html
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from agroguard.database import AgroDatabase


@st.cache_data(ttl="1h", show_spinner="Loading research data...")
def _read_nutrients_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path, skiprows=1)


@st.cache_data(ttl="1h", show_spinner="Loading pond data...")
def _read_csv_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(ttl="1h", show_spinner="Loading Soil Health Card totals...")
def _read_cards_issued_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _metric_card(
    label: str,
    value: str,
    detail: str,
    accent: str = "#238454",
    icon: str = "🌱",
) -> None:
    st.markdown(
        f"""
        <article class="kpi-card">
          <div class="kpi-icon" style="--kpi-accent:{accent}">{icon}</div>
          <div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-detail">{detail}</div>
          </div>
        </article>
        """,
        unsafe_allow_html=True,
    )


def _read_nutrients(root: Path) -> pd.DataFrame:
    path = root / "datasets" / "processed" / "nutrients" / "Nutrient (1).csv"
    if not path.exists():
        return pd.DataFrame()
    return _read_nutrients_cached(str(path))


def _read_pond(root: Path) -> pd.DataFrame:
    path = root / "datasets" / "processed" / "pond" / "india_cpcb_bihar_surface_water_2021_2025.csv"
    if not path.exists():
        return pd.DataFrame()
    return _read_csv_cached(str(path))


def _read_cards_issued(root: Path) -> pd.DataFrame:
    path = root / "datasets" / "processed" / "soil" / "india_soil_health_cards_issued.csv"
    if not path.exists():
        return pd.DataFrame()
    return _read_cards_issued_cached(str(path))


def calculate_dashboard_metrics(
    nutrients: pd.DataFrame,
    pond: pd.DataFrame,
    soil_locations: pd.DataFrame | None,
    cards_issued: pd.DataFrame,
) -> dict[str, int | float | None]:
    village_count = (
        int(soil_locations["village_name"].nunique())
        if soil_locations is not None and "village_name" in soil_locations.columns
        else None
    )
    station_count = (
        int(pond["Station"].nunique())
        if "Station" in pond.columns
        else 0
    )

    soil_score = None
    ph_columns = {"P H_Alkaline", "P H_Acidic", "P H_Neutral"}
    if ph_columns.issubset(nutrients.columns):
        neutral = pd.to_numeric(nutrients["P H_Neutral"], errors="coerce").fillna(0)
        total = neutral.copy()
        total += pd.to_numeric(nutrients["P H_Alkaline"], errors="coerce").fillna(0)
        total += pd.to_numeric(nutrients["P H_Acidic"], errors="coerce").fillna(0)
        if total.sum() > 0:
            soil_score = float(round(neutral.sum() / total.sum() * 100, 1))

    pond_quality = None
    oxygen_column = "Dissolved oxygen (mg/L)"
    ph_column = "Potential of Hydrogen (pH)"
    if {oxygen_column, ph_column}.issubset(pond.columns):
        oxygen = pd.to_numeric(pond[oxygen_column], errors="coerce")
        ph = pd.to_numeric(pond[ph_column], errors="coerce")
        paired = pd.concat([oxygen, ph], axis=1, keys=["oxygen", "ph"]).dropna()
        if not paired.empty:
            within_screen = (
                (paired["oxygen"] >= 5)
                & (paired["ph"] >= 6.5)
                & (paired["ph"] <= 8.5)
            )
            pond_quality = float(round(within_screen.mean() * 100, 1))

    high_risk = None
    if {oxygen_column, ph_column}.issubset(pond.columns):
        oxygen = pd.to_numeric(pond[oxygen_column], errors="coerce")
        ph = pd.to_numeric(pond[ph_column], errors="coerce")
        risk_rows = oxygen.notna() | ph.notna()
        high_risk = int(
            (((oxygen < 5) | (ph < 6.5) | (ph > 8.5)) & risk_rows).sum()
        )

    cards_total = None
    if "_total" in cards_issued.columns:
        card_values = pd.to_numeric(cards_issued["_total"], errors="coerce").dropna()
        if not card_values.empty:
            cards_total = int(card_values.sum())

    return {
        "village_count": village_count,
        "station_count": station_count,
        "soil_score": soil_score,
        "pond_quality": pond_quality,
        "high_risk": high_risk,
        "cards_total": cards_total,
    }


def get_dashboard_summary(root: Path) -> dict[str, int | float | None]:
    return calculate_dashboard_metrics(
        _read_nutrients(root),
        _read_pond(root),
        None,
        _read_cards_issued(root),
    )


def show_saved_result(row: pd.Series, expanded: bool) -> None:
    target = row["target_column"]
    title = f"{row['result_type']} · {row['title']}"
    with st.expander(title, expanded=expanded):
        metadata = f"Completed: {row['created_at']}"
        if isinstance(target, str) and target:
            metadata += f" · Target: {target}"
        st.caption(metadata)

        if row["result_type"] == "Recommendation":
            st.write(row["result_json"])
        else:
            try:
                result = json.loads(row["result_json"])
            except (json.JSONDecodeError, TypeError) as exc:
                st.error(f"Could not read the saved result: {exc}")
                st.code(str(row["result_json"]))
            else:
                if (
                    row["result_type"] == "Model analysis"
                    and isinstance(result, dict)
                    and result
                    and all(isinstance(metrics, dict) for metrics in result.values())
                ):
                    metrics_frame = pd.DataFrame.from_dict(result, orient="index")
                    metrics_frame.index.name = "Model"
                    st.dataframe(metrics_frame.reset_index(), hide_index=True)
                else:
                    st.json(result, expanded=False)

        if isinstance(row["input_json"], str) and row["input_json"]:
            with st.expander("Analysis inputs"):
                try:
                    inputs = json.loads(row["input_json"])
                except (json.JSONDecodeError, TypeError) as exc:
                    st.error(f"Could not read the saved inputs: {exc}")
                    st.code(row["input_json"])
                else:
                    st.json(inputs, expanded=False)


def _navigate_to_dashboard_page(page_label: str) -> None:
    st.session_state["nav_selection"] = page_label


def _submit_dashboard_search() -> None:
    question = st.session_state.get("home_assistant_search", "").strip()
    if question:
        st.session_state["ai_assistant_pending_question"] = question
        st.session_state["ai_assistant_data_context"] = "Dashboard catalog"
        st.session_state["nav_selection"] = "💬 AI Assistant"


def overview_dashboard(root: Path, db: AgroDatabase) -> None:
    recent_results = db.list_recent_results()
    result_keys = recent_results["result_key"].astype(str).tolist()
    seen_key = st.session_state.get("last_seen_result_key")
    unread_count = result_keys.index(seen_key) if seen_key in result_keys else len(result_keys)

    with st.container(key="dashboard_topnav"):
        spacer_col, notification_col, profile_col = st.columns(
            [8, 0.55, 1.45],
            vertical_alignment="center",
        )
        spacer_col.empty()
        label = f"🔔 {unread_count}" if unread_count else "🔔"
        with notification_col.popover(
            label,
            help="Open recent completed analyses and recommendations",
            key="recent_results_notification",
        ):
            st.subheader("Recent results")
            st.caption("Completed analyses remain available here.")
            if recent_results.empty:
                st.info("No saved analysis results yet.")
            else:
                for index, (_, result_row) in enumerate(recent_results.iterrows()):
                    show_saved_result(result_row, expanded=index == 0)
                if unread_count:
                    if st.button("Mark all as read", key="mark_recent_results_read"):
                        st.session_state["last_seen_result_key"] = result_keys[0]
                        st.rerun()
        profile_name = db.get_setting("profile_name", "AGROGUARD")
        profile_organization = db.get_setting(
            "profile_organization",
            "Research workspace",
        )
        if not isinstance(profile_name, str) or not isinstance(profile_organization, str):
            raise ValueError("Stored profile name and organization must be text.")
        profile_col.markdown(
            '<div class="profile-chip"><div class="profile-avatar">AG</div>'
            f'<div><strong>{escape_html(profile_name or "AGROGUARD")}</strong>'
            f'<span>{escape_html(profile_organization or "Research workspace")}</span></div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <section class="home-hero">
          <div class="home-landscape" aria-hidden="true"></div>
          <div class="home-hero-copy">
            <div class="home-hero-kicker">🌿 Welcome to</div>
            <h1>AGROGUARD <span>AI</span></h1>
            <p>Data-driven insights for healthy soil, clean water and sustainable farming.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="home_search_container"):
        with st.form("home_assistant_search_form"):
            search_col, button_col = st.columns([12, 1])
            search_col.text_input(
                "Search AGROGUARD AI",
                placeholder="Ask about soil health, pond quality, or a dataset...",
                label_visibility="collapsed",
                key="home_assistant_search",
            )
            button_col.form_submit_button(
                "➜",
                type="primary",
                use_container_width=True,
                on_click=_submit_dashboard_search,
            )

    kpis = [
        (
            "Soil Insights",
            "Ask AI",
            "Ask for an overview or data-quality check",
            "#36a65c",
            "🌱",
        ),
        (
            "Water Quality",
            "Ask AI",
            "Request a source-grounded summary",
            "#1598dc",
            "💧",
        ),
        (
            "Dataset Explorer",
            "Private",
            "Records stay hidden until you ask",
            "#e5a442",
            "🗂️",
        ),
        (
            "AI Predictions",
            "On request",
            "Ask about model availability and limits",
            "#27b7d4",
            "🤖",
        ),
    ]
    with st.container(key="home_metrics"):
        metric_columns = st.columns(4)
        for column, (label, value, detail, accent, icon) in zip(metric_columns, kpis):
            with column:
                _metric_card(label, value, detail, accent, icon)

    st.markdown(
        '<div class="home-section-title"><span>⚡</span> Quick Actions</div>',
        unsafe_allow_html=True,
    )
    actions = [
        ("datasets", "📁", "Dataset Explorer", "Browse and upload data", "📁 Dataset Explorer", "#e4f6e8"),
        ("analytics", "📊", "Dashboard Analytics", "Explore key indicators", "📊 Dashboard Analytics", "#e5f2ff"),
        ("reports", "📂", "My Reports", "Generate and download", "📂 My Reports", "#fff3df"),
        ("predictions", "🤖", "AI Predictions", "Compare model outputs", "🤖 AI Predictions", "#e2f5ef"),
    ]
    action_columns = st.columns([1, 1, 1, 1, 1.55])
    for column, (key, icon, title, caption, target, tint) in zip(action_columns[:4], actions):
        with column:
            with st.container(key=f"home_action_{key}"):
                st.markdown(
                    f'<div class="home-action-icon" style="--action-tint:{tint}">{icon}</div>'
                    f'<div class="home-action-title">{title}</div>'
                    f'<div class="home-action-caption">{caption}</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "Open",
                    key=f"home_action_button_{key}",
                    use_container_width=True,
                    on_click=_navigate_to_dashboard_page,
                    args=(target,),
                )
    with action_columns[4]:
        st.markdown(
            """
            <article class="home-promo">
              <div class="home-promo-leaf">🌿</div>
              <h3>Together for a<br>Greener Tomorrow</h3>
              <p>Smarter solutions for sustainable agriculture.</p>
              <div class="home-promo-sprout" aria-hidden="true">🌱</div>
            </article>
            """,
            unsafe_allow_html=True,
        )
