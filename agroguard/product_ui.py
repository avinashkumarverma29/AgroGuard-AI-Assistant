"""Product surface for AgroGuard AI.

Working files, storage, and model machinery stay behind this layer.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import json
import re
from datetime import datetime

import pandas as pd
import streamlit as st

from what_if import compare_measurement
from agroguard.answers import (
    GREETING_REPLY,
    HELP_REPLY,
    OUT_OF_SCOPE_REPLY,
    answer_from_web,
    is_agriculture_question,
    route_question,
)
from agroguard.reference_library import answer_from_reference
from agroguard.assistant import answer_catalog_question, answer_dataset_question
from agroguard.data_catalog import load_dataset_manifest, resolve_registered_csv
from agroguard.dashboard import get_dashboard_summary
from agroguard.database import AgroDatabase
from agroguard.recommendations import answer_pond_question, generate_recommendations
from agroguard.reports import html_report


NAVIGATION = [
    "Home",
    "Assistant",
    "Insights",
    "Briefings",
    "Library",
    "Account",
    "Help",
]

LEGACY_NAVIGATION = {
    "🏠 Home": "Home",
    "💬 AI Assistant": "Assistant",
    "📊 Dashboard Analytics": "Insights",
    "📂 My Reports": "Briefings",
    "📁 Dataset Explorer": "Assistant",
    "🤖 AI Predictions": "Insights",
    "📈 Data Visualization": "Insights",
    "🕘 Recent Activity": "Library",
    "⭐ Saved Results": "Library",
    "⚙️ Settings": "Account",
    "👤 User Profile": "Account",
    "❓ Help & Support": "Help",
}

_FOCUS_DOMAINS = (
    ("Soil", "soil", "Soil health"),
    ("Nutrients", "nutrients", "Soil nutrients"),
    ("Water", "pond", "Water quality"),
    ("Farming", "farming", "Farm production"),
)

_LEVEL_LABELS = {
    "High": "Needs attention",
    "Review": "Worth a closer look",
    "Monitor": "Looking steady",
}


def _text_setting(db: AgroDatabase, key: str, default: str = "") -> str:
    value = db.get_setting(key, default)
    return value if isinstance(value, str) else default


def _preview_limit(db: AgroDatabase) -> int:
    value = db.get_setting("dataset_preview_rows", 100)
    if value in (25, 50, 100, 250):
        return int(value)
    return 100


def profile_name(db: AgroDatabase) -> str:
    name = _text_setting(db, "profile_name", "").strip()
    if not name:
        return "there"
    if name.isupper():
        return name.title()
    return name


def _greeting() -> str:
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def _speak(text: str) -> str:
    cleaned = text
    for old, new in (
        ("configured broad lower limit", "usual lower range"),
        ("configured broad upper limit", "usual upper range"),
        ("in the existing internal monitoring screen", "against the usual watch range"),
        (" in the configured range.", "."),
        ("configured ", ""),
        ("configurable ", ""),
    ):
        cleaned = cleaned.replace(old, new)
    return " ".join(cleaned.split())


def _metric_value(value: int | float | None, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.0f}{suffix}"
    return f"{value:,}{suffix}"


@st.cache_data(ttl="1h", max_entries=8, show_spinner=False)
def _read_topic_csv(
    path: str,
    skip_rows: int,
    row_limit: int | None,
    modified_at_ns: int,
) -> pd.DataFrame:
    return pd.read_csv(path, skiprows=skip_rows, nrows=row_limit)


def _topic_sources(root: Path, db: AgroDatabase) -> dict[str, dict]:
    sources: dict[str, dict] = {"Overview": {"kind": "catalog", "title": "Overview"}}
    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        manifest = pd.DataFrame()

    rows = manifest.to_dict(orient="records") if not manifest.empty else []
    for label, domain, title in _FOCUS_DOMAINS:
        match = next(
            (row for row in rows if str(row.get("domain", "")).strip().lower() == domain),
            None,
        )
        if match is None:
            continue
        try:
            path = resolve_registered_csv(root, str(match["relative_path"]))
            raw_skip = match.get("header_rows_to_skip", 0)
            skip_rows = 0 if pd.isna(raw_skip) else int(raw_skip)
            if skip_rows < 0:
                continue
        except (OSError, TypeError, ValueError, KeyError):
            continue
        sources[label] = {
            "kind": "packaged",
            "title": title,
            "path": path,
            "skip_rows": skip_rows,
        }

    uploads = db.list_uploads()
    if not uploads.empty:
        latest = uploads.iloc[0]
        sources["My records"] = {
            "kind": "upload",
            "title": "Your records",
            "upload_id": int(latest["id"]),
            "total_rows": int(latest["rows"]),
        }
    return sources


def _go(page: str) -> None:
    st.session_state["nav_selection"] = page


def _queue_home_question(question: str) -> None:
    st.session_state["home_pending_question"] = question.strip()
    st.session_state["home_search_error"] = False


def _page_intro(kicker: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <header class="ag-page">
          <p class="ag-kicker">{escape(kicker)}</p>
          <h1>{escape(title)}</h1>
          <p>{escape(copy)}</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(db: AgroDatabase) -> str:
    name = profile_name(db)
    organization = _text_setting(db, "profile_organization", "Your workspace").strip()
    initial = (name[:1] if name != "there" else "A").upper()
    st.sidebar.markdown(
        f"""
        <div class="ag-brand">
          <div class="ag-mark" aria-hidden="true">🌿</div>
          <div>
            <strong>AgroGuard</strong>
            <span>AI for the field</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    current = st.session_state.get("nav_selection")
    if current not in NAVIGATION:
        st.session_state["nav_selection"] = LEGACY_NAVIGATION.get(current, "Home")
    page = st.sidebar.radio("Navigate", NAVIGATION, key="nav_selection", label_visibility="collapsed")
    st.sidebar.markdown(
        f"""
        <div class="ag-profile">
          <span class="ag-avatar">{escape(initial)}</span>
          <span>
            <strong>{escape(name if name != "there" else "AgroGuard")}</strong>
            <em>{escape(organization or "Your workspace")}</em>
          </span>
        </div>
        <p class="ag-side-note">Guidance you can read at a glance. Confirm important decisions on the ground.</p>
        """,
        unsafe_allow_html=True,
    )
    return page


def render_home(root: Path, db: AgroDatabase) -> None:
    summary = get_dashboard_summary(root)
    name = profile_name(db)
    st.markdown(
        f"""
        <section class="ag-hero">
          <div>
            <p class="ag-kicker">AgroGuard AI</p>
            <h1>{escape(_greeting())},<br>{escape(name)}.</h1>
            <p>Ask about soil, water, or a reading from the field. I answer in plain language.</p>
          </div>
          <div class="ag-hero-status">
            <span>Ready</span>
            <strong>Ask anything about the land and water you care for.</strong>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    pending = st.session_state.pop("home_pending_question", None)
    if isinstance(pending, str) and pending.strip():
        with st.spinner("Looking that up..."):
            answer, records = answer_user_question(
                root,
                db,
                pending.strip(),
                _topic_sources(root, db)["Overview"],
            )
        thread = st.session_state.setdefault("ai_assistant_messages", [])
        thread.append({"role": "user", "content": pending.strip()})
        thread.append({"role": "assistant", "content": answer, "records": records})
        if len(thread) > 24:
            del thread[:-24]

    _show_home_answers()

    with st.form("home_assistant_search_form"):
        search_col, button_col = st.columns([6, 1.2], vertical_alignment="bottom")
        search_col.text_input(
            "Ask AgroGuard",
            placeholder="Message AgroGuard…",
            label_visibility="collapsed",
            key=_home_search_key(),
        )
        button_col.form_submit_button(
            "Ask",
            type="primary",
            use_container_width=True,
            on_click=_submit_home_search,
        )

    if st.session_state.pop("home_search_error", False):
        st.warning("Type a question first.")

    if st.session_state.get("ai_assistant_messages"):
        st.button(
            "Continue in Assistant",
            key="home_continue_assistant",
            on_click=_go,
            args=("Assistant",),
        )

    cards = [
        ("Soil balance", _metric_value(summary.get("soil_score"), "%"), "Recorded soils sitting in a neutral range"),
        ("Water stability", _metric_value(summary.get("pond_quality"), "%"), "Checked samples inside a comfortable range"),
        ("Needs a look", _metric_value(summary.get("high_risk")), "Readings that deserve a second glance"),
    ]
    columns = st.columns(3)
    for column, (label, value, detail) in zip(columns, cards):
        column.markdown(
            f"""
            <article class="ag-stat">
              <span>{escape(label)}</span>
              <strong>{escape(value)}</strong>
              <p>{escape(detail)}</p>
            </article>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<p class="ag-section">Start with a question</p>', unsafe_allow_html=True)
    prompts = [
        ("How is soil health looking?", "Overview"),
        ("How steady is the water?", "Water"),
        ("What can you help me with?", "Overview"),
        ("What should I watch in a pond?", "Water"),
    ]
    prompt_columns = st.columns(2)
    for index, (prompt, _focus) in enumerate(prompts):
        prompt_columns[index % 2].button(
            prompt,
            key=f"home_prompt_{index}",
            use_container_width=True,
            on_click=_queue_home_question,
            args=(prompt,),
        )

    st.markdown('<p class="ag-section">What I can do</p>', unsafe_allow_html=True)
    actions = [
        ("Talk it through", "Ask a question and get a clear answer.", "Assistant"),
        ("Check a reading", "Share pH, oxygen, or salinity and hear what it suggests.", "Insights"),
        ("Keep a briefing", "Save the guidance you want to revisit.", "Briefings"),
    ]
    action_columns = st.columns(3)
    for column, (title, copy, target) in zip(action_columns, actions):
        with column:
            st.markdown(
                f'<article class="ag-action"><h3>{escape(title)}</h3><p>{escape(copy)}</p></article>',
                unsafe_allow_html=True,
            )
            st.button("Open", key=f"home_open_{target}", use_container_width=True, on_click=_go, args=(target,))


def _home_search_key() -> str:
    nonce = st.session_state.get("home_search_nonce", 0)
    return f"home_assistant_search_{nonce}"


def _submit_home_search() -> None:
    question = st.session_state.get(_home_search_key(), "")
    if not isinstance(question, str) or not question.strip():
        st.session_state["home_search_error"] = True
        return
    st.session_state["home_search_nonce"] = st.session_state.get("home_search_nonce", 0) + 1
    _queue_home_question(question)


def render_assistant(root: Path, db: AgroDatabase) -> None:
    _page_intro(
        "Assistant",
        "Ask AgroGuard",
        "Use this for a longer follow-up. Questions you ask on Home stay in this conversation.",
    )
    sources = _topic_sources(root, db)
    focus_names = list(sources)
    if st.session_state.get("ag_focus") not in focus_names:
        st.session_state["ag_focus"] = "Overview"
    focus = st.radio(
        "Focus",
        focus_names,
        horizontal=True,
        key="ag_focus",
        label_visibility="collapsed",
    )
    selected = sources[focus]

    history_key = "ai_assistant_messages"
    messages = st.session_state.setdefault(history_key, [])
    pending = st.session_state.pop("ai_assistant_pending_question", None)

    if not messages and pending is None:
        starters = [
            "How is soil health looking?",
            "What should I watch in the water?",
            "What can you help me with?",
        ]
        starter_columns = st.columns(3)
        for index, starter in enumerate(starters):
            starter_columns[index].button(
                starter,
                key=f"assistant_starter_{index}",
                use_container_width=True,
                on_click=_queue_only,
                args=(starter,),
            )

    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            records = message.get("records")
            if isinstance(records, pd.DataFrame) and not records.empty:
                with st.expander("Records you asked for", expanded=True):
                    st.dataframe(records, hide_index=True, use_container_width=True)

    question = st.chat_input("Ask about soil, water, or what to watch…")
    question = question or pending
    if not question:
        if messages and st.button("New conversation", key="assistant_reset"):
            st.session_state[history_key] = []
            st.rerun()
        return

    messages.append({"role": "user", "content": question})
    answer, records = _answer_focus(root, db, question, selected)
    messages.append({"role": "assistant", "content": answer, "records": records})
    if len(messages) > 24:
        del messages[:-24]
    st.rerun()


def _queue_only(question: str) -> None:
    st.session_state["ai_assistant_pending_question"] = question


def _chat_body(text: str) -> str:
    safe = escape(text.strip())
    safe = re.sub(
        r"(https://[^\s<]+)",
        r'<a href="\1" target="_blank" rel="noopener">\1</a>',
        safe,
    )
    return safe.replace("\n", "<br>")


def _show_home_answers() -> None:
    messages = st.session_state.get("ai_assistant_messages") or []
    if not messages:
        return
    turns = []
    for message in messages[-24:]:
        body = _chat_body(str(message.get("content", "")))
        if message.get("role") == "user":
            turns.append(f'<div class="ag-turn ag-turn-user"><div class="ag-bubble">{body}</div></div>')
        else:
            turns.append(
                '<div class="ag-turn ag-turn-assistant">'
                '<div class="ag-who" aria-hidden="true">🌿</div>'
                '<div class="ag-reply">'
                '<span class="ag-speaker">AgroGuard</span>'
                f'<div class="ag-bubble">{body}</div>'
                '</div></div>'
            )
    st.markdown(f'<div class="ag-chat">{"".join(turns)}</div>', unsafe_allow_html=True)


def answer_user_question(
    root: Path,
    db: AgroDatabase,
    question: str,
    selected: dict,
) -> tuple[str, pd.DataFrame | None]:
    route = route_question(question)
    if route == "greeting":
        return GREETING_REPLY, None
    if route == "records" and selected.get("kind") != "catalog":
        return _answer_from_records(db, question, selected)
    if route == "status":
        return HELP_REPLY, None
    referenced = answer_from_reference(root, question)
    if referenced:
        return referenced, None
    pond = answer_pond_question(question)
    if pond:
        return pond, None
    if not is_agriculture_question(question):
        return OUT_OF_SCOPE_REPLY, None
    return answer_from_web(question), None


def _answer_from_catalog(root: Path, db: AgroDatabase, question: str) -> str:
    try:
        manifest = load_dataset_manifest(root)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        manifest = pd.DataFrame()
    return answer_catalog_question(
        question,
        manifest,
        db.list_uploads(),
        (Path(root) / "datasets" / "demonstration" / "agroguard_demonstration_template.csv").is_file(),
        get_dashboard_summary(root),
    )


def _answer_focus(root: Path, db: AgroDatabase, question: str, selected: dict) -> tuple[str, pd.DataFrame | None]:
    return answer_user_question(root, db, question, selected)


def _answer_from_records(
    db: AgroDatabase,
    question: str,
    selected: dict,
) -> tuple[str, pd.DataFrame | None]:
    limit = _preview_limit(db)
    try:
        if selected["kind"] == "upload":
            frame = db.load_upload_preview(int(selected["upload_id"]))
            sampled = int(selected["total_rows"]) > len(frame)
        else:
            source_path = Path(selected["path"])
            frame = _read_topic_csv(
                str(source_path),
                int(selected["skip_rows"]),
                5001,
                source_path.stat().st_mtime_ns,
            )
            sampled = len(frame) > 5000
            if sampled:
                frame = frame.head(5000).copy()
        answer, records = answer_dataset_question(
            question,
            frame,
            str(selected["title"]),
            "regional",
            "",
            sampled,
            record_limit=limit,
        )
        return answer, records
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError):
        return "I couldn't open that topic just now. Try Overview, or check a reading in Insights.", None


def render_insights(root: Path, db: AgroDatabase) -> None:
    _page_intro(
        "Insights",
        "A clear read on the field",
        "See the regional picture, check a reading you measured, or compare two numbers.",
    )
    summary = get_dashboard_summary(root)
    soil = summary.get("soil_score")
    water = summary.get("pond_quality")
    attention = summary.get("high_risk")
    narrative = []
    if isinstance(soil, float):
        narrative.append(
            f"About {soil:.0f}% of the recorded soil readings sit in a neutral range."
        )
    if isinstance(water, float):
        narrative.append(
            f"About {water:.0f}% of the checked water samples look stable."
        )
    if isinstance(attention, int):
        narrative.append(
            f"{attention:,} water readings stand out enough to deserve a second look."
            if attention
            else "Nothing in the water screen is standing out right now."
        )
    if not narrative:
        narrative.append("Ask me a question, or enter a reading below and I will interpret it.")
    st.markdown(
        '<article class="ag-narrative"><p>'
        + "</p><p>".join(escape(line) for line in narrative)
        + "</p></article>",
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Insight",
        ["Check a reading", "Compare a change"],
        horizontal=True,
        label_visibility="collapsed",
        key="insight_mode",
    )
    if mode == "Check a reading":
        _reading_form(db)
    else:
        _compare_form(db)


def _reading_form(db: AgroDatabase) -> None:
    st.markdown(
        '<p class="ag-section">Share what you measured</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    soil_ph = left.number_input("Soil pH", 0.0, 14.0, 7.0, key="insight_soil_ph")
    soil_ec = right.number_input("Soil salinity (EC)", 0.0, 20.0, 0.5, key="insight_soil_ec")
    water_ph = left.number_input("Water pH", 0.0, 14.0, 7.5, key="insight_water_ph")
    oxygen = right.number_input("Dissolved oxygen", 0.0, 30.0, 6.0, key="insight_oxygen")
    nitrate = left.number_input("Nitrate", 0.0, 500.0, 10.0, key="insight_nitrate")
    ammonia = right.number_input("Ammonia", 0.0, 100.0, 0.1, key="insight_ammonia")
    if st.button("Interpret this reading", type="primary", key="insight_interpret"):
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
            "field_check",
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
        st.session_state["latest_reading"] = items

    items = st.session_state.get("latest_reading")
    if not items:
        return
    for item in items:
        level = str(item.get("level", "Monitor"))
        tone = {"High": "alert", "Review": "watch"}.get(level, "steady")
        label = _LEVEL_LABELS.get(level, "Note")
        st.markdown(
            f"""
            <article class="ag-advice ag-advice-{tone}">
              <span>{escape(label)} · {escape(str(item.get("domain", "Field")))}</span>
              <p>{escape(_speak(str(item.get("recommendation", ""))))}</p>
            </article>
            """,
            unsafe_allow_html=True,
        )
    st.caption("This is guidance from the reading you entered. Confirm it locally before you change a practice.")


def _compare_form(db: AgroDatabase) -> None:
    st.markdown(
        '<p class="ag-section">Compare today with a possible change</p>',
        unsafe_allow_html=True,
    )
    choices = {
        "Fertilizer on the field": ("soil", "fertilizer", "kg/ha"),
        "Water pH": ("pond", "water pH", "pH"),
        "Soil pH": ("soil", "soil pH", "pH"),
    }
    choice = st.selectbox("What are you comparing?", list(choices), key="compare_choice")
    domain, parameter, unit = choices[choice]
    left, right = st.columns(2)
    baseline = left.number_input("Current value", value=100.0, key="compare_current")
    scenario = right.number_input("Possible value", value=120.0, key="compare_next")
    if st.button("Compare", type="primary", key="compare_submit"):
        result = compare_measurement(domain, parameter, baseline, scenario, unit)
        db.save_analysis("what_if", parameter, result)
        direction = str(result["direction"])
        difference = result["difference"]
        change = result["percentage_change"]
        amount = f"{abs(difference):g} {unit}".strip()
        if change is None:
            change_text = "The size of that change can't be described as a percentage from zero."
        elif direction == "unchanged":
            change_text = "The two values are the same."
        else:
            change_text = f"That is a {abs(change):.1f}% change."
        st.session_state["latest_comparison"] = {
            "choice": choice,
            "direction": direction,
            "amount": amount,
            "change_text": change_text,
        }

    stored = st.session_state.get("latest_comparison")
    if not isinstance(stored, dict):
        return
    st.markdown(
        f"""
        <article class="ag-advice ag-advice-steady">
          <span>Comparison</span>
          <p>{escape(str(stored.get("choice", choice)))} {escape(str(stored.get("direction", "")))} by {escape(str(stored.get("amount", "")))}. {escape(str(stored.get("change_text", "")))}</p>
          <p>This only compares the two numbers. It is not a forecast.</p>
        </article>
        """,
        unsafe_allow_html=True,
    )


def _kept_guidance(db: AgroDatabase) -> pd.DataFrame:
    results = db.list_recent_results(limit=200)
    if results.empty:
        return results
    kept_index = [
        index
        for index, row in results.iterrows()
        if _library_copy(row)[0] in {"Field check", "Comparison", "Guidance"}
    ]
    if not kept_index:
        return results.iloc[0:0]
    return results.loc[kept_index]


def render_briefings(db: AgroDatabase) -> None:
    _page_intro(
        "Briefings",
        "Guidance you can keep",
        "Prepare a short briefing for this workspace and come back to it later.",
    )
    saved = db.list_saved_reports(limit=100)
    kept = _kept_guidance(db)
    left, right = st.columns(2)
    left.markdown(
        f'<article class="ag-stat"><span>Briefings</span><strong>{len(saved)}</strong><p>Saved in this workspace</p></article>',
        unsafe_allow_html=True,
    )
    right.markdown(
        f'<article class="ag-stat"><span>Notes</span><strong>{len(kept)}</strong><p>Guidance kept from earlier checks</p></article>',
        unsafe_allow_html=True,
    )
    if st.button("Prepare a briefing", type="primary", key="prepare_briefing"):
        name = _text_setting(db, "profile_name", "").strip() or "AgroGuard"
        title = f"AgroGuard briefing {pd.Timestamp.now():%d %b %Y, %H:%M}"
        summary = {
            "Prepared for": name,
            "Briefings already kept": len(saved),
            "Checks kept": len(kept),
        }
        for number, (_, row) in enumerate(kept.head(6).iterrows(), start=1):
            heading, body = _library_copy(row)
            summary[f"Guidance {number}"] = f"{heading}: {' '.join(body.split())}"
        content = html_report(
            title,
            summary,
        )
        report_id = db.save_report(title, content)
        st.session_state["fresh_briefing_id"] = report_id
        st.rerun()

    fresh_id = st.session_state.get("fresh_briefing_id")
    if isinstance(fresh_id, int):
        content = db.load_saved_report(fresh_id)
        if content:
            st.success("Your briefing is ready.")
            st.download_button(
                "Download briefing",
                content.encode("utf-8"),
                "agroguard-briefing.html",
                "text/html",
                key=f"download_fresh_{fresh_id}",
            )

    if saved.empty:
        st.markdown(
            '<article class="ag-empty"><h3>No briefings yet</h3><p>When you prepare one, it will wait for you here.</p></article>',
            unsafe_allow_html=True,
        )
        return

    st.markdown('<p class="ag-section">Earlier briefings</p>', unsafe_allow_html=True)
    names = {
        int(row["id"]): f"{row['name']}  ·  {row['created_at']}"
        for _, row in saved.iterrows()
    }
    selected_id = st.selectbox(
        "Choose a briefing",
        list(names),
        format_func=lambda report_id: names[report_id],
        label_visibility="collapsed",
        key="briefing_choice",
    )
    content = db.load_saved_report(int(selected_id))
    if content:
        st.download_button(
            "Download selected briefing",
            content.encode("utf-8"),
            "agroguard-briefing.html",
            "text/html",
            key=f"download_saved_{selected_id}",
        )


def _library_copy(row: pd.Series) -> tuple[str, str]:
    created = str(row.get("created_at", ""))
    kind = str(row.get("result_type", ""))
    title = str(row.get("title", ""))
    raw = row.get("result_json")
    if kind == "Recommendation" and isinstance(raw, str):
        return "Guidance", _speak(raw)
    payload = None
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        lines = []
        for item in payload["results"]:
            if isinstance(item, dict) and item.get("recommendation"):
                label = _LEVEL_LABELS.get(str(item.get("level", "")), "Note")
                lines.append(f"{label}: {_speak(str(item['recommendation']))}")
        if lines:
            return "Field check", "\n\n".join(lines)
    if title == "what_if" and isinstance(payload, dict):
        direction = str(payload.get("direction", "changed"))
        unit = str(payload.get("unit", "")).strip()
        difference = payload.get("difference")
        if isinstance(difference, (int, float)):
            amount = f"{abs(difference):g} {unit}".strip()
        else:
            amount = "a new value"
        if direction == "unchanged":
            sentence = "The two values were the same."
        else:
            sentence = f"The value {direction} by {amount}."
        return "Comparison", sentence + " This was a comparison, not a forecast."
    if created:
        return "Saved note", f"Kept on {created}. Open Insights if you want a fresh reading."
    return "Saved note", "Open Insights if you want a fresh reading."


def render_library(db: AgroDatabase) -> None:
    _page_intro(
        "Library",
        "What you have already asked",
        "Field checks, comparisons, and guidance stay here in plain language.",
    )
    messages = [
        message.get("content", "")
        for message in st.session_state.get("ai_assistant_messages", [])
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    if messages:
        st.markdown('<p class="ag-section">This conversation</p>', unsafe_allow_html=True)
        for question in reversed(messages[-6:]):
            st.markdown(
                f'<article class="ag-note"><span>You asked</span><p>{escape(question)}</p></article>',
                unsafe_allow_html=True,
            )

    results = db.list_recent_results(limit=30)
    st.markdown('<p class="ag-section">Kept guidance</p>', unsafe_allow_html=True)
    if results.empty and not messages:
        st.markdown(
            '<article class="ag-empty"><h3>Nothing kept yet</h3><p>Check a reading or ask the assistant, and it will appear here.</p></article>',
            unsafe_allow_html=True,
        )
        return
    if results.empty:
        st.markdown(
            '<article class="ag-empty"><h3>No saved guidance yet</h3><p>A field check in Insights will be kept here.</p></article>',
            unsafe_allow_html=True,
        )
        return
    for _, row in results.iterrows():
        heading, body = _library_copy(row)
        paragraphs = "".join(f"<p>{escape(part)}</p>" for part in body.split("\n\n") if part.strip())
        st.markdown(
            f'<article class="ag-note"><span>{escape(heading)} · {escape(str(row.get("created_at", "")))}</span>{paragraphs}</article>',
            unsafe_allow_html=True,
        )


def render_account(db: AgroDatabase) -> None:
    _page_intro(
        "Account",
        "How AgroGuard should address you",
        "Your name and how much detail you want. Nothing here is a technical setting.",
    )
    name = _text_setting(db, "profile_name", "")
    organization = _text_setting(db, "profile_organization", "")
    role = _text_setting(db, "profile_role", "")
    detail_options = {
        "Concise": 25,
        "Balanced": 100,
        "Thorough": 250,
    }
    current_limit = _preview_limit(db)
    current_label = next(
        (label for label, value in detail_options.items() if value == current_limit),
        "Balanced",
    )
    with st.form("account_form"):
        updated_name = st.text_input("Your name", value=name, max_chars=80)
        updated_organization = st.text_input("Farm, group, or organization", value=organization, max_chars=120)
        updated_role = st.text_input("Role", value=role, max_chars=80, placeholder="Farmer, advisor, student")
        updated_detail = st.selectbox(
            "How much detail should I include?",
            list(detail_options),
            index=list(detail_options).index(current_label),
        )
        submitted = st.form_submit_button("Save", type="primary")
    if submitted:
        db.save_setting("profile_name", updated_name.strip())
        db.save_setting("profile_organization", updated_organization.strip())
        db.save_setting("profile_role", updated_role.strip())
        db.save_setting("dataset_preview_rows", detail_options[updated_detail])
        st.success("Saved. I'll use this the next time you ask.")


def render_help() -> None:
    _page_intro(
        "Help",
        "How to use AgroGuard",
        "A short guide to the conversation, the field check, and what this guidance is for.",
    )
    topics = [
        (
            "Ask in plain language",
            "Open Assistant and ask about soil, water, or what to watch. "
            "Pick a focus if you want me to stay on one topic.",
        ),
        (
            "Check a reading",
            "Open Insights and enter the numbers you measured. "
            "I will say whether the reading looks steady or deserves a closer look.",
        ),
        (
            "Keep what matters",
            "Briefings are short notes you can download. "
            "Library keeps the checks and questions from this workspace.",
        ),
        (
            "What this is for",
            "AgroGuard helps you notice patterns and prepare a better question for the field. "
            "It is not a diagnosis. Confirm important decisions with someone who knows your land and water.",
        ),
    ]
    for title, copy in topics:
        with st.expander(title, expanded=title == topics[0][0]):
            st.write(copy)
    columns = st.columns(3)
    columns[0].button("Ask a question", use_container_width=True, on_click=_go, args=("Assistant",))
    columns[1].button("Check a reading", use_container_width=True, on_click=_go, args=("Insights",))
    columns[2].button("Open briefings", use_container_width=True, on_click=_go, args=("Briefings",))
