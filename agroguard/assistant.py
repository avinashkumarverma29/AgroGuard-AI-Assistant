import re

import pandas as pd


_RAW_ACTION = re.compile(r"\b(show|display|list|export|download)\b", re.IGNORECASE)
_RAW_OBJECT = re.compile(
    r"\b(raw|rows?|records?|sample values|example records)\b",
    re.IGNORECASE,
)


def is_explicit_record_request(question: str) -> bool:
    return bool(_RAW_ACTION.search(question) and _RAW_OBJECT.search(question))


def answer_catalog_question(
    question: str,
    manifest: pd.DataFrame,
    uploads: pd.DataFrame,
    demonstration_available: bool,
    overview_metrics: dict[str, int | float | None] | None = None,
) -> str:
    normalized = question.lower()
    if is_explicit_record_request(question):
        return (
            "I keep individual records private on this overview. "
            "Choose Soil, Water, Farming, or My records, then ask me to show records."
        )

    if any(term in normalized for term in ("what can you do", "help", "capabilities")):
        return (
            "I can talk through soil balance, water quality, and farming patterns, "
            "check a reading you share, and help you keep a briefing. "
            "I do not invent measurements, and I do not treat guidance as a field diagnosis."
        )

    if re.search(r"\b(predict|prediction|forecast|yield)\b", normalized):
        return (
            "I cannot offer a validated yield forecast from the regional picture alone. "
            "Share a reading in Insights and I can say whether it sits in a usual range."
        )

    if "recommend" in normalized:
        return (
            "Open Insights and check a reading. I will tell you whether it looks steady "
            "or deserves a closer look. That guidance is not a farm-specific diagnosis."
        )

    if "upload" in normalized:
        return (
            "Private files you have already added appear under My records. "
            "You can also check a single reading directly in Insights."
        )

    if any(
        term in normalized
        for term in ("source", "dataset", "available data", "what data", "catalog")
    ):
        friendly = {
            "nutrients": "soil nutrients",
            "soil": "soil health",
            "pond": "water quality",
            "farming": "farm production",
        }
        topics: list[str] = []
        for row in manifest.to_dict(orient="records"):
            label = friendly.get(str(row.get("domain", "")).strip().lower())
            if label and label not in topics:
                topics.append(label)
        if topics:
            lines = [f"I can talk about {', '.join(topics)}."]
        else:
            lines = ["I don't have a regional picture to summarize yet."]
        if not uploads.empty:
            lines.append(
                f"You also have {len(uploads)} private file"
                f"{'' if len(uploads) == 1 else 's'} in this workspace."
            )
        if demonstration_available:
            lines.append("Practice material stays separate from the guidance I give you.")
        lines.append("Ask about soil, water, or what to watch next.")
        return "\n".join(lines)

    if overview_metrics and any(
        term in normalized
        for term in (
            "dashboard",
            "overview",
            "overall",
            "health",
            "village",
            "monitoring station",
            "water screening",
            "soil",
            "pond",
            "water",
            "card total",
            "risk",
        )
    ):
        def display_value(value: int | float | None, suffix: str = "") -> str:
            if value is None:
                return "Unavailable"
            if isinstance(value, float):
                return f"{value:,.1f}{suffix}"
            return f"{value:,}{suffix}"

        lines = ["Here is the regional picture I can share:"]
        if overview_metrics["village_count"] is not None:
            lines.append(
                f"- Places represented in soil records: "
                f"{display_value(overview_metrics['village_count'])}"
            )
        lines.extend([
            f"- Soil balance: "
            f"{display_value(overview_metrics['soil_score'], '%')} of recorded readings sit in a neutral range",
            f"- Water stability: "
            f"{display_value(overview_metrics['pond_quality'], '%')} of paired samples stay within the usual screen",
            f"- Readings that deserve a closer look: "
            f"{display_value(overview_metrics['high_risk'])}",
            "",
            "These are regional indicators, not farm diagnoses. "
            "Water locations are monitoring points and are not necessarily ponds.",
        ])
        return "\n".join(lines)

    return (
        "Ask me about soil, water, farming, or what I can help with. "
        "Choose a focus above if you want me to look at one topic."
    )


def answer_dataset_question(
    question: str,
    frame: pd.DataFrame,
    source_name: str,
    classification: str,
    source_notes: str,
    sampled: bool,
    record_limit: int = 100,
) -> tuple[str, pd.DataFrame | None]:
    if not isinstance(record_limit, int) or isinstance(record_limit, bool) or record_limit < 1:
        raise ValueError("Record display limit must be a positive integer.")
    if frame.empty:
        return f"{source_name} contains no rows to inspect.", None

    normalized = question.lower()
    scope = (
        f"a sample of {len(frame):,} readings"
        if sampled
        else f"{len(frame):,} readings"
    )
    del classification, source_notes

    if re.search(r"\b(predict|prediction|forecast)\b", normalized):
        return (
            f"From {source_name}, I cannot make a scientifically validated prediction "
            "from this dataset alone. Share a specific reading in Insights if you "
            "want a plain-language check.",
            None,
        )

    if re.search(
        r"\b(recommend|recommendation|diagnos|diagnosis|what should i do)\b",
        normalized,
    ):
        return (
            f"From {source_name}, I do not make a farm-specific diagnosis. "
            "Open Insights, enter the reading, and I will tell you whether it "
            "looks steady or needs a closer look. Confirm important decisions locally.",
            None,
        )

    if is_explicit_record_request(question):
        visible_rows = frame.head(record_limit).copy()
        return (
            f"From {source_name}, here are {len(visible_rows):,} readings from {scope}. "
            f"The table is limited to {record_limit:,} rows.",
            visible_rows,
        )

    missing = int(frame.isna().sum().sum())
    duplicates = int(frame.duplicated().sum())
    if any(term in normalized for term in ("column", "field", "schema", "headers")):
        names = ", ".join(str(column) for column in frame.columns[:12])
        remaining = max(len(frame.columns) - 12, 0)
        suffix = f", and {remaining} more" if remaining else ""
        return (
            f"In {source_name} I can see {names}{suffix}. "
            "Tell me which one you want explained.",
            None,
        )

    if any(term in normalized for term in ("missing", "duplicate", "quality", "clean")):
        missing_columns = frame.isna().sum()
        missing_columns = missing_columns[missing_columns > 0].sort_values(ascending=False)
        missing_text = (
            ", ".join(
                f"{column}: {int(count):,}"
                for column, count in missing_columns.head(8).items()
            )
            if not missing_columns.empty
            else "none"
        )
        return (
            f"In {source_name}, across {scope}, I found {missing:,} gaps and "
            f"{duplicates:,} repeated readings. Gaps appear in: {missing_text}. "
            "That tells you where the picture is incomplete. It does not judge a reading by itself.",
            None,
        )

    numeric = frame.select_dtypes(include="number")
    details = []
    if not numeric.empty:
        for column in numeric.columns[:6]:
            values = numeric[column].dropna()
            if not values.empty:
                details.append(
                    f"{column}: mean {values.mean():,.2f}, median {values.median():,.2f}"
                )
    numeric_summary = (
        " Typical values: " + "; ".join(details) + "."
        if details
        else ""
    )
    sample_note = " This is a bounded sample, not the full picture." if sampled else ""
    return (
        f"From {source_name}, I looked at {scope}. "
        f"There are {missing:,} gaps and {duplicates:,} repeated readings."
        + numeric_summary
        + sample_note,
        None,
    )
