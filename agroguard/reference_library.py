"""Answer from the private reference files when a question matches them.

The files stay out of the interface. A reply names the dataset, never its path.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

SOIL_SOURCE = "Soil Health Card, RKVY cycle 2026-27"
PAPER_SOURCE = "Pesticides’ mode of action on aquatic life (Toxicology Reports, 2024)"

_SOIL_FILE = "soil_health_card_rkvy_2026_27.csv"
_PAPER_FILE = "pesticides_aquatic_life.pdf"

_STATES = (
    ("andaman and nicobar", "ANDAMAN & NICOBAR"),
    ("andaman", "ANDAMAN & NICOBAR"),
    ("andhra pradesh", "ANDHRA PRADESH"),
    ("andhra", "ANDHRA PRADESH"),
    ("arunachal pradesh", "ARUNACHAL PRADESH"),
    ("arunachal", "ARUNACHAL PRADESH"),
    ("assam", "ASSAM"),
    ("bihar", "BIHAR"),
    ("chhattisgarh", "CHHATTISGARH"),
    ("chattisgarh", "CHHATTISGARH"),
    ("delhi", "DELHI"),
    ("goa", "GOA"),
    ("gujarat", "GUJARAT"),
    ("himachal pradesh", "HIMACHAL PRADESH"),
    ("himachal", "HIMACHAL PRADESH"),
    ("jammu and kashmir", "JAMMU & KASHMIR"),
    ("jammu", "JAMMU & KASHMIR"),
    ("kashmir", "JAMMU & KASHMIR"),
    ("jharkhand", "JHARKHAND"),
    ("karnataka", "KARNATAKA"),
    ("kerala", "KERALA"),
    ("madhya pradesh", "MADHYA PRADESH"),
    ("maharashtra", "MAHARASHTRA"),
    ("odisha", "ODISHA"),
    ("orissa", "ODISHA"),
    ("puducherry", "PUDUCHERRY"),
    ("pondicherry", "PUDUCHERRY"),
    ("punjab", "PUNJAB"),
    ("rajasthan", "RAJASTHAN"),
    ("sikkim", "SIKKIM"),
    ("tamil nadu", "TAMIL NADU"),
    ("tamilnadu", "TAMIL NADU"),
    ("telangana", "TELANGANA"),
    ("tripura", "TRIPURA"),
    ("uttar pradesh", "UTTAR PRADESH"),
    ("uttarakhand", "UTTARAKHAND"),
    ("west bengal", "WEST BENGAL"),
    ("u.p.", "UTTAR PRADESH"),
    ("m.p.", "MADHYA PRADESH"),
)

_NUTRIENTS = (
    ("organic carbon", "OC", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("nitrogen", "N", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("phosphorus", "P", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("phosphate", "P", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("potassium", "K", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("potash", "K", ("High", "Medium", "Low"), ("high", "medium", "low")),
    ("sulphur", "S", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("sulfur", "S", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("iron", "Fe", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("zinc", "Zn", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("copper", "Cu", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("boron", "B", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("manganese", "Mn", ("Sufficient", "Deficient"), ("sufficient", "deficient")),
    ("ph", "P H", ("Alkaline", "Acidic", "Neutral"), ("alkaline", "acidic", "neutral")),
    ("salinity", "EC", ("Non Saline", "Saline"), ("non-saline", "saline")),
    ("saline", "EC", ("Non Saline", "Saline"), ("non-saline", "saline")),
)

_PAPER_TOPICS = (
    "pesticide", "pesticides", "insecticide", "herbicide", "fungicide",
    "acetylcholinesterase", "biomagnification", "organophosphate",
)
_PAPER_TERMS = _PAPER_TOPICS + (
    "aquatic", "fish", "snail", "toxicity", "toxic", "runoff", "biomonitoring",
)

_STOP = {
    "what", "when", "where", "which", "why", "how", "does", "with", "from",
    "that", "this", "about", "have", "been", "into", "your", "their", "than",
    "most", "more", "least", "highest", "lowest", "state", "states", "level",
    "levels", "status", "sample", "samples", "card", "cards",
}


_NOT_A_COUNT = re.compile(
    r"\b(why|cause|causes|caused|problem|problems|effect|effects|affect|affects|"
    r"harm|harmful|impact|impacts|should|ideal|recommended|recommend|happens)\b"
)


def _wants_soil_count(text: str) -> bool:
    """Soil Health Card counts answer a place, a rank, or an explicit status question."""
    if _NOT_A_COUNT.search(text):
        return False
    if _find_state(text):
        return True
    return bool(re.search(
        r"\b(status|sample|samples|percent|percentage|deficient|sufficient|"
        r"highest|lowest|most|least|which|india|national|overall|across|country)\b",
        text,
    ))


def answer_from_reference(root: Path, question: str) -> str | None:
    text = _normalize(question)
    soil = _soil_answer(root, question) if _wants_soil_count(text) else None
    paper = _paper_answer(root, question)
    if soil and paper:
        return soil[1] if soil[0] >= paper[0] else paper[1]
    if soil:
        return soil[1]
    if paper:
        return paper[1]
    return None


def _normalize(question: str) -> str:
    text = question.lower().replace("&", " and ")
    text = text.replace("u.p.", " uttar pradesh ").replace("m.p.", " madhya pradesh ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _soil_answer(root: Path, question: str) -> tuple[int, str] | None:
    frame = _load_soil(root)
    if frame is None or frame.empty:
        return None
    text = _normalize(question)
    state = _find_state(text)
    nutrient = _find_nutrient(text)
    if state is None and nutrient is None:
        return None
    ranking = bool(re.search(r"\b(which|highest|most|largest|lowest|least)\b", text))
    if ranking and nutrient is not None and state is None:
        answer = _ranked_nutrient(frame, text, nutrient)
        return (8, answer) if answer else None
    if state is not None and nutrient is not None:
        row = frame.loc[frame["State"] == state]
        if row.empty:
            return None
        return 9, _nutrient_sentence(row.iloc[0], state, nutrient) + _source(SOIL_SOURCE)
    if state is not None:
        row = frame.loc[frame["State"] == state]
        if row.empty:
            return None
        return 6, _state_snapshot(row.iloc[0], state) + _source(SOIL_SOURCE)
    if nutrient is not None and re.search(r"\b(india|national|overall|across|country|soil)\b", text):
        return 5, _national_nutrient(frame, nutrient) + _source(SOIL_SOURCE)
    return None


def _paper_answer(root: Path, question: str) -> tuple[int, str] | None:
    text = _normalize(question)
    if not any(term in text for term in _PAPER_TOPICS):
        return None
    paragraphs = _paper_paragraphs(root)
    if not paragraphs:
        return None
    words = [word for word in re.findall(r"[a-z]{4,}", text) if word not in _STOP]
    best_score = 0
    best = ""
    for paragraph in paragraphs:
        score = sum(1 for word in words if re.search(rf"\b{re.escape(word)}\b", paragraph, re.IGNORECASE))
        score += sum(
            2 for term in _PAPER_TERMS
            if term in text and re.search(rf"\b{re.escape(term)}\b", paragraph, re.IGNORECASE)
        )
        if score > best_score:
            best_score = score
            best = paragraph
    if best_score < 2 or not best:
        return None
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", best) if part.strip()]
    chosen = sentences[:3] if sentences else [best]
    body = " ".join(chosen)
    return best_score, body + _source(PAPER_SOURCE)


def _source(name: str) -> str:
    return f"\n\nSource: {name}."


def _find_state(text: str) -> str | None:
    padded = f" {text} "
    for alias, state in sorted(_STATES, key=lambda item: len(item[0]), reverse=True):
        if f" {alias} " in padded:
            return state
    if re.search(r"\bup\b", text):
        return "UTTAR PRADESH"
    if re.search(r"\bmp\b", text):
        return "MADHYA PRADESH"
    return None


def _find_nutrient(text: str) -> tuple[str, str, tuple[str, ...], tuple[str, ...]] | None:
    padded = f" {text} "
    for name, prefix, columns, labels in _NUTRIENTS:
        if f" {name} " in padded:
            return name, prefix, columns, labels
    return None


def _cell(row: pd.Series, prefix: str, column: str) -> int:
    key = f"{prefix}_{column}"
    value = row.get(key, 0)
    try:
        if pd.isna(value):
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def _counts(row: pd.Series, nutrient: tuple[str, str, tuple[str, ...], tuple[str, ...]]) -> list[tuple[str, int]]:
    _name, prefix, columns, labels = nutrient
    return [(label, _cell(row, prefix, column)) for column, label in zip(columns, labels)]


def _nutrient_sentence(row: pd.Series, state: str, nutrient: tuple) -> str:
    name = nutrient[0]
    pairs = _counts(row, nutrient)
    total = sum(count for _label, count in pairs)
    place = _title_state(state)
    if total <= 0:
        return f"{place} has no {name} samples in the Soil Health Card records for 2026-27."
    lead_label, lead_count = max(pairs, key=lambda item: item[1])
    share = lead_count / total * 100
    detail = ", ".join(f"{count:,} {label}" for label, count in pairs)
    if name == "ph":
        return (
            f"In {place}, {share:.0f}% of Soil Health Card samples are {lead_label} "
            f"({detail})."
        )
    if name in {"salinity", "saline"}:
        return (
            f"In {place}, {share:.0f}% of Soil Health Card samples are {lead_label} "
            f"({detail})."
        )
    return (
        f"In {place}, {share:.0f}% of Soil Health Card samples are {lead_label} in {name} "
        f"({detail})."
    )


def _state_snapshot(row: pd.Series, state: str) -> str:
    place = _title_state(state)
    lines = [f"Soil Health Card readings for {place} in 2026-27:"]
    for name in ("nitrogen", "phosphorus", "potassium", "zinc", "ph"):
        nutrient = next(item for item in _NUTRIENTS if item[0] == name)
        lines.append(_nutrient_sentence(row, state, nutrient))
    return "\n".join(lines)


def _national_nutrient(frame: pd.DataFrame, nutrient: tuple) -> str:
    name = nutrient[0]
    totals: dict[str, int] = {}
    for label, _count in _counts(frame.iloc[0], nutrient):
        totals[label] = 0
    for _index, row in frame.iterrows():
        for label, count in _counts(row, nutrient):
            totals[label] = totals.get(label, 0) + count
    total = sum(totals.values())
    if total <= 0:
        return f"The Soil Health Card records do not include {name} samples for 2026-27."
    lead_label, lead_count = max(totals.items(), key=lambda item: item[1])
    share = lead_count / total * 100
    detail = ", ".join(f"{count:,} {label}" for label, count in totals.items())
    if name in {"ph", "salinity", "saline"}:
        return (
            f"Across the Soil Health Card samples for 2026-27, {share:.0f}% are {lead_label} "
            f"({detail})."
        )
    return (
        f"Across the Soil Health Card samples for 2026-27, {share:.0f}% are {lead_label} in {name} "
        f"({detail})."
    )


def _ranked_nutrient(frame: pd.DataFrame, question: str, nutrient: tuple) -> str | None:
    name, _prefix, _columns, labels = nutrient
    problem = next((label for label in labels if label in {"low", "deficient", "acidic", "saline"}), labels[-1])
    if re.search(r"\b(deficien\w*|low|acidic|saline)\b", question):
        target = problem
    elif re.search(r"\b(sufficient|alkaline|neutral)\b", question) or re.search(r"\bhigh\b", question):
        target = next((label for label in labels if label in {"high", "sufficient", "alkaline", "neutral"}), labels[0])
    else:
        target = problem
    lowest = bool(re.search(r"\b(lowest|least)\b", question))
    scored: list[tuple[float, int, str]] = []
    for _index, row in frame.iterrows():
        pairs = dict(_counts(row, nutrient))
        total = sum(pairs.values())
        if total < 100:
            continue
        count = pairs.get(target, 0)
        share = count / total
        scored.append((share, count, str(row["State"])))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=not lowest)
    share, count, state = scored[0]
    place = _title_state(state)
    direction = "lowest" if lowest else "highest"
    return (
        f"{place} has the {direction} share of Soil Health Card samples that are {target} "
        f"in {name}: {count:,} samples, {share * 100:.0f}% of its tested samples."
        + _source(SOIL_SOURCE)
    )


def _title_state(state: str) -> str:
    return " ".join(part.capitalize() if part != "&" else "&" for part in state.split())


def _reference_dir(root: Path) -> Path:
    return Path(root) / "data" / "reference"


@lru_cache(maxsize=4)
def _load_soil(root: Path) -> pd.DataFrame | None:
    path = _reference_dir(root) / _SOIL_FILE
    if not path.is_file():
        return None
    frame = pd.read_csv(path, skiprows=1)
    if "State" not in frame.columns:
        return None
    frame["State"] = frame["State"].astype(str).str.strip()
    return frame


@lru_cache(maxsize=4)
def _paper_paragraphs(root: Path) -> tuple[str, ...]:
    path = _reference_dir(root) / _PAPER_FILE
    if not path.is_file():
        return ()
    try:
        from pypdf import PdfReader
    except ImportError:
        return ()
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        raw = raw.replace("\u00ad", "")
        raw = re.sub(r"(\w)-\s+(\w)", r"\1\2", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        if raw:
            pages.append(raw)
    text = " ".join(pages)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if len(part.strip()) > 40]
    return tuple(sentences)
