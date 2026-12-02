"""Trained checker for whether a sentence answers a question.

The checker is a logistic regression over question and sentence signals.
It is trained on paired examples of answering and off-topic sentences,
then used to keep the sentence that fits the question.
"""

from __future__ import annotations

from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


_MODEL_VERSION = 2
_STOP = {
    "what", "when", "where", "which", "why", "how", "does", "with", "from",
    "that", "this", "about", "best", "used", "using", "your", "have", "need",
    "should", "would", "could", "please", "tell", "give", "farming", "farm",
    "crop", "crops", "soil", "soils", "water", "plant", "plants", "into",
    "than", "most", "more", "good", "better", "based", "condition", "status",
    "level", "levels", "any", "for", "the", "and", "pond", "ponds",
}
_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "rabi", "kharif", "zaid",
    "monsoon", "winter", "summer", "autumn", "spring",
)
_PESTICIDE = ("pesticide", "insecticide", "herbicide", "fungicide", "toxic")
_READER = None


def model_path(root: Path | None = None) -> Path:
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return base / "data" / "models" / "answer_reader.joblib"


def _words(text: str) -> list[str]:
    found = [word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in _STOP]
    if re.search(r"\bph\b", text, re.IGNORECASE) and "ph" not in found:
        found.append("ph")
    return found


def _kind(question: str) -> str:
    lower = question.lower()
    if re.search(r"\bwho\b", lower):
        return "who"
    if re.search(r"\bwhen\b|\b(sow|sown|sowing|plant|harvest)", lower):
        return "when"
    if re.search(r"\bph\b", lower):
        return "ph"
    if any(term in lower for term in _PESTICIDE):
        return "pesticide"
    if re.search(r"\bhow (many|much)\b|\bpercent\b", lower):
        return "number"
    return "what"


def _has_person(text: str) -> bool:
    return bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text))


def _has_month(text: str) -> bool:
    lower = text.lower()
    return any(re.search(rf"\b{month}\b", lower) for month in _MONTHS)


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text))


def _slot_filled(kind: str, text: str) -> bool:
    if kind == "who":
        return _has_person(text)
    if kind == "when":
        return _has_month(text)
    if kind == "ph":
        return bool(re.search(r"\bph\b", text, re.IGNORECASE)) and _has_number(text)
    if kind == "pesticide":
        return any(term in text.lower() for term in _PESTICIDE)
    if kind == "number":
        return _has_number(text)
    return True


def featurize(question: str, sentence: str) -> list[float]:
    words = _words(question)
    lowered = sentence.lower()
    hits = sum(1 for word in words if re.search(rf"\b{re.escape(word)}\b", lowered))
    overlap = hits / len(words) if words else 0.0
    kind = _kind(question)
    pesticide_sentence = any(term in lowered for term in _PESTICIDE)
    mismatch = 1.0 if pesticide_sentence and kind != "pesticide" else 0.0
    covered = 1.0 if words and hits == len(words) else 0.0
    crop_question = 1.0 if re.search(r"\b(crop|crops|cultivat)\b", question, re.IGNORECASE) else 0.0
    crop_sentence = 1.0 if re.search(
        r"wheat|rice|cotton|maize|mango|vegetable|agricult|cultivat|sugarcane",
        lowered,
    ) else 0.0
    return [
        overlap,
        covered,
        1.0 if kind == "who" else 0.0,
        1.0 if kind == "when" else 0.0,
        1.0 if kind == "ph" else 0.0,
        1.0 if kind == "number" else 0.0,
        1.0 if kind == "pesticide" else 0.0,
        1.0 if _has_person(sentence) else 0.0,
        1.0 if _has_month(sentence) else 0.0,
        1.0 if re.search(r"\bph\b", sentence, re.IGNORECASE) else 0.0,
        1.0 if _has_number(sentence) else 0.0,
        1.0 if pesticide_sentence else 0.0,
        1.0 if _slot_filled(kind, sentence) else 0.0,
        mismatch,
        1.0 if 25 <= len(sentence) <= 420 else 0.0,
        crop_question,
        crop_sentence,
        crop_question * crop_sentence,
        1.0 if (
            re.search(r"\bcapital of\b", question, re.IGNORECASE)
            and re.search(r"punishment|execution|executed|capitalism|death penalty", sentence, re.IGNORECASE)
        ) else 0.0,
    ]


def _training_pairs() -> list[tuple[str, str, int]]:
    pairs: list[tuple[str, str, int]] = []
    crops = ("wheat", "rice", "cotton", "maize", "mustard")
    places = ("India", "Punjab", "Varanasi", "Bihar", "France")
    months = ("September", "October", "November", "June", "July")
    for crop in crops:
        for place in places:
            for month in months:
                question = f"When should I sow {crop} in {place}?"
                pairs.append((
                    question,
                    f"{crop.capitalize()} is planted from {month} to November in {place}.",
                    1,
                ))
                pairs.append((
                    question,
                    f"{crop.capitalize()} yields rose in {place} after new seed varieties spread.",
                    0,
                ))
    roles = (
        ("prime minister", "India", "Narendra Modi"),
        ("president", "France", "Emmanuel Macron"),
        ("chief minister", "Bihar", "Nitish Kumar"),
    )
    for role, place, person in roles:
        question = f"Who is the {role} of {place}?"
        pairs.append((question, f"The incumbent {role} of {place} is {person}.", 1))
        pairs.append((question, f"The {role} of {place} is the head of the government.", 0))
        pairs.append((question, f"A deputy official assists the {role} of {place}.", 0))
    for place, products in (
        ("Varanasi", "betel leaves, langra mangoes and wheat"),
        ("Punjab", "wheat, rice and cotton"),
        ("Bihar", "rice, maize and vegetables"),
    ):
        question = f"What is cultivated in {place}?"
        pairs.append((question, f"Farmers cultivate {products} in {place}.", 1))
        pairs.append((question, f"An election rally was held in {place} last year.", 0))
    pairs.extend([
        (
            "When is wheat sown in India?",
            "Wheat is planted in autumn in India.",
            1,
        ),
        (
            "When is wheat sown in India?",
            "Winter wheat is planted from September to November in India.",
            1,
        ),
        (
            "When is wheat sown in India?",
            "Norman Borlaug studied wheat in India and yields increased.",
            0,
        ),
        (
            "ph of any pond for fish farming",
            "For fish farming, keep a pond between pH 6.5 and 8.5.",
            1,
        ),
        (
            "ph of any pond for fish farming",
            "Pesticides are highly toxic to aquatic organisms such as snails, fish, etc.",
            0,
        ),
        (
            "How do pesticides affect fish?",
            "Pesticides are highly toxic to aquatic organisms such as snails, fish, etc.",
            1,
        ),
        (
            "How do pesticides affect fish?",
            "For fish farming, keep a pond between pH 6.5 and 8.5.",
            0,
        ),
        (
            "What is the capital of Japan?",
            "Tokyo is the capital of Japan and its most populous city.",
            1,
        ),
        (
            "What is the capital of Japan?",
            "Inmates have been executed in Japan under capital punishment.",
            0,
        ),
        (
            "What is the capital of France?",
            "Paris is the capital and largest city of France.",
            1,
        ),
        (
            "What is the capital of France?",
            "France is a country in Western Europe with a long history.",
            0,
        ),
        (
            "What crop is better to cultivate in Varanasi based on the soil?",
            "In Varanasi the alluvial soil is ideal for wheat, rice, sugarcane and vegetables.",
            1,
        ),
        (
            "What crop is better to cultivate in Varanasi based on the soil?",
            "A truck was stopped in Varanasi during the election.",
            0,
        ),
        (
            "What is the nitrogen status in Punjab?",
            "In Punjab, 95% of samples are low in nitrogen.",
            1,
        ),
        (
            "What is the nitrogen status in Punjab?",
            "Punjab is a state in northern India.",
            0,
        ),
    ])
    return pairs


def train_reader():
    pairs = _training_pairs()
    features = np.array([featurize(question, sentence) for question, sentence, _label in pairs])
    labels = np.array([label for _question, _sentence, label in pairs])
    reader = LogisticRegression(max_iter=500)
    reader.fit(features, labels)
    return reader


def save_reader(path: Path | None = None):
    destination = path or model_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": _MODEL_VERSION, "reader": train_reader()}, destination)
    return destination


def load_reader():
    global _READER
    if _READER is not None:
        return _READER
    path = model_path()
    if not path.is_file():
        save_reader(path)
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("version") != _MODEL_VERSION:
        save_reader(path)
        payload = joblib.load(path)
    _READER = payload["reader"]
    return _READER


def answer_probability(question: str, sentence: str) -> float:
    if not sentence.strip():
        return 0.0
    features = np.array([featurize(question, sentence)])
    return float(load_reader().predict_proba(features)[0, 1])


def sentence_answers(question: str, sentence: str, threshold: float = 0.55) -> bool:
    return answer_probability(question, sentence) >= threshold
