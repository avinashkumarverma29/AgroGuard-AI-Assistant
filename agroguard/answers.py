"""Choose a direct answer for a user question.

Workspace status stays local. Questions about farming, crops, water, or
practice are answered from a public source instead of a table summary.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from agroguard.assistant import is_explicit_record_request

Route = str

_STATUS_PHRASES = (
    "how is soil",
    "how is the soil",
    "soil health looking",
    "how steady",
    "how is the water",
    "how is water",
    "what should i watch",
    "soil balance",
    "water stability",
    "regional picture",
)

_HELP_PHRASES = (
    "what can you do",
    "what can you help",
    "how do i use",
    "capabilities",
)

_DATA_TERMS = (
    "column",
    "columns",
    "missing value",
    "missing cell",
    "duplicate",
    "data quality",
    "summarize this",
    "summarize the data",
    "summarize the dataset",
    "schema",
    "headers",
)

_INSTRUCTION_RE = re.compile(
    r"\b(how do i|how to|how can i|what is|what are|why|when|which|where|best|fertili[sz]er|crop|pest|disease|seed|irrigat)\b",
    re.IGNORECASE,
)

_USER_AGENT = "AgroGuardAI/1.0 (agriculture assistant; local educational app)"
_ALLOWED_HOSTS = {"en.wikipedia.org", "en.m.wikipedia.org"}
GREETING_REPLY = "Hello, I'm AgroGuard AI assistant. How may I help you today!"
OUT_OF_SCOPE_REPLY = (
    "I'm AGROGUARD AI, an agriculture and environmental intelligence assistant. "
    "I primarily help with soil health, water quality, fertilizer management, "
    "fish farming, and sustainable agriculture. Please ask me something related to these topics."
)
HELP_REPLY = (
    "I help with soil health, water quality, fertilizer management, fish farming, "
    "and sustainable agriculture. Name a crop, a nutrient, a pond reading, or a farming practice."
)

_DOMAIN_RE = re.compile(
    r"\b(?:soils?|ph|fertili[sz]\w*|nutrients?|nitrogen|phosphorus|potassium|potash|"
    r"zinc|iron|boron|manganese|copper|sulphur|sulfur|manure|compost|urea|npk|"
    r"ponds?|fish|aquaculture|chestnuts?|crops?|wheat|rice|maize|cotton|mustard|"
    r"sows?|sown|sowing|harvest\w*|pesticides?|insecticides?|herbicides?|fungicides?|"
    r"irrigat\w*|sustainab\w*|pollut\w*|farms?|farming|farmers?|waters?|oxygen|"
    r"salinity|saline|yields?|cultivat\w*|blights?|pests?|aphids?|diseases?|rust|"
    r"insects?|seeds?|kharif|rabi|zaid|monsoon|livestock|cattle|dairy|organic|"
    r"erosion|droughts?|floods?|climate|runoff|aquatic|environments?|agronom\w*|"
    r"agriculture|photosynthesis|chlorophyll|liming|tillage|greenhouses?|"
    r"vegetables?|sugarcane|mango|betel|weeds?|mulch\w*)\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|helo+|hola|namaste|yo|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"how\s+are\s+you|how'?s\s+it\s+going|what'?s\s+up)"
    r"(?:\s+(?:there|agroguard|ag))?"
    r"[!.,?\s]*$",
    re.IGNORECASE,
)


def is_agriculture_question(question: str) -> bool:
    return bool(_DOMAIN_RE.search(question))


def route_question(question: str) -> Route:
    """Return greeting, records, status, or web."""
    text = " ".join(question.lower().split())
    if _GREETING_RE.match(text):
        return "greeting"
    if is_explicit_record_request(question) or any(term in text for term in _DATA_TERMS):
        return "records"
    if any(phrase in text for phrase in _HELP_PHRASES):
        return "status"
    if _INSTRUCTION_RE.search(text):
        return "web"
    if _is_workspace_status(text):
        return "status"
    return "web"


_STATUS_EXTRA = {
    "looking", "today", "now", "here", "please", "currently", "right",
    "the", "a", "an", "my", "our", "this", "overall", "is", "are",
    "health", "water", "soil", "doing", "lately",
}


def _is_workspace_status(text: str) -> bool:
    """True only for a general workspace check, not a named crop, place, or practice."""
    for phrase in _STATUS_PHRASES:
        index = text.find(phrase)
        if index < 0:
            continue
        before = re.findall(r"[a-z0-9]+", text[:index])
        after = re.findall(r"[a-z0-9]+", text[index + len(phrase):])
        if all(word in _STATUS_EXTRA for word in before + after):
            return True
    return False


def first_sentences(text: str, limit: int = 3) -> str:
    cleaned = " ".join(html.unescape(text).split())
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    if not cleaned:
        return ""
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    if not parts:
        return cleaned[:700].rstrip()
    return " ".join(parts[:limit])


def format_sourced_answer(extract: str, title: str, url: str) -> str:
    parts = _sentences(extract)
    if len(parts) > 1 and len(parts[-1].split()) < 5:
        parts = parts[:-1]
    answer = first_sentences(" ".join(parts), 2)
    if answer and answer[0].islower():
        answer = answer[0].upper() + answer[1:]
    if not answer:
        return (
            "I couldn't find a clear public answer for that. "
            "Try naming the crop, the place, or the problem more specifically."
        )
    lines = [answer, "", f"Source: {title}"]
    safe = _safe_url(url) or _public_https(url)
    if safe:
        lines.append(safe)
    lines.append("This is a public reference. Confirm it for your own field before you change a practice.")
    return "\n".join(lines)


_ANSWER_CACHE: dict[str, str] = {}

_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "rabi", "kharif", "zaid",
    "monsoon", "winter", "summer", "autumn", "spring",
)
_NUTRIENTS = ("urea", "nitrogen", "phosphorus", "potash", "potassium", "npk", "fertili", "manure")
_CONTROL = ("spray", "insecticide", "fungicide", "control", "neem", "pesticide")


def answer_from_web(question: str) -> str:
    if not is_agriculture_question(question):
        return OUT_OF_SCOPE_REPLY
    key = " ".join(question.lower().split())
    cached = _ANSWER_CACHE.get(key)
    if cached:
        return cached
    found = None
    try:
        found = _wikipedia_answer(question)
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
        found = None
    if found is None:
        try:
            found = _duckduckgo_answer(question)
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
            found = None
    if found is None:
        try:
            found = _duckduckgo_web_answer(question)
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
            found = None
    if found is None or not _on_topic(question, found["extract"], found.get("title", "")) or not _answers_when(question, found["extract"]):
        return (
            "I couldn't find a reliable public source for that. "
            "Try rephrasing the question and I will look it up again."
        )
    answer = format_sourced_answer(found["extract"], found["title"], found["url"])
    _ANSWER_CACHE[key] = answer
    return answer


def _safe_url(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme == "https" and parsed.netloc in _ALLOWED_HOSTS and parsed.path.startswith("/wiki/"):
        return urllib.parse.urlunparse(parsed)
    return None


def _public_https(url: str) -> str | None:
    parsed = urllib.parse.urlparse(html.unescape(url.strip()))
    host = parsed.netloc.lower()
    if parsed.scheme != "https" or not host or parsed.username or host.endswith("duckduckgo.com"):
        return None
    return urllib.parse.urlunparse(parsed)


def _fetch_text(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html",
        },
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        return response.read().decode("utf-8", "replace")


def _fetch_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(1.5)
                continue
            raise
    if not isinstance(payload, dict):
        raise ValueError("Public source did not return an object.")
    return payload


_GENERIC_WORDS = {
    "crop", "crops", "soil", "soils", "water", "plant", "plants", "farm",
    "farming", "agriculture", "cultivate", "cultivation", "cultivated",
    "grow", "growing", "grown", "based", "better", "best", "good",
    "condition", "conditions", "status", "level", "levels", "using",
    "through", "about", "tell", "please", "make", "does", "have", "from",
    "with", "that", "this", "what", "when", "where", "which", "your",
    "their", "into", "than", "most", "more", "need", "should", "would",
    "could", "used", "give", "help", "looking", "watch",
    "problem", "problems", "effect", "effects", "affect", "affects",
    "impact", "impacts", "cause", "causes",
}


def _keywords(question: str) -> list[str]:
    stop = {
        "what", "when", "where", "which", "why", "how", "does", "with", "from",
        "that", "this", "about", "best", "used", "using", "your", "have", "need",
        "should", "would", "could", "please", "tell", "give", "farming", "farm",
    }
    return [word for word in re.findall(r"[a-z]{4,}", question.lower()) if word not in stop]


def _distinctive_words(question: str) -> list[str]:
    return [word for word in _keywords(question) if word not in _GENERIC_WORDS]


def _covers(text: str, words: list[str]) -> bool:
    if not words:
        return bool(text.strip())
    hits = sum(1 for word in words if _contains_word(text, word))
    if len(words) <= 2:
        return hits == len(words)
    return hits >= max(2, (len(words) + 1) // 2)


_ACTION_WORDS = {
    "sow", "sown", "sowing", "sows", "plant", "planted", "planting",
    "harvest", "harvested", "harvesting",
}


def _subject_terms(question: str) -> list[str]:
    lower = question.lower()
    terms: list[str] = []
    if re.search(r"\b(crop|crops|cultivat|grow|agricult)\b", lower):
        terms.extend([
            "agricult", "crop", "wheat", "rice", "sugarcane", "mango",
            "vegetable", "cultivat", "grown", "harvest",
        ])
    if re.search(r"\bsoils?\b", lower):
        terms.extend(["soil", "alluvial", "fertile"])
    return terms


def _has_term(text: str, term: str) -> bool:
    """Match a subject stem at a word start, so 'rice' does not match 'thrice'."""
    return re.search(rf"\b{re.escape(term)}", text, re.IGNORECASE) is not None


def _mentions_subject(question: str, text: str) -> bool:
    terms = _subject_terms(question)
    if not terms:
        return True
    return any(_has_term(text, term) for term in terms)


def _sense_conflict(question: str, text: str) -> bool:
    if re.search(r"\bcapital of\b", question, re.IGNORECASE):
        return bool(re.search(
            r"\b(punishment|execution|executed|capitalism|death penalty)\b",
            text,
            re.IGNORECASE,
        ))
    if "water chestnut" in question.lower():
        lowered = text.lower()
        return not any(name in lowered for name in (
            "water chestnut", "trapa", "singhara", "water caltrop", "eleocharis",
        ))
    return False


def _asked_term(question: str) -> str:
    match = re.search(r"\bwhat is(?: an?| the)?\s+(.+)", question, re.IGNORECASE)
    if not match:
        return ""
    term = re.sub(r"[^A-Za-z0-9 \-]", "", match.group(1)).strip()
    return term


_GENERIC_HEADS = {
    "season", "farming", "farm", "crop", "crops", "water", "soil", "plant",
    "plants", "agriculture", "level", "levels", "problem", "practice",
}


def _definition_term(question: str) -> str:
    term = _asked_term(question)
    if not term:
        return ""
    term = re.sub(r"^(?:the|an|a)\s+", "", term, flags=re.IGNORECASE).strip()
    term = re.split(
        r"\b(?:in|for|of|on|with|during|from)\b",
        term,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return " ".join(term.split())


def _definition_candidates(term: str) -> list[str]:
    words = term.split()
    candidates = [term]
    if words and words[0].lower() not in _GENERIC_HEADS and words[0].lower() != term.lower():
        candidates.append(words[0])
    if len(words) == 1 and words[0].lower().endswith("ing") and len(words[0]) > 6:
        stem = words[0][:-3].lower()
        if len(stem) >= 4 and stem not in candidates:
            candidates.append(stem)
    if len(words) > 1:
        rest = " ".join(words[1:])
        if rest.lower() not in _GENERIC_HEADS and rest not in candidates:
            candidates.append(rest)
    return candidates


def _direct_sentence(question: str, sentences: list[str]) -> str:
    lower = question.lower()
    place = re.search(r"\bcapital of(?: the)?\s+([a-z][a-z \-]*)", lower)
    if place:
        name = place.group(1).strip()
        for sentence in sentences:
            if _sense_conflict(question, sentence):
                continue
            if name and not _contains_word(sentence, name.split()[-1]):
                continue
            if re.search(r"\bcapital\b", sentence, re.IGNORECASE) and re.search(r"\b(is|was)\b", sentence, re.IGNORECASE):
                return sentence
        return ""
    term = _definition_term(question)
    if not term or re.search(r"\b(capital|status|difference|nitrogen|ph)\b", lower):
        return ""
    backup = ""
    wants_fertilizer = "fertil" in lower
    if wants_fertilizer:
        for sentence in sentences:
            if re.search(r"\b(word|latin|greek|french|etymolog)\b", sentence, re.IGNORECASE):
                continue
            if re.search(r"fertil", sentence, re.IGNORECASE):
                return sentence
    for name in _definition_candidates(term):
        pattern = rf"\b{re.escape(name)}\b(?:\s+\w+){{0,4}}\s+(?:is|are)\b"
        primary = ""
        secondary = ""
        for sentence in sentences:
            if not re.search(pattern, sentence, re.IGNORECASE):
                continue
            if re.search(r"\b(word|latin|greek|french|etymolog)\b", sentence, re.IGNORECASE):
                continue
            if wants_fertilizer and not re.search(r"fertil", sentence, re.IGNORECASE):
                backup = backup or sentence
                continue
            starts = re.match(
                rf"(?:the\s+|an?\s+)?{re.escape(name)}\b",
                sentence,
                re.IGNORECASE,
            )
            aside = re.search(
                rf"\b{re.escape(name)}\b(?:\s+\w+){{0,4}}\s+(?:is|are)\s+(?:also|often|still|then)\b",
                sentence,
                re.IGNORECASE,
            )
            if starts and not aside and not primary:
                primary = sentence
            elif not secondary:
                secondary = sentence
        if primary:
            return primary
        if secondary:
            return secondary
    return backup


def _explains_problem(question: str, text: str) -> bool:
    if not re.search(r"\b(why|problem|harm|affect|effect|impact)\b", question, re.IGNORECASE):
        return True
    return bool(re.search(
        r"\b(because|reduces?|reduced|reducing|stress|toxic|osmotic|yield|growth|"
        r"damage|damages|prevents?|unable|difficult|inhibits?|wilt|uptake|"
        r"affect\w*|decreases?|limits?|productivity|infertil\w*|stunt\w*)\b",
        text,
        re.IGNORECASE,
    ))


def _on_topic(question: str, text: str, anchor: str = "") -> bool:
    blob = f"{anchor}. {text}".strip(" .")
    if _sense_conflict(question, blob) or not _explains_problem(question, text):
        return False
    if re.search(
        r"\b(a guide to|learn how to|learn about|click here|read more about|explore the|discover the|done right|years of fishing)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    if re.search(r"\b(diseases?|blights?|rusts?)\b", question, re.IGNORECASE) and re.search(
        r"\b(crops?|plants?|farming|wheat|rice|maize|cotton)\b",
        question,
        re.IGNORECASE,
    ):
        human = re.search(
            r"\b(neglected tropical|patients?|vaccines?|hospitals?|malaria)\b",
            blob,
            re.IGNORECASE,
        )
        plant = re.search(
            r"\b(plants?|crops?|fungi|fungus|pathogens?|blights?|rusts?|mildews?)\b",
            blob,
            re.IGNORECASE,
        )
        if human and not plant:
            return False
    if "water chestnut" in question.lower() and "water chestnut" in blob.lower():
        return bool(re.search(
            r"\b(grown|growing|cultivat\w*|ponds?|marshes?|paddy|paddies|aquatic|harvest\w*)\b",
            blob,
            re.IGNORECASE,
        ))
    if _asks_fish_food(question):
        if re.search(r"\b(palace|monaster\w*|suzhou|gyeongbok)\b", blob, re.IGNORECASE):
            return False
        return bool(
            re.search(r"\bfish\b", blob, re.IGNORECASE)
            and re.search(r"\b(feeds?|food|nutrition|plankton|diet|pellets?)\b", blob, re.IGNORECASE)
        )
    if _asks_pond_prep(question):
        if re.search(
            r"\b(palace|monaster\w*|suzhou|gyeongbok|pupil|legend|myth|fionn|cumhaill)\b",
            blob,
            re.IGNORECASE,
        ):
            return False
        return bool(
            re.search(r"\bponds?\b", blob, re.IGNORECASE)
            and re.search(r"\b(fish|aquaculture)\b", blob, re.IGNORECASE)
            and re.search(r"\b(stock\w*|drain\w*|liming|farm\w*|aquaculture)\b", blob, re.IGNORECASE)
        )
    term = _definition_term(question)
    if term:
        names = _definition_candidates(term)
        if not any(_contains_word(blob, name) for name in names):
            return False
        titled = anchor.lower() in {name.lower() for name in names}
        defines = bool(re.search(r"\b(is|are|means|used as|used for|refers to)\b", text, re.IGNORECASE))
        if titled and defines:
            return True
        if not defines:
            return False
        from agroguard.answer_model import sentence_answers
        return sentence_answers(question, blob)
    nouns = [word for word in _distinctive_words(question) if word not in _ACTION_WORDS]
    if _is_specific(question):
        runoff_question = bool(re.search(r"\b(runoff|pollut|leach)\b", question, re.IGNORECASE))
        if runoff_question:
            if not _fact_sentence(question, text):
                return False
            if not re.search(
                r"\b(is|are|caused|causes|occurs|results|enter|enters|stimulate)\b",
                text,
                re.IGNORECASE,
            ):
                return False
        elif not (_fact_sentence(question, text) or _fact_sentence(question, blob)):
            return False
        if nouns and not any(_contains_word(blob, word) for word in nouns) and not runoff_question:
            return False
    elif _asks_ph(question):
        if not _mentions_ph(text):
            return False
        wanted = [word for word in _distinctive_words(question) if word not in {"pond", "ponds"}]
        if wanted and not any(_contains_word(blob, word) for word in wanted):
            return False
    else:
        if not _covers(blob, _distinctive_words(question)):
            return False
        if not _mentions_subject(question, text):
            return False
    if _is_specific(question) or re.search(
        r"\b(why|problem|harm|affect|effect|impact)\b",
        question,
        re.IGNORECASE,
    ):
        return True
    from agroguard.answer_model import sentence_answers
    return sentence_answers(question, blob)


def _title_penalty(question: str, title: str) -> int:
    allowed = set(_keywords(question)) | _GENERIC_WORDS | {
        "india", "indian", "uttar", "pradesh", "district",
    }
    extras = [
        word for word in re.findall(r"[a-z]{3,}", title.lower())
        if word not in allowed and word not in {"the", "and", "for", "of"}
    ]
    return 6 * len(extras)


def _plain(value: object) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(value))).split())


def _asks_pond_prep(question: str) -> bool:
    lower = question.lower()
    return bool(re.search(r"\bprepar", lower) and re.search(r"\bponds?\b", lower))


def _asks_fish_food(question: str) -> bool:
    lower = question.lower()
    return bool(
        re.search(r"\b(fish|fishes|aquaculture)\b", lower)
        and re.search(r"\b(eat|eats|eaten|food|feed|feeds|feeding|diet)\b", lower)
    )


def _asks_control(question: str) -> bool:
    return bool(re.search(
        r"\b(control|treat|prevent|manage|spray|cure)\b",
        question,
        re.IGNORECASE,
    ))


def _asks_common_crop_disease(question: str) -> bool:
    """A general crop-disease question, not a named disease or a control request."""
    lower = question.lower()
    if _asks_control(question):
        return False
    if re.search(r"\b(rust|blight|mildew|wilt|smut|scab|mosaic|rot)\b", lower):
        return False
    return bool(
        re.search(r"\bdiseases?\b", lower)
        and re.search(r"\b(crops?|plants?|farming|agriculture|wheat|rice|maize|cotton)\b", lower)
    )


def _lookup_query(question: str) -> str:
    """Search the subject of a definition, and a compact query for a how/when question."""
    if "water chestnut" in question.lower():
        if re.search(r"cultivat|grow|farm", question, re.IGNORECASE):
            return "water chestnut cultivation"
        return "water chestnut"
    if _asks_common_crop_disease(question):
        return "plant disease"
    if _asks_fish_food(question):
        return "commercial fish feed"
    if _asks_pond_prep(question):
        return "fish pond aquaculture"
    if re.search(r"\bfertil", question, re.IGNORECASE) and re.search(
        r"\b(runoff|pollut|leach)\b", question, re.IGNORECASE
    ):
        return "nutrient pollution"
    term = _definition_term(question)
    if term:
        words = term.split()
        if len(words) == 2 and words[-1].lower() in {"fertilizer", "fertiliser", "manure"}:
            return f"{words[0]} nitrogen fertilizer"
        if len(words) == 1 and words[0].lower().endswith("ing") and len(words[0]) > 6:
            stem = words[0][:-3]
            if len(stem) >= 4:
                return stem
        return term
    return _search_query(question) or question


def _search_query(question: str) -> str:
    greetings = {"hello", "helo", "hola", "namaste"}
    words = [
        word for word in _distinctive_words(question)
        if word not in _ACTION_WORDS and word not in greetings
    ]
    lower = question.lower()
    if "water chestnut" in lower:
        for word in ("water", "chestnut"):
            if word not in words:
                words.insert(0, word)
    if re.search(r"\bcapital of\b", lower):
        place = re.search(r"\bcapital of(?: the)?\s+([a-z][a-z \-]*)", lower)
        name = place.group(1).strip() if place else ""
        return f"capital city of {name}".strip()
    if re.search(r"\bwhen\b|\b(sow|sown|sowing|plant|harvest)", lower):
        if re.search(r"\bharvest", lower):
            if "harvest" not in words:
                words.append("harvest")
        else:
            words.extend(word for word in ("sowing", "season") if word not in words)
    if re.search(r"\b(crop|cultivat|soil|agricult)\b", lower) and "crops" not in words:
        words.append("crops")
    if re.search(r"\bph\b", lower) and "ph" not in words:
        words.append("ph")
    if "fertil" in lower and "fertilizer" not in words:
        words.append("fertilizer")
    if re.search(r"\b(why|problem|harm|affect|effect|impact)\b", lower):
        words = [word for word in words if word not in {"problem", "problems", "affect", "effect"}]
        if "effect" not in words:
            words.append("effect")
    if re.search(r"\bsoils?\b", lower) and "soil" not in words:
        words.append("soil")
    if _asks_control(question) and any(
        word in lower for word in ("pest", "aphid", "disease", "blight", "rust", "insect")
    ):
        if "control" not in words:
            words.append("control")
    return " ".join(words) or question


_WEAK_TITLE = ("price", "history", "united states", "drill", "production in the")
_ORG_TITLE = re.compile(
    r"\b(limited|corporation|company|incorporated|laboratory|laboratories)\b",
    re.IGNORECASE,
)


def _answers_when(question: str, text: str) -> bool:
    """A when-question needs a calendar month, not only the name of a season."""
    if not re.search(r"\bwhen\b", question, re.IGNORECASE):
        return True
    return any(_contains_word(text, month) for month in _MONTHS[:12])


def _asks_ph(question: str) -> bool:
    return bool(re.search(r"\bph\b", question, re.IGNORECASE))


def _mentions_ph(text: str) -> bool:
    return bool(re.search(r"\bph\b", text, re.IGNORECASE))


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


def _is_specific(question: str) -> bool:
    lower = question.lower()
    return bool(
        re.search(r"\bwhen\b|\b(sow|sown|sowing|plant|harvest)", lower)
        or "fertil" in lower
        or any(word in lower for word in ("pest", "aphid", "disease", "blight", "rust", "insect"))
    )


def _fact_sentence(question: str, text: str) -> bool:
    lower_question = question.lower()
    if re.search(r"\bwhen\b|\b(sow|sown|sowing|plant|harvest)", lower_question):
        return bool(re.search(
            r"\b(sow|sows|sown|sowing|planted|planting|harvested|harvesting|grown|growing)\b",
            text,
            re.IGNORECASE,
        )) and any(
            _contains_word(text, word) for word in _MONTHS
        )
    if re.search(r"\b(runoff|pollut|leach)\b", lower_question):
        return bool(re.search(
            r"\b(runoff|pollut\w*|leach\w*|eutrophic\w*)\b",
            text,
            re.IGNORECASE,
        ))
    if "fertil" in lower_question:
        return any(_contains_word(text, word) for word in _NUTRIENTS)
    if any(word in lower_question for word in ("pest", "aphid", "disease", "blight", "rust", "insect")):
        if _asks_control(question):
            return any(_contains_word(text, word) for word in _CONTROL)
        return bool(re.search(
            r"\b(plants?|crops?|fungi|fungus|pathogens?|blights?|rusts?|mildews?|bacteria|viruses?)\b",
            text,
            re.IGNORECASE,
        ))
    return False


def _is_biography(text: str) -> bool:
    opening = first_sentences(text, 1)
    return bool(re.search(
        r"\bwas born\b|\bborn \d{4}\b|\bwas an? [A-Za-z]+ "
        r"(agronomist|scientist|biologist|politician|writer|economist|activist|engineer)\b",
        opening,
        re.IGNORECASE,
    ))


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _hit_score(question: str, title: str, snippet: str) -> int:
    score = 0
    if any(part in title.lower() for part in _WEAK_TITLE):
        score -= 12
    if title.lower() == _lookup_query(question).lower():
        score += 15
    for word in _keywords(question):
        if _contains_word(title, word):
            score += 5
        if _contains_word(snippet, word):
            score += 1
    if _fact_sentence(question, f"{title}. {snippet}"):
        score += 8
    from agroguard.answer_model import answer_probability
    score += int(round(answer_probability(question, f"{title}. {snippet}") * 10))
    return score


def _names_person(sentence: str) -> bool:
    return bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", sentence))


def _answer_from_extract(question: str, title: str, extract: str) -> str:
    raw = _sentences(extract)
    if "water chestnut" in question.lower():
        practice = [
            sentence for sentence in raw
            if "water chestnut" in sentence.lower() and re.search(
                r"\b(grown|growing|cultivat\w*|ponds?|marshes?|paddy|paddies|aquatic|harvest\w*)\b",
                sentence,
                re.IGNORECASE,
            )
        ]
        if practice:
            return practice[0]
    if _asks_common_crop_disease(question):
        picked = [
            sentence for sentence in raw
            if re.search(r"\b(plants?|crops?|fungi|pathogens?)\b", sentence, re.IGNORECASE)
        ]
        if picked:
            return " ".join(picked[:2])
    if _asks_fish_food(question):
        picked = [
            sentence for sentence in raw
            if re.search(r"\b(feeds?|nutrition|pellets?)\b", sentence, re.IGNORECASE)
            and re.search(r"\b(fish|aquaculture)\b", sentence, re.IGNORECASE)
        ]
        if picked:
            return " ".join(picked[:2])
    if re.search(r"\bfertil", question, re.IGNORECASE) and re.search(
        r"\b(runoff|pollut|leach)\b", question, re.IGNORECASE
    ):
        picked = [
            sentence for sentence in raw
            if re.search(r"\b(runoff|pollut\w*|eutrophic\w*)\b", sentence, re.IGNORECASE)
            and re.search(r"\b(nutrient|fertil\w*|nitrogen|phosphorus|water)\b", sentence, re.IGNORECASE)
        ]
        if picked:
            return " ".join(picked[:2])
    direct = _direct_sentence(question, raw)
    if direct and not _sense_conflict(question, direct):
        return direct
    term = _definition_term(question)
    if (
        term
        and not re.search(r"\b(capital|status|difference|nitrogen|ph)\b", question, re.IGNORECASE)
        and any(_contains_word(title, name) for name in _definition_candidates(term))
    ):
        for sentence in raw:
            if len(sentence) < 40 or _sense_conflict(question, sentence):
                continue
            if not re.search(r"\b(is|are)\b", sentence, re.IGNORECASE):
                continue
            if any(_contains_word(sentence, name) for name in _definition_candidates(term)):
                return sentence
    sentences = [sentence for sentence in raw if _on_topic(question, sentence, title)]
    if "who" in question.lower():
        named = [
            sentence for sentence in sentences
            if _names_person(sentence) and re.search(r"\b(incumbent|current|currently)\b", sentence, re.IGNORECASE)
        ]
        if named:
            sentences = named
        elif _office_title(question, title):
            return ""
    if sentences:
        from agroguard.answer_model import answer_probability
        sentences.sort(
            key=lambda sentence: answer_probability(question, f"{title}. {sentence}"),
            reverse=True,
        )
        return " ".join(sentences[:2])
    if _office_title(question, title):
        return ""
    if _on_topic(question, extract, title):
        return first_sentences(extract, 2)
    return ""


def _office_title(question: str, title: str) -> bool:
    if "who" not in question.lower():
        return False
    lowered = title.lower()
    if "office" in lowered or lowered.startswith("list of"):
        return False
    role_words = [word for word in _distinctive_words(question) if word not in {"india", "indian"}]
    return bool(role_words) and all(_contains_word(title, word) for word in role_words)


def _incumbent_answer(question: str, title: str) -> str:
    if not _office_title(question, title):
        return ""
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "parse",
        "page": title,
        "prop": "text",
        "section": "0",
        "format": "json",
    })
    try:
        html_text = str(_fetch_json(url).get("parse", {}).get("text", {}).get("*") or "")
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
        return ""
    match = re.search(
        r'Incumbent.{0,500}?title="([^"]+)".{0,240}?since(?:&#160;|&nbsp;|\s)+([^<]{3,40})',
        html_text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    name = _plain(match.group(1))
    since = _plain(match.group(2)).strip(" .")
    if not name or "office" in name.lower():
        return ""
    if since:
        return f"The incumbent {title} is {name}, in office since {since}."
    return f"The incumbent {title} is {name}."


_PLACE_SKIP = {
    "wheat", "rice", "maize", "cotton", "sugarcane", "india", "indian", "crop", "crops",
}


def _subject_score(question: str, text: str) -> int:
    lowered = text.lower()
    score = sum(1 for term in _subject_terms(question) if _has_term(lowered, term))
    if any(word in lowered for word in ("include", "product", "grown", "cultivat")):
        score += 3
    if any(word in lowered for word in ("institute", "university", "established", "research")):
        score -= 4
    return score


def _place_article(question: str) -> dict[str, str] | None:
    """Open a city or region article when the question names that place."""
    if _definition_term(question) or not _subject_terms(question):
        return None
    named = re.search(r"\b(?:in|at|around|near)\s+([A-Z][a-zA-Z]{3,})", question)
    if named is None:
        return None
    title = named.group(1)
    if title.lower() in _PLACE_SKIP or title.lower() in _GENERIC_WORDS:
        return None
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": 1,
        "format": "json",
    })
    pages = _fetch_json(url).get("query", {}).get("pages", {})
    if not isinstance(pages, dict) or not pages:
        return None
    page = next(iter(pages.values()))
    if not isinstance(page, dict) or page.get("missing") is not None:
        return None
    resolved = str(page.get("title") or "").strip()
    extract = _plain(page.get("extract") or "")
    if not resolved or not extract:
        return None
    if resolved.lower().split("(")[0].strip() != title.lower():
        return None
    ranked: list[tuple[int, str]] = []
    for sentence in _sentences(extract):
        if "==" in sentence or "retrieved" in sentence.lower() or "isbn" in sentence.lower():
            continue
        if len(sentence) < 40 or len(sentence) > 360:
            continue
        if not _mentions_subject(question, sentence):
            continue
        ranked.append((_subject_score(question, sentence), sentence))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    chosen = [ranked[0][1]]
    for score, sentence in ranked[1:]:
        if score >= 2 and sentence not in chosen:
            chosen.append(sentence)
        if len(chosen) == 2:
            break
    page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(resolved.replace(" ", "_"), safe="()%")
    if _safe_url(page_url) is None:
        return None
    return {"title": resolved, "extract": " ".join(chosen), "url": page_url}


def _pinned_page(question: str) -> str:
    if re.search(r"\bfertil", question, re.IGNORECASE) and re.search(
        r"\b(runoff|pollut|leach)\b", question, re.IGNORECASE
    ):
        return "Nutrient pollution"
    return ""


def _wikipedia_answer(question: str) -> dict[str, str] | None:
    pinned = _pinned_page(question)
    if pinned:
        detail_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query",
            "titles": pinned,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 6,
            "format": "json",
        })
        pages = _fetch_json(detail_url).get("query", {}).get("pages", {})
        if isinstance(pages, dict) and pages:
            page = next(iter(pages.values()))
            if isinstance(page, dict) and page.get("missing") is None:
                title = str(page.get("title") or pinned)
                extract = _plain(page.get("extract") or "")
                answer = _answer_from_extract(question, title, extract) if extract else ""
                if answer and _on_topic(question, answer, title) and _answers_when(question, answer):
                    page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
                        title.replace(" ", "_"), safe="()%"
                    )
                    if _safe_url(page_url) is not None:
                        return {"title": title, "extract": answer, "url": page_url}
    search_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": _lookup_query(question),
        "srlimit": 6,
        "format": "json",
    })
    hits = _fetch_json(search_url).get("query", {}).get("search", [])
    if not isinstance(hits, list):
        hits = []
    ranked: list[tuple[int, str, str]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = str(hit.get("title", "")).strip()
        if not title or title.lower().endswith("(disambiguation)") or _ORG_TITLE.search(title):
            continue
        snippet = _plain(hit.get("snippet", ""))
        if not _on_topic(question, snippet, title):
            continue
        score = _hit_score(question, title, snippet) - _title_penalty(question, title)
        ranked.append((score, title, snippet))
    ranked.sort(key=lambda item: item[0], reverse=True)
    titles = []
    snippets: dict[str, str] = {}
    for _score, title, snippet in ranked:
        snippets.setdefault(title, snippet)
        if title not in titles:
            titles.append(title)
        if len(titles) == 4:
            break
    best: tuple[int, str, str] | None = None
    asking_who = "who" in question.lower()
    pages: dict = {}
    if titles:
        detail_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(titles),
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 8,
            "format": "json",
        })
        fetched = _fetch_json(detail_url).get("query", {}).get("pages", {})
        if isinstance(fetched, dict):
            pages = fetched
    if pages:
        for page in pages.values():
            if not isinstance(page, dict):
                continue
            title = str(page.get("title", "")).strip()
            extract = _plain(page.get("extract") or "")
            if not title or not extract:
                continue
            if _is_biography(extract) and not asking_who:
                continue
            incumbent = _incumbent_answer(question, title)
            if incumbent:
                answer = incumbent
                score = 100
            else:
                answer = _answer_from_extract(question, title, extract)
                snippet = snippets.get(title, "")
                if (
                    not answer
                    or not _on_topic(question, answer, title)
                    or not _answers_when(question, answer)
                    or ("fertil" in question.lower() and not re.search(r"fertil", answer, re.IGNORECASE))
                ) and snippet and _on_topic(question, snippet, title) and _answers_when(question, snippet):
                    answer = snippet
                if "fertil" in question.lower():
                    fertilizer_parts = [
                        part for part in _sentences(answer)
                        if re.search(r"fertil", part, re.IGNORECASE)
                        and not re.search(r"\b(word|latin|greek|etymolog)\b", part, re.IGNORECASE)
                    ]
                    if fertilizer_parts:
                        answer = " ".join(fertilizer_parts[:2])
                if not answer or not _on_topic(question, answer, title) or not _answers_when(question, answer):
                    continue
                if "water chestnut" in question.lower() and not re.search(
                    r"\b(grown|growing|cultivat\w*|ponds?|marshes?|paddy|paddies|aquatic|harvest\w*)\b",
                    answer,
                    re.IGNORECASE,
                ):
                    continue
                score = _hit_score(question, title, answer) - _title_penalty(question, title)
            if best is None or score > best[0]:
                best = (score, title, answer)
    found = None
    if best is not None:
        _score, title, answer = best
        page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="()%")
        if _safe_url(page_url) is not None:
            found = {"title": title, "extract": answer, "url": page_url}
    try:
        place = _place_article(question)
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, KeyError):
        place = None
    if place is not None and (
        found is None or _subject_score(question, place["extract"]) > _subject_score(question, found["extract"])
    ):
        return place
    return found


def _duckduckgo_answer(question: str) -> dict[str, str] | None:
    url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode({
        "q": question,
        "format": "json",
        "no_html": "1",
        "skip_disambig": "1",
    })
    payload = _fetch_json(url)
    extract = _plain(payload.get("AbstractText") or "")
    if len(extract) < 40:
        return None
    if not _on_topic(question, extract) or not _answers_when(question, extract):
        return None
    if _is_specific(question) and not _fact_sentence(question, extract):
        return None
    page = str(payload.get("AbstractURL") or "")
    safe = _safe_url(page)
    if safe is None and page.startswith("https://"):
        # Keep the sentence, and cite Wikipedia only when the page is one we can link.
        safe = ""
    title = str(payload.get("AbstractSource") or "Public reference")
    if not safe and "wikipedia" not in title.lower():
        return {"title": title, "extract": extract, "url": ""}
    return {"title": title, "extract": extract, "url": safe or page}


_DDG_RESULT_RE = re.compile(
    r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</(?:a|td|div|span)>',
    re.IGNORECASE | re.DOTALL,
)


def _decode_result_url(href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
    return html.unescape(target or href)


def _search_duckduckgo(query: str, question: str) -> dict[str, str] | None:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    page = _fetch_text(url)
    keywords = _keywords(question)
    best: tuple[int, str, str, str] | None = None
    for index, (href, raw_title, raw_snippet) in enumerate(_DDG_RESULT_RE.findall(page)):
        title = _plain(raw_title)
        snippet = _plain(raw_snippet)
        if len(snippet) < 40 or not title:
            continue
        blob = f"{title} {snippet}"
        if not _on_topic(question, snippet, title) or not _answers_when(question, snippet):
            continue
        score = sum(3 for word in keywords if _contains_word(snippet, word))
        if _is_specific(question) and any(_contains_word(snippet, word) for word in _MONTHS[:12]):
            score += 8
        score -= _title_penalty(question, title)
        if best is None or score > best[0]:
            best = (score, title, snippet, _decode_result_url(href))
    if best is None:
        return None
    _score, title, snippet, page_url = best
    return {"title": title, "extract": snippet, "url": _public_https(page_url) or ""}


def _duckduckgo_web_answer(question: str) -> dict[str, str] | None:
    query = _lookup_query(question)
    found = _search_duckduckgo(query, question)
    if found is None and query != question:
        return _search_duckduckgo(question, question)
    return found
