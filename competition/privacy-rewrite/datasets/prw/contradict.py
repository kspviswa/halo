"""Detect facts already stated in a passage, so a contradicting label is not
offered for insertion (rule 2).

``age``, ``gender`` and the date family are detected with regular expressions.
``city``, ``state`` and ``country`` are detected against the filtered value
pool's own place names, matched as whole word n-grams so the check needs no
external gazetteer.  The functions are pure and deterministic.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Mapping, Set

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")

_AGE_PATTERNS = [
    re.compile(r"\b\d{1,3}\s*[- ]\s*year\s*[- ]\s*old\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\s*(?:years?|yrs?)\s*old\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\s*(?:years?|yrs?)\s+of\s+age\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\s*y/o\b", re.IGNORECASE),
    re.compile(
        r"\b(?:at\s+(?:the\s+)?age(?:\s+of)?|aged?|age\s+of)\s*[:=]?\s*\d{1,3}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,3}\s*(?:st|nd|rd|th)?\s+day\s+of\s+life\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s+weeks?\s+of\s+gestation\b", re.IGNORECASE),
    re.compile(r"\bgestational\s+age\b", re.IGNORECASE),
    re.compile(r"\b(?:newborn|neonate|neonatal|infant)\b", re.IGNORECASE),
]

_GENDER_RE = re.compile(
    r"\b(?:male|female|man|woman|men|women|boy|girl|gentleman|lady)\b",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUM_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")

_DATE_LABELS = {"date", "date_of_birth", "date_time"}


def _has_age(text: str) -> bool:
    return any(p.search(text) for p in _AGE_PATTERNS)


def _has_gender(text: str) -> bool:
    return _GENDER_RE.search(text) is not None


def _has_date(text: str) -> bool:
    return _YEAR_RE.search(text) is not None or _NUM_DATE_RE.search(text) is not None


class PlaceFacts:
    """Whole-word n-gram matcher for place names from the filtered pool."""

    def __init__(self, by_label: Mapping[str, Iterable[str]]):
        cities = list(by_label.get("city", []))
        states = list(by_label.get("state", []))
        countries = list(by_label.get("country", []))
        self.city = set(cities)
        self.state_long = {v.lower() for v in states if len(v) > 2}
        self.state_short = {v for v in states if len(v) <= 2}
        self.country_long = {v.lower() for v in countries if len(v) > 2}
        self.country_short = {v for v in countries if len(v) <= 2}
        all_values = cities + states + countries
        self.max_n = max((len(v.split()) for v in all_values), default=1)

    def labels_present(self, text: str) -> Set[str]:
        found: Set[str] = set()
        if not text:
            return found
        tokens = _WORD_RE.findall(text)
        n_max = self.max_n
        for i in range(len(tokens)):
            for n in range(1, n_max + 1):
                if i + n > len(tokens):
                    break
                cand = " ".join(tokens[i : i + n])
                low = cand.lower()
                if cand in self.city:
                    found.add("city")
                if cand in self.state_short or low in self.state_long:
                    found.add("state")
                if cand in self.country_short or low in self.country_long:
                    found.add("country")
            if len(found) == 3:
                break
        return found


def existing_labels(text: str, places: PlaceFacts) -> Set[str]:
    """Return the set of labels whose fact the passage already states."""
    present: Set[str] = set()
    if _has_age(text):
        present.add("age")
    if _has_gender(text):
        present.add("gender")
    if _has_date(text):
        present.update(_DATE_LABELS)
    present.update(places.labels_present(text))
    return present
