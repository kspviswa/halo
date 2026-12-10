"""Load labelled fake PII values from Nemotron-PII, filter them, and hand them
out in order.

The corpus's span text is not always a value: it also carries form headings,
instructions, file paths and template placeholders, and some spans are
mislabelled (``gender`` holding an SSN, ``email`` holding a date).  Rule 1 of
the full-run spec rejects those before any row can use them.

Selection is deterministic: labels are sorted, values inside a label are sorted,
and values are dealt round-robin across labels. No ``random`` is used anywhere.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import config


@dataclass(frozen=True)
class Value:
    label: str
    value: str


# --------------------------------------------------------------------------- #
# Rule 1: the value filter.
# --------------------------------------------------------------------------- #

_HTML_TAG_RE = re.compile(r"<\s*/?\s*[A-Za-z][^<>]*>")
# A bare coordinate pair: two numbers, optional hemisphere letters, comma.
# The full-match form catches a clean pair; the search form catches one wrapped
# in stray punctuation such as "(36.1658, -86.7845".
_COORD_RE = re.compile(
    r"^\s*-?\d+(?:\.\d+)?\s*[NSEW]?\s*,\s*-?\d+(?:\.\d+)?\s*[NSEW]?\s*$",
    re.IGNORECASE,
)
_COORD_ANY_RE = re.compile(
    r"-?\d{1,3}\.\d+\s*[NSEW]?\s*,\s*-?\d{1,3}\.\d+\s*[NSEW]?",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"^\(.*\)$", re.S)

_FORM_PHRASES = (
    "to be filled",
    "to be specified",
    "please provide",
    "requestor",
    "type here",
    "emergency contact",
)

_GENDERS = {"male", "female", "m", "f", "man", "woman", "non-binary", "other"}

_ALLOWED_NAME_PUNCT = {"'", "\u2019", "-", " "}


def _as_text(value) -> str:
    """Spans sometimes arrive as ints; normalise to a string."""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _letters_only(value: str) -> bool:
    """Letters, apostrophe, hyphen and space only, and at least one letter."""
    has_letter = False
    for ch in value:
        if ch.isalpha():
            has_letter = True
        elif ch not in _ALLOWED_NAME_PUNCT:
            return False
    return has_letter


def _common_rejection(value: str) -> Optional[str]:
    """Return a rejection reason for form syntax shared by every label."""
    if "\n" in value or "\r" in value:
        return "newline"
    if len(value) > 80:
        return "too_long"
    if "**" in value or "__" in value:
        return "markdown_form"
    if "{" in value or "[" in value:
        return "template_bracket"
    if value.lstrip().startswith("/"):
        return "leading_slash"
    if "://" in value:
        return "url"
    if _HTML_TAG_RE.search(value):
        return "html_tag"
    low = value.lower()
    for phrase in _FORM_PHRASES:
        if phrase in low:
            return "form_phrase"
    if _PAREN_RE.match(value.strip()):
        return "parenthetical"
    if _COORD_RE.match(value.strip()) or _COORD_ANY_RE.search(value):
        return "bare_coordinate"
    return None


def _shape_ok(label: str, value: str) -> bool:
    """Per-label shape check from rule 1."""
    lab = label.lower()
    v = value.strip()

    if lab == "email":
        return v.count("@") == 1 and "." in v.split("@", 1)[1]

    if lab == "age":
        m = re.fullmatch(r"\d{1,3}", v)
        return bool(m) and 0 <= int(m.group()) <= 120

    if lab == "gender":
        return v.lower() in _GENDERS

    if lab == "ssn":
        return bool(
            re.fullmatch(r"\d{3}-\d{2}-\d{4}", v)
            or re.fullmatch(r"\d{9}", v)
        )

    if "phone" in lab or "fax" in lab:
        digits = sum(ch.isdigit() for ch in v)
        return 7 <= digits <= 15

    if lab in ("postcode", "zip_code"):
        canadian = re.fullmatch(r"[A-Za-z]\d[A-Za-z]\s?\d[A-Za-z]\d", v)
        american = re.fullmatch(r"\d{5}(-\d{4})?", v)
        return bool(canadian or american)

    if lab in ("date", "date_of_birth", "date_time"):
        if re.search(r"\d{4}", v):
            return True
        return bool(re.search(r"\b\d{1,2}[/-]\d{1,2}\b", v))

    if lab in ("first_name", "last_name", "city", "state", "county", "country"):
        return _letters_only(v)

    return True


def filter_reason(label: str, value: str) -> Optional[str]:
    """Return why ``value`` is ineligible for ``label``, or ``None`` if it is."""
    text = _as_text(value)
    stripped = text.strip()
    if not stripped:
        return "empty"
    reason = _common_rejection(text)
    if reason:
        return reason
    if not _shape_ok(label, text):
        return "shape"
    return None


def is_eligible(label: str, value: str) -> bool:
    return filter_reason(label, value) is None


def _empty_stats() -> dict:
    return {
        "before": {"distinct_label_value": 0, "distinct_text": 0, "per_label": {}},
        "after": {"distinct_label_value": 0, "distinct_text": 0, "per_label": {}},
        "rejected_by_reason": {},
        "rejected_by_label": {},
    }


def load_values_with_stats() -> Tuple[Dict[str, List[str]], Dict[str, int], dict]:
    """Return ``{label: sorted eligible values}``, raw span counts, and stats.

    ``before`` counts distinct ``(label, value)`` pairs and distinct value
    strings over the whole corpus; ``after`` counts the same over the filtered
    pool.  Both are recorded in the manifest.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(config.NEMOTRON_TRAIN, columns=["spans"])
    raw_by_label: Dict[str, set] = defaultdict(set)
    span_counts: Dict[str, int] = defaultdict(int)

    for row in table.to_pylist():
        raw = row["spans"]
        spans = ast.literal_eval(raw) if isinstance(raw, str) else raw
        for span in spans:
            label = span["label"]
            text = _as_text(span["text"])
            span_counts[label] += 1
            if text.strip():
                raw_by_label[label].add(text)

    filtered: Dict[str, List[str]] = {}
    reasons: Counter = Counter()
    reasons_by_label: Dict[str, Counter] = defaultdict(Counter)
    before_per_label: Dict[str, int] = {}
    after_per_label: Dict[str, int] = {}

    for label in sorted(raw_by_label):
        kept: set = set()
        for text in sorted(raw_by_label[label]):
            reason = filter_reason(label, text)
            if reason is None:
                kept.add(text.strip())
            else:
                reasons[reason] += 1
                reasons_by_label[label][reason] += 1
        filtered[label] = sorted(kept)
        before_per_label[label] = len(raw_by_label[label])
        after_per_label[label] = len(filtered[label])

    before_text = len({v for vals in raw_by_label.values() for v in vals})
    after_text = len({v for vals in filtered.values() for v in vals})
    stats = {
        "before": {
            "distinct_label_value": sum(before_per_label.values()),
            "distinct_text": before_text,
            "per_label": before_per_label,
        },
        "after": {
            "distinct_label_value": sum(after_per_label.values()),
            "distinct_text": after_text,
            "per_label": after_per_label,
        },
        "rejected_by_reason": dict(sorted(reasons.items())),
        "rejected_by_label": {
            label: dict(sorted(c.items())) for label, c in sorted(reasons_by_label.items())
        },
    }
    return filtered, dict(span_counts), stats


def load_values() -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Return the filtered ``{label: sorted distinct values}`` and span counts."""
    by_label, span_counts, _stats = load_values_with_stats()
    return by_label, span_counts


class ValuePool:
    """Deterministic, round-robin source of eligible values.

    ``next_value`` deals one value at a time, cycling through the sorted labels.
    ``requeue`` puts values back to be retried (used only when a whole row was
    rejected, so a value that never reached an accepted row is not wasted).
    ``defer`` sets a value aside for a later passage (it clashed with this one).

    ``exclude_pairs`` removes ``(label, value)`` pairs a previous run already
    used, so a continuation cannot reuse one. ``value_predicate`` removes any
    value the caller refuses (used to drop residual defects before they cost a
    model call). Both default to no filtering, so the job-202 behaviour is
    unchanged when neither is passed.
    """

    def __init__(self, exclude_pairs=None, value_predicate=None):
        by_label, self.span_counts, self.filter_stats = load_values_with_stats()
        # Keep the unfiltered universe for fact detection. A place name that a
        # previous run consumed is excluded from the draw, but a passage that
        # already states it still contradicts a new place insertion.
        self.full_by_label = by_label
        if exclude_pairs is not None or value_predicate is not None:
            excluded = set(exclude_pairs or ())
            pruned: Dict[str, List[str]] = {}
            for label, values in by_label.items():
                keep = [
                    value
                    for value in values
                    if (label, value) not in excluded
                    and (value_predicate is None or value_predicate(label, value))
                ]
                if keep:
                    pruned[label] = keep
            by_label = pruned
        self.by_label = by_label
        self.labels = sorted(by_label)
        self._positions = {label: 0 for label in self.labels}
        self._label_idx = 0
        self._pending: List[Value] = []
        self._deferred: List[Value] = []
        self._exhausted = False
        self.distinct_values = sum(len(v) for v in by_label.values())
        self.distinct_text = len({v for vals in by_label.values() for v in vals})
        self.used: List[Value] = []

    def _round_robin(self) -> Optional[Value]:
        n = len(self.labels)
        for _ in range(n):
            label = self.labels[self._label_idx % n]
            self._label_idx += 1
            pos = self._positions[label]
            values = self.by_label[label]
            if pos < len(values):
                self._positions[label] = pos + 1
                return Value(label=label, value=values[pos])
        return None

    def next_value(self) -> Optional[Value]:
        if self._pending:
            return self._pending.pop(0)
        item = self._round_robin()
        if item is not None:
            return item
        if self._deferred:
            return self._deferred.pop(0)
        self._exhausted = True
        return None

    def requeue(self, values: List[Value]) -> None:
        """Retry these values (used when a whole row is rejected)."""
        self._pending.extend(values)

    def defer(self, values: List[Value]) -> None:
        """Use these values on a later passage (they clashed with this one)."""
        self._deferred.extend(values)

    @property
    def exhausted(self) -> bool:
        return self._exhausted and not self._pending and not self._deferred
