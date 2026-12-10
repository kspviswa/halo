"""Splicing and prose checks for the non-medical PII eval set.

The model writes a passage with three placeholders. This module turns that into a
(target, input, insertions) triple by construction: both strings are derived from the
same source text, so offsets are exact and deleting the spans always reproduces the
target. Nothing here searches for a value to find its offset.

The prose checks exist because a generated corpus can pass a structural validator and
still be word salad. An earlier run proved it: 1,000 rows, validator green, every row
built from one template. Lexical diversity is a check, not an assumption.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

PLACEHOLDER_RE = re.compile(r"\[\[(\d)\]\]")

# A span absorbs the words that must go with it for the sentence to survive deletion.
# Three shapes are accepted, in this order:
#
#   aside        "the tenant, [[1]], signed"      -> span ", Jane,"        target "the tenant signed"
#   parenthetical "the tenant ([[1]]) signed"     -> span " (Jane)"        target "the tenant signed"
#   slot         "I asked [[1]] to sign"          -> span " Jane"          target "I asked to sign"
#                "send it to [[2]] today"         -> span " to jane@x.com" target "send it today"
#
# A slot after a preposition absorbs the preposition, because "send it to so" is not a
# sentence. A slot after a copula ("the number is [[1]]") cannot be repaired at all and
# is rejected. The prompt tells the model the same rule, with examples.
PREPOSITIONS = {
    "on", "at", "in", "to", "for", "from", "by", "with", "of", "about", "into",
    "onto", "over", "under", "near", "during", "after", "before", "via", "per",
    "through", "against", "around", "behind", "beside", "between", "toward",
    "towards", "upon", "within", "without", "as",
}
COPULAS = {
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had",
    "will", "would", "can", "could", "should", "may", "might", "must", "do",
    "does", "did", "not",
}

BANNED_CLINICAL = (
    "patient", "physician", "hospital", "clinic", "doctor", "nurse", "diagnos",
    "symptom", "treatment", "therapy", "dosage", "prescription", "surgery",
    "surgical", "lesion", "biopsy", "tumour", "tumor", "oncology", "cardiology",
    "ward", "admission", "admitted", "discharge", "medication", "syndrome",
    "pathology", "radiology", "prognosis", "comorbidity", "anaesthesia",
    "anesthesia", "suture", "incision",
)

# Words the 207 template leaned on. Not banned outright, but two in one passage is a
# signal the text is being padded rather than written.
SLOP_WORDS = (
    "opus", "opal", "harbor", "lagoon", "zephyr", "umbra", "quartz", "ember",
    "keel", "bravo", "willow", "birch", "jade", "flint", "cedar", "maple",
    "ivory", "coral", "sage", "dawn",
)

TOKEN_RE = re.compile(r"[A-Za-z']+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Openers the model reaches for on every row. A corpus built from one of these is a
# corpus of one sentence with different middles.
BAD_OPENERS = (
    ("i", "wanted", "to", "flag"),
    ("i", "need", "to", "flag"),
    ("i", "want", "to", "flag"),
    ("quick", "note", "about", "the"),
    ("quick", "note", "before", "i"),
    ("just", "a", "quick", "note"),
    ("i", "am", "writing", "to"),
    ("i'm", "writing", "to", "flag"),
    ("writing", "to", "let", "you"),
    ("i", "just", "wanted", "to"),
    ("leaving", "this", "for", "whoever"),
)


# ---------------------------------------------------------------- splicing


def splice_placeholders(
    passage: str, values: Sequence[Tuple[str, str]]
) -> Tuple[str, str, List[dict]]:
    """Turn a placeholder passage into (target, input, insertions).

    ``values`` is ``[(label, value), ...]`` in placeholder order, so ``values[0]``
    fills ``[[1]]``. Every placeholder must appear exactly once.
    """
    matches = list(PLACEHOLDER_RE.finditer(passage))
    if len(matches) != 3:
        raise ValueError(f"expected 3 placeholders, found {len(matches)}")
    if [m.group(1) for m in matches] != ["1", "2", "3"]:
        raise ValueError("placeholders must be [[1]], [[2]], [[3]] in order")
    if len(values) != 3:
        raise ValueError(f"expected 3 values, got {len(values)}")

    target_parts: List[str] = []
    input_parts: List[str] = []
    insertions: List[dict] = []
    offset = 0
    cursor = 0

    for idx, m in enumerate(matches):
        start, end = m.span()
        between = passage[cursor:start]

        left = right = ""
        for opening, closing in ((", ", ","), (" (", ")")):
            if between.endswith(opening) and passage[end:].startswith(closing):
                left, right = opening, closing
                between = between[: -len(opening)]
                break

        if left:
            after = end + len(right)
        else:
            # Bare slot: absorb the preceding space, plus a preposition if one is
            # sitting there. Anything touching punctuation, or following a copula,
            # cannot be deleted cleanly.
            if not between.endswith(" "):
                raise ValueError("placeholder is glued to the preceding word")
            if end >= len(passage) or passage[end] != " ":
                raise ValueError("placeholder touches punctuation on the right")
            words = between[:-1].rsplit(" ", 1)
            prev = words[-1].strip(",.;:!?").lower() if words else ""
            if prev in COPULAS:
                raise ValueError(f"placeholder follows the copula {prev!r}")
            if prev in PREPOSITIONS:
                left = " " + words[-1] + " "
                between = between[: -(len(words[-1]) + 2)]
            else:
                left = " "
                between = between[:-1]
            after = end

        if not between:
            raise ValueError("empty text between placeholders")

        label, value = values[idx]
        span = left + value + right

        target_parts.append(between)
        input_parts.append(between)
        offset += len(between)

        insertions.append({"label": label, "value": value, "span": span, "offset": offset})
        input_parts.append(span)
        offset += len(span)

        cursor = after

    tail = passage[cursor:]
    if not tail:
        raise ValueError("passage ends with a placeholder")
    target_parts.append(tail)
    input_parts.append(tail)

    target = "".join(target_parts)
    inp = "".join(input_parts)

    # Deleting the spans must reproduce the target exactly. Cheap invariant, worth
    # asserting because everything downstream trusts it.
    rebuilt = inp
    for ins in sorted(insertions, key=lambda i: i["offset"], reverse=True):
        rebuilt = rebuilt[: ins["offset"]] + rebuilt[ins["offset"] + len(ins["span"]) :]
    if rebuilt != target:
        raise ValueError("span deletion does not reproduce target")

    return target, inp, insertions


# ---------------------------------------------------------------- checks


def word_count(text: str) -> int:
    return len(text.split())


def has_digits(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def proper_nouns(text: str) -> List[str]:
    """Capitalised tokens that are not sentence-initial and not the pronoun I."""
    bad: List[str] = []
    for sentence in SENTENCE_SPLIT_RE.split(text.strip()):
        toks = sentence.split()
        for pos, tok in enumerate(toks):
            core = TOKEN_RE.search(tok)
            if not core:
                continue
            word = core.group(0)
            if not word[:1].isupper():
                continue
            if pos == 0:
                continue
            if word == "I" or word.startswith("I'"):
                continue
            bad.append(word)
    return bad


def clinical_words(text: str) -> List[str]:
    """Word-boundary match, so "ward" does not fire on "toward" or "award"."""
    low = text.lower()
    hits = []
    for w in BANNED_CLINICAL:
        if re.search(rf"\b{re.escape(w)}\w*\b", low):
            hits.append(w)
    return hits


def slop_hits(text: str) -> List[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    return [w for w in SLOP_WORDS if w in toks]


def spacing_ok(text: str) -> bool:
    if "  " in text:
        return False
    if re.search(r"\s+[,.;:!?)]", text):
        return False
    if re.search(r"[,;:]\s*[,;:]", text):
        return False
    if re.search(r"\(\s*\)", text):
        return False
    return True


def trigrams(text: str) -> List[Tuple[str, ...]]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    return [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]


def trigram_diversity(text: str) -> float:
    """Distinct trigrams over total trigrams. Templated prose sits well below 0.9."""
    grams = trigrams(text)
    if not grams:
        return 1.0
    return len(set(grams)) / len(grams)


def type_token_ratio(text: str) -> float:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    if not toks:
        return 1.0
    return len(set(toks)) / len(toks)


def prose_failures(
    target: str,
    min_words: int = 65,
    max_words: int = 100,
    min_trigram_div: float = 0.90,
    min_ttr: float = 0.55,
) -> List[str]:
    """Everything wrong with one passage, as short strings. Empty means it passes."""
    out: List[str] = []
    if has_digits(target):
        out.append("digits in target")
    bad = proper_nouns(target)
    if bad:
        out.append(f"proper nouns: {bad[:3]}")
    clin = clinical_words(target)
    if clin:
        out.append(f"clinical words: {clin[:3]}")
    slop = slop_hits(target)
    if len(slop) >= 2:
        out.append(f"slop words: {slop}")
    if not spacing_ok(target):
        out.append("bad spacing")
    head = tuple(t.lower() for t in TOKEN_RE.findall(target)[:4])
    if head in BAD_OPENERS:
        out.append(f"stock opener: {' '.join(head)}")
    n = word_count(target)
    if not (min_words <= n <= max_words):
        out.append(f"word count {n} outside {min_words}-{max_words}")
    if trigram_diversity(target) < min_trigram_div:
        out.append(f"trigram diversity {trigram_diversity(target):.2f}")
    if type_token_ratio(target) < min_ttr:
        out.append(f"type-token ratio {type_token_ratio(target):.2f}")
    return out


def shingle(tokens: Sequence[str], n: int = 8) -> Tuple[str, ...]:
    return tuple(tokens[:n])


def similarity(a: str, b: str) -> float:
    """Jaccard over trigram sets. Used to reject near-duplicates across rows."""
    ga, gb = set(trigrams(a)), set(trigrams(b))
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)
