"""Flatten MultiCaRe into case reports and split each report into passages.

Split assignment happens per report (article_id) before any passage is made, so
no report can contribute to both train and val. Passages are exact substrings
of the source ``case_text``; the target of a row is one of these substrings,
untouched.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

from . import config
from .text import tokenize

# Sentence end: punctuation, whitespace, then a capital letter or an opening
# bracket. This avoids splitting after "Fig. 1a" or "e.g. the".
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


@dataclass(frozen=True)
class Passage:
    source_doc: str
    case_id: str
    split: str
    start: int
    end: int
    text: str


def split_for_report(article_id: str, val_percent: int = config.VAL_PERCENT) -> str:
    """Deterministic train/val assignment for a whole report."""
    digest = hashlib.sha256(article_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return "val" if bucket < val_percent else "train"


def _sentence_spans(text: str) -> List[Tuple[int, int]]:
    starts = [0]
    for m in _SENTENCE_END.finditer(text):
        starts.append(m.start())
    for m in re.finditer(r"\n\s*\n", text):
        starts.append(m.end())
    starts = sorted(set(starts + [len(text)]))

    spans: List[Tuple[int, int]] = []
    for i in range(len(starts) - 1):
        s, e = starts[i], starts[i + 1]
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def split_into_passages(
    text: str,
    min_words: int = config.PASSAGE_MIN_WORDS,
    max_words: int = config.PASSAGE_MAX_WORDS,
    min_keep_words: int = config.PASSAGE_MIN_KEEP_WORDS,
) -> List[Tuple[int, int, str]]:
    """Greedily group sentences into passages of ``min_words``..``max_words``."""
    spans = _sentence_spans(text)
    out: List[Tuple[int, int, str]] = []
    i = 0
    while i < len(spans):
        s0, e0 = spans[i]
        words = len(tokenize(text[s0:e0]))
        j = i + 1
        while j < len(spans):
            if words >= min_words:
                break
            w = len(tokenize(text[spans[j][0] : spans[j][1]]))
            if words + w > max_words:
                break
            e0 = spans[j][1]
            words += w
            j += 1
        if words >= min_keep_words:
            out.append((s0, e0, text[s0:e0]))
        i = j
    return out


def iter_reports() -> Iterator[Tuple[str, List[dict]]]:
    """Yield (article_id, cases) in a deterministic order."""
    import pyarrow.parquet as pq

    table = pq.read_table(config.MULTICARE_CASES, columns=["article_id", "cases"])
    rows = table.to_pylist()
    rows.sort(key=lambda r: r["article_id"])
    for row in rows:
        cases = sorted(row["cases"] or [], key=lambda c: c.get("case_id", ""))
        yield row["article_id"], cases


def iter_passages() -> Iterator[Passage]:
    """Yield every passage, report by report, with its pre-assigned split."""
    for article_id, cases in iter_reports():
        split = split_for_report(article_id)
        for case in cases:
            text = case.get("case_text") or ""
            if not text.strip():
                continue
            case_id = case.get("case_id", "")
            for idx, (s, e, passage) in enumerate(split_into_passages(text)):
                yield Passage(
                    source_doc=article_id,
                    case_id=case_id,
                    split=split,
                    start=s,
                    end=e,
                    text=passage,
                )


def passage_uid(passage: Passage) -> str:
    return f"{passage.case_id}_p{passage.start}_{passage.end}"
