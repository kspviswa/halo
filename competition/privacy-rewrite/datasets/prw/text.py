"""Word-token diff and the insertion-only check.

The check compares the source passage with the model output over whitespace
separated word tokens. Any ``delete`` or ``replace`` opcode fails the row. This
proves that every source token survived, in order. It does not prove the result
reads well; naturalness is judged by eye, not by this code.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import List, Tuple

_TOKEN_RE = re.compile(r"\S+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def token_positions(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in _TOKEN_RE.finditer(text)]


@dataclass
class Insertion:
    value: str
    label: str
    offset: int  # character offset in the rewritten (input) text


@dataclass
class CheckResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    insertions: List[Insertion] = field(default_factory=list)
    opcode_tags: List[str] = field(default_factory=list)


def opcodes(original: str, modified: str):
    a = tokenize(original)
    b = tokenize(modified)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sm.get_opcodes(), a, b


def inserted_char_spans(modified: str, ops) -> List[Tuple[int, int]]:
    """Character spans in ``modified`` covered by insert opcodes."""
    pos = token_positions(modified)
    spans: List[Tuple[int, int]] = []
    for tag, _i1, _i2, j1, j2 in ops:
        if tag == "insert" and j2 > j1:
            spans.append((pos[j1][0], pos[j2 - 1][1]))
    return spans


def _find_in_spans(value: str, modified: str, spans) -> int:
    """Return the offset of ``value`` inside an inserted span, or -1."""
    start = modified.find(value)
    while start != -1:
        end = start + len(value)
        for s, e in spans:
            if s <= start and end <= e:
                return start
        start = modified.find(value, start + 1)
    return -1


def check_insertion_only(
    original: str,
    modified: str,
    values: List[Tuple[str, str]],
) -> CheckResult:
    """Validate one model output against the source passage.

    ``values`` is a list of ``(label, value)`` pairs that must be woven in.
    Returns a CheckResult whose ``insertions`` carry character offsets in
    ``modified``. A row is valid only when ``ok`` is true.
    """
    result = CheckResult(ok=False)

    if not modified or not modified.strip():
        result.reasons.append("empty_output")
        return result

    ops, _a, _b = opcodes(original, modified)
    result.opcode_tags = [op[0] for op in ops]

    bad = [op for op in ops if op[0] in ("delete", "replace")]
    if bad:
        result.reasons.append("delete_or_replace")
        return result

    spans = inserted_char_spans(modified, ops)

    for label, value in values:
        if value not in modified:
            result.reasons.append("value_missing")
            continue
        offset = _find_in_spans(value, modified, spans)
        if offset < 0:
            result.reasons.append("value_not_inserted")
            continue
        result.insertions.append(Insertion(value=value, label=label, offset=offset))

    if result.reasons:
        return result

    result.ok = True
    return result


def target_matches(passage: str, target: str) -> bool:
    """The target must be the source passage, byte-identical."""
    return target == passage
