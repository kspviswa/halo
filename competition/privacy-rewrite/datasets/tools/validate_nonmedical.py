"""Validate the non-medical PII eval set.

    python3 tools/validate_nonmedical.py
    python3 tools/validate_nonmedical.py --file data/eval/heldout_nonmedical.jsonl

Exit 0 only when every row passes. The point of this file is that a structural pass is
not enough: an earlier run produced 1,000 structurally valid rows of templated word
salad, so lexical diversity and sentence placement are checks here too.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.nonmedical import (  # noqa: E402
    BAD_OPENERS,
    TOKEN_RE,
    clinical_words,
    has_digits,
    proper_nouns,
    slop_hits,
    spacing_ok,
    trigram_diversity,
    type_token_ratio,
    word_count,
)
from tools.gen_nonmedical import (  # noqa: E402
    MAX_EDIT_RATIO,
    MODEL_TAG,
    edit_distance,
    sentence_index,
    split_sentences,
    tokens,
)

DEFAULT = ROOT / "data" / "eval" / "heldout_nonmedical.jsonl"
EXPECTED_ROWS = 1000
REQUIRED_KEYS = {
    "uid", "split", "target", "input", "insertions", "model", "source_doc",
}
INSERTION_KEYS = {"label", "value", "span", "offset"}
UID_RE = re.compile(r"^NM_[a-z_]+_\d{4}$")
MAX_LABEL_SHARE = 0.09
MAX_SIMILARITY = 0.40
MIN_TRIGRAM_DIV = 0.90
MIN_TTR = 0.55


def _locate(text: str, value: str) -> int:
    first = text.find(value)
    if first < 0:
        return -1
    return -2 if text.find(value, first + 1) >= 0 else first


def validate_rows(rows: List[dict], expect_count: Optional[int] = EXPECTED_ROWS) -> List[str]:
    failures: List[str] = []

    if expect_count is not None and len(rows) != expect_count:
        failures.append(f"GLOBAL: expected {expect_count} rows, got {len(rows)}")

    uids = [r.get("uid") for r in rows]
    if len(uids) != len(set(uids)):
        seen = set()
        for uid in uids:
            if uid in seen:
                failures.append(f"{uid}: duplicate uid")
            seen.add(uid)

    label_counts: Counter = Counter()
    word_counts: List[int] = []
    openings: Dict[Tuple[str, ...], str] = {}
    grams: List[Tuple[str, set]] = []

    for row in rows:
        uid = row.get("uid", "<missing>")

        if set(row.keys()) != REQUIRED_KEYS:
            missing = REQUIRED_KEYS - set(row.keys())
            extra = set(row.keys()) - REQUIRED_KEYS
            if missing:
                failures.append(f"{uid}: missing keys {sorted(missing)}")
            if extra:
                failures.append(f"{uid}: extra keys {sorted(extra)}")
            continue

        if not isinstance(uid, str) or not UID_RE.match(uid):
            failures.append(f"{uid}: uid does not match NM_[a-z_]+_\\d{{4}}")
        if row["split"] != "val":
            failures.append(f"{uid}: split != val")
        if row["model"] != MODEL_TAG:
            failures.append(f"{uid}: model {row['model']!r} != {MODEL_TAG!r}")

        target, inp = row["target"], row["input"]
        insertions = row["insertions"]

        if not isinstance(insertions, list) or len(insertions) != 3:
            failures.append(f"{uid}: len(insertions) != 3")
            continue

        labels, offsets, ranges = [], [], []
        for ins in insertions:
            if set(ins.keys()) != INSERTION_KEYS:
                failures.append(f"{uid}: insertion keys {sorted(ins.keys())}")
                continue
            label, value, span, offset = (
                ins["label"], ins["value"], ins["span"], ins["offset"],
            )
            labels.append(label)
            label_counts[label] += 1
            if not isinstance(offset, int):
                failures.append(f"{uid}: offset not int")
                continue
            if not isinstance(span, str) or not isinstance(value, str):
                failures.append(f"{uid}: span/value not str")
                continue
            if value not in span:
                failures.append(f"{uid}: value not inside span ({label})")
            if inp[offset : offset + len(span)] != span:
                failures.append(f"{uid}: input slice != span at {offset} ({label})")
            if _locate(inp, value) < 0:
                failures.append(f"{uid}: value missing or repeated in input ({label})")
            offsets.append(offset)
            ranges.append((offset, offset + len(span), label))

        if len(set(labels)) != 3:
            failures.append(f"{uid}: labels not distinct {labels}")

        if offsets != sorted(offsets):
            failures.append(f"{uid}: offsets not ascending")
        ranges.sort()
        for (s1, e1, l1), (s2, _e2, l2) in zip(ranges, ranges[1:]):
            if e1 > s2:
                failures.append(f"{uid}: spans overlap ({l1}, {l2})")

        # Prose quality on the clean text.
        if has_digits(target):
            failures.append(f"{uid}: digits in target")
        bad = proper_nouns(target)
        if bad:
            failures.append(f"{uid}: proper nouns in target {bad[:3]}")
        clin = clinical_words(target)
        if clin:
            failures.append(f"{uid}: clinical words in target {clin[:3]}")
        if len(slop_hits(target)) >= 2:
            failures.append(f"{uid}: slop words {slop_hits(target)}")
        if not spacing_ok(target):
            failures.append(f"{uid}: bad spacing in target")
        head = tuple(t.lower() for t in TOKEN_RE.findall(target)[:4])
        if head in BAD_OPENERS:
            failures.append(f"{uid}: stock opener {' '.join(head)}")
        if trigram_diversity(target) < MIN_TRIGRAM_DIV:
            failures.append(f"{uid}: trigram diversity {trigram_diversity(target):.2f}")
        if type_token_ratio(target) < MIN_TTR:
            failures.append(f"{uid}: type-token ratio {type_token_ratio(target):.2f}")

        n = word_count(target)
        word_counts.append(n)
        if not (65 <= n <= 100):
            failures.append(f"{uid}: target word count {n} outside 65-100")

        # Insertion shape on the filled text.
        if "  " in inp:
            failures.append(f"{uid}: double space in input")
        if re.search(r"\s+[,.;:!?]", inp):
            failures.append(f"{uid}: space before punctuation in input")

        a, b = tokens(target), tokens(inp)
        cap = int(MAX_EDIT_RATIO * len(a)) + 6
        dist = edit_distance(a, b, cap)
        if dist > cap:
            failures.append(f"{uid}: edit distance {dist} over cap {cap}")

        sentences = split_sentences(inp)
        last = len(sentences) - 1
        for ins in insertions:
            if not isinstance(ins.get("offset"), int):
                continue
            idx = sentence_index(inp, ins["offset"])
            if idx < 0 or idx >= last:
                failures.append(f"{uid}: {ins['label']} sits in the final sentence")

        toks = tokens(inp)
        positions = []
        for ins in insertions:
            for i, t in enumerate(toks):
                if t == ins.get("value"):
                    positions.append(i)
                    break
        positions.sort()
        for p1, p2 in zip(positions, positions[1:]):
            if p2 - p1 < 6:
                failures.append(f"{uid}: two values within 6 tokens")
                break

        key = tuple(t.lower() for t in TOKEN_RE.findall(target)[:6])
        if key in openings:
            failures.append(f"{uid}: opening shared with {openings[key]}")
        openings[key] = uid
        grams.append((uid, set(zip(toks, toks[1:], toks[2:]))))

    total = sum(label_counts.values())
    if total and len(rows) >= 50:
        for label, count in label_counts.items():
            if count / total > MAX_LABEL_SHARE:
                failures.append(
                    f"GLOBAL: label {label} is {count / total:.1%} of insertions"
                )

    # Cross-row near-duplicates, sampled: full pairwise on 1,000 rows is 500k compares.
    for i in range(len(grams)):
        uid_a, ga = grams[i]
        for j in range(i + 1, min(len(grams), i + 60)):
            uid_b, gb = grams[j]
            if not ga or not gb:
                continue
            sim = len(ga & gb) / len(ga | gb)
            if sim > MAX_SIMILARITY:
                failures.append(f"{uid_a}/{uid_b}: similarity {sim:.2f}")

    if word_counts and len(rows) >= 50:
        s = sorted(word_counts)
        p10 = s[len(s) // 10]
        p90 = s[9 * len(s) // 10]
        if statistics.median(s) < 70 or statistics.median(s) > 90:
            failures.append(f"GLOBAL: median word count {statistics.median(s)}")
        if p10 < 65 or p90 > 100:
            failures.append(f"GLOBAL: p10/p90 {p10}/{p90} outside 65-100")

    return failures


def summarize(rows: List[dict]) -> str:
    counts = [word_count(r["target"]) for r in rows]
    s = sorted(counts)
    labels = Counter(i["label"] for r in rows for i in r["insertions"])
    lines = [
        f"rows: {len(rows)}",
        f"words: p10 {s[len(s) // 10]}  p50 {statistics.median(s):.0f}  p90 {s[9 * len(s) // 10]}",
        f"insertions: {sum(labels.values())} across {len(labels)} labels",
        f"trigram diversity: mean {statistics.mean(trigram_diversity(r['target']) for r in rows):.3f}",
    ]
    lines.append("top labels: " + ", ".join(f"{l}={c}" for l, c in labels.most_common(8)))
    return "\n".join(lines)


def load_jsonl(path: Path) -> Tuple[List[dict], List[str]]:
    rows, errors = [], []
    if not path.exists():
        return rows, [f"{path} does not exist"]
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {n}: {exc}")
    return rows, errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DEFAULT)
    ap.add_argument("--expect", type=int, default=EXPECTED_ROWS)
    args = ap.parse_args(argv)

    rows, errors = load_jsonl(args.file)
    failures = errors + validate_rows(rows, args.expect)

    if failures:
        print(f"FAIL — {len(failures)} problem(s)")
        for f in failures[:40]:
            print("  " + f)
        if len(failures) > 40:
            print(f"  ... and {len(failures) - 40} more")
        return 1

    print("PASS")
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
