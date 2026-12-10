#!/usr/bin/env python3
"""Compact eyeball view and residual-scan for dataset3.

    .venv/bin/python analyze_output.py --out data/dataset3 --sample 200

The rule-1 scan (``prw.values.filter_reason``) is the spec's own predicate.
This script adds a *separate*, broader residual scan for things the predicate
does not cover (numbered section headings, comma-less coordinates, shapes that
look mislabelled), because the eyeball check is where those show up.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from prw.writer import read_jsonl

_NUMBERED = re.compile(r"^\s*\d+(?:\.\d+)+\.?\s+[A-Z]")
_SPACE_COORD = re.compile(r"-?\d{1,3}\.\d+\s*[NSEW]?\s+-?\d{1,3}\.\d+", re.IGNORECASE)
_SSN_SHAPE = re.compile(r"^\d{3}-\d{2}-\d{4}$")
_URLISH = re.compile(r"^(?:https?|ftp)://", re.IGNORECASE)
_DOT = re.compile(r"\.")


def inserted_spans(src: str, dst: str):
    a, b = src.split(), dst.split()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    out = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            out.append(" ".join(b[j1:j2]))
    return out


def residual_flags(row):
    flags = []
    already = None
    for ins in row["insertions"]:
        label, value = ins["label"], ins["value"]
        if _NUMBERED.match(value):
            flags.append(f"numbered_heading:{label}={value!r}")
        if _SPACE_COORD.search(value):
            flags.append(f"space_coordinate:{label}={value!r}")
        if label in ("swift_bic", "tax_id", "certificate_license_number", "national_id") and _SSN_SHAPE.match(value):
            flags.append(f"ssn_shaped_value:{label}={value!r}")
        if label == "url" and not _URLISH.match(value) and "." not in value:
            flags.append(f"not_a_url:{label}={value!r}")
        if re.fullmatch(r"[^A-Za-z0-9]+", value):
            flags.append(f"punctuation_only:{label}={value!r}")
    # Fragmented insertion: a span that begins lowercase and has no terminal
    # punctuation is often a mid-sentence fragment.
    for span in inserted_spans(row["target"], row["input"]):
        s = span.strip()
        if not s:
            continue
        if s[0].islower() and s[-1] not in ".!?;:":
            flags.append(f"lowercase_fragment:{s[:60]!r}")
    return flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dataset3")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--artifacts", default="data/verification")
    args = ap.parse_args()
    out = Path(args.out)
    artifacts = Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(out / "train.jsonl") + read_jsonl(out / "val.jsonl")
    rows.sort(key=lambda r: r["uid"])

    # Full-output residual scan.
    counts = Counter()
    examples = defaultdict(list)
    flagged_rows = defaultdict(list)
    for row in rows:
        for f in residual_flags(row):
            kind = f.split(":", 1)[0]
            counts[kind] += 1
            if len(examples[kind]) < 8:
                examples[kind].append(f"{row['uid']}  {f}")
            flagged_rows[row["uid"]].append(f)

    n = len(rows)
    k = min(args.sample, n)
    step = max(1, n // k) if k else 1
    sample = [rows[(i * step) % n] for i in range(k)]

    sample_flagged = {r["uid"]: flagged_rows.get(r["uid"], []) for r in sample}

    with (artifacts / "eyeball_insertions.txt").open("w", encoding="utf-8") as fh:
        for row in sample:
            fh.write("=" * 90 + "\n")
            fh.write(f"{row['uid']}  [{row['split']}]\n")
            fh.write("values: " + json.dumps(
                [f"{i['label']}={i['value']}" for i in row["insertions"]],
                ensure_ascii=False,
            ) + "\n")
            for span in inserted_spans(row["target"], row["input"]):
                fh.write("  + " + span + "\n")
            if sample_flagged[row["uid"]]:
                fh.write("  FLAGS: " + "; ".join(sample_flagged[row["uid"]]) + "\n")

    summary = {
        "rows": n,
        "sample": k,
        "residual_counts": dict(counts.most_common()),
        "residual_examples": dict(examples),
        "sample_rows_flagged": {
            uid: f for uid, f in sample_flagged.items() if f
        },
    }
    (artifacts / "residual_flags.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(
        {
            "rows": n,
            "sample": k,
            "residual_counts": dict(counts.most_common()),
            "sample_rows_flagged": len([v for v in sample_flagged.values() if v]),
        },
        indent=2,
    ))
    print("compact eyeball: ->", artifacts / "eyeball_insertions.txt")


if __name__ == "__main__":
    main()
