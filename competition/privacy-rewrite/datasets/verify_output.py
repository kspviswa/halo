#!/usr/bin/env python3
"""Independent checks over a built dataset3.

    .venv/bin/python verify_output.py --out data/dataset3 --sample 200

Checks:
  * target is a byte-identical substring of the source case_text
  * no source document contributes to both train and val
  * every row is an insertion-only edit of its target
  * zero inserted values fail the rule-1 filter
  * zero inserted labels contradict a fact the target already states
  * while the pool lasts, no (label, value) is used in more than one row

It also writes a deterministic eyeball sample to ``<out>/eyeball_sample.txt``.
The code can prove the prose survived; it cannot judge naturalness.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from prw import config
from prw.contradict import PlaceFacts, existing_labels
from prw.text import check_insertion_only
from prw.values import ValuePool, filter_reason
from prw.writer import read_jsonl


def _parse_uid(uid: str):
    case_id, rest = uid.rsplit("_p", 1)
    start_s, end_s = rest.split("_", 1)
    return case_id, int(start_s), int(end_s)


def load_case_texts():
    table = pq.read_table(config.MULTICARE_CASES, columns=["cases"])
    out = {}
    for row in table.to_pylist():
        for case in row["cases"] or []:
            cid = case.get("case_id")
            if cid is not None:
                out[cid] = case.get("case_text") or ""
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.FULL_OUT))
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--artifacts", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    artifacts = Path(args.artifacts) if args.artifacts else (out.parent / "verification")
    artifacts.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((out / "manifest.json").read_text())
    train = read_jsonl(out / "train.jsonl")
    val = read_jsonl(out / "val.jsonl")
    rows = train + val

    pool = ValuePool()
    places = PlaceFacts(pool.by_label)
    case_texts = load_case_texts()

    report = {
        "accepted_rows": len(rows),
        "split_counts": {"train": len(train), "val": len(val)},
        "stop_reason": manifest.get("stop_reason"),
        "target_not_source": [],
        "split_straddle": [],
        "insertion_failures": [],
        "form_syntax_values": [],
        "contradictions": [],
        "duplicate_values": [],
        "missing_case_text": [],
    }

    doc_split = {}
    value_rows = defaultdict(list)
    inserted = 0

    for row in rows:
        uid = row["uid"]
        case_id, start, end = _parse_uid(uid)
        text = case_texts.get(case_id)
        if text is None:
            report["missing_case_text"].append(uid)
        elif text[start:end] != row["target"]:
            report["target_not_source"].append(uid)

        prior = doc_split.setdefault(row["source_doc"], row["split"])
        if prior != row["split"]:
            report["split_straddle"].append(row["source_doc"])

        check = check_insertion_only(
            row["target"],
            row["input"],
            [(i["label"], i["value"]) for i in row["insertions"]],
        )
        if not check.ok:
            report["insertion_failures"].append({"uid": uid, "reasons": check.reasons})

        already = existing_labels(row["target"], places)
        for ins in row["insertions"]:
            label, value = ins["label"], ins["value"]
            inserted += 1
            reason = filter_reason(label, value)
            if reason is not None:
                report["form_syntax_values"].append(
                    {"uid": uid, "label": label, "value": value, "reason": reason}
                )
            if label in already:
                report["contradictions"].append(
                    {"uid": uid, "label": label, "value": value}
                )
            value_rows[(label, value)].append(uid)

    report["insertions_total"] = inserted
    report["distinct_inserted_values"] = len(value_rows)
    if not pool.exhausted:
        report["duplicate_values"] = [
            {"label": k[0], "value": k[1], "rows": v}
            for k, v in sorted(value_rows.items())
            if len(v) > 1
        ]

    print(json.dumps(
        {
            k: (v if not isinstance(v, list) else len(v))
            for k, v in report.items()
        },
        indent=2,
    ))
    print("split_straddle docs:", len(set(report["split_straddle"])))
    print("contradictions:", report["contradictions"][:10])
    print("form_syntax_values:", report["form_syntax_values"][:10])
    print("duplicates:", report["duplicate_values"][:10])

    # Deterministic eyeball sample: stride through the rows.
    n = len(rows)
    k = min(args.sample, n)
    if k:
        step = max(1, n // k)
        sample = [rows[(i * step) % n] for i in range(k)]
    else:
        sample = []
    sample_path = artifacts / "eyeball_sample.txt"
    with sample_path.open("w", encoding="utf-8") as fh:
        for row in sample:
            fh.write("=" * 100 + "\n")
            fh.write(f"{row['uid']}  [{row['split']}]\n")
            fh.write("insertions: " + json.dumps(
                [{"label": i["label"], "value": i["value"]} for i in row["insertions"]],
                ensure_ascii=False,
            ) + "\n")
            fh.write("INPUT:\n" + row["input"] + "\n\n")
    print(f"eyeball sample: {len(sample)} rows -> {sample_path}")

    (artifacts / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
