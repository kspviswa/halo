#!/usr/bin/env python3
"""Convert the privacy-rewrite dataset into Halo's SFT chat format.

    .venv/bin/python make_sft_data.py --src data/dataset_final --out data/sft

Halo reads a local directory holding ``train`` and ``test`` data files (``.jsonl``),
and a ``conversation_field`` naming a column of ``[{role, content}, ...]`` dicts.

Row mapping:

    user       the identifier-laden passage (``input``)
    assistant  the clean passage (``target``), byte-identical to the source report

The system turn states the task once, in the same words for every row, so the
model learns the rewrite from the pairs and not from a prompt that drifts.

Nothing else is emitted. No row is dropped, reordered or rewritten: the split
assignment in ``dataset_final`` is copied through unchanged so no report can
straddle train and test.
"""

import argparse
import json
from pathlib import Path

SYSTEM = (
    "You rewrite a passage so that no personal detail survives. Remove every name, "
    "number, address, date and any combination that could single out one person. "
    "Keep the meaning and the prose. Return only the rewritten passage."
)


def to_messages(row: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": row["input"]},
            {"role": "assistant", "content": row["target"]},
        ]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/dataset_final")
    ap.add_argument("--out", default="data/sft")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Halo wants train + test. The dataset's validation split becomes Halo's test split.
    mapping = {"train": "train", "val": "test"}
    counts = {}

    for src_split, dst_split in mapping.items():
        rows = [json.loads(line) for line in (src / f"{src_split}.jsonl").open()]
        target_file = out / f"{dst_split}.jsonl"
        with target_file.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(to_messages(row), ensure_ascii=False) + "\n")
        counts[dst_split] = len(rows)

    # The split rule is a claim about the data, so carry the evidence with it.
    docs = {"train": set(), "test": set()}
    for src_split, dst_split in mapping.items():
        for line in (src / f"{src_split}.jsonl").open():
            docs[dst_split].add(json.loads(line)["source_doc"])
    straddle = docs["train"] & docs["test"]
    if straddle:
        raise SystemExit(f"{len(straddle)} reports straddle train and test — refusing to write")

    manifest = {
        "source": str(src),
        "format": "halo-sft-chat",
        "conversation_field": "messages",
        "counts": counts,
        "reports": {k: len(v) for k, v in docs.items()},
        "reports_straddling_splits": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    print(json.dumps(manifest, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
