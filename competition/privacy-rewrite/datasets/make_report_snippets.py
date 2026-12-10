#!/usr/bin/env python3
"""Generate the verbatim report snippets for job 202 from the built dataset."""

from __future__ import annotations

import json
from pathlib import Path

from prw.writer import read_jsonl

OUT = Path("data/dataset3")
ART = Path("data/verification")


def filter_table(manifest: dict) -> str:
    vf = manifest["value_filter"]
    b = vf["before"]["per_label"]
    a = vf["after"]["per_label"]
    lines = [
        "| label | before | after | dropped |",
        "|---|---:|---:|---:|",
    ]
    for label in sorted(b, key=lambda x: (-(b[x] - a[x]), x)):
        lines.append(f"| `{label}` | {b[label]} | {a[label]} | {b[label]-a[label]} |")
    return "\n".join(lines) + "\n"


def twenty_rows(rows, n=20) -> str:
    rows = sorted(rows, key=lambda r: r["uid"])
    step = max(1, len(rows) // n)
    picked = [rows[(i * step) % len(rows)] for i in range(n)]
    out = []
    for i, row in enumerate(picked):
        ins = ", ".join(f"`{x['label']}`='{x['value']}'" for x in row["insertions"])
        out.append(f"### Row {i} — `{row['uid']}` ({row['split']})")
        out.append("")
        out.append(f"**insertions:** {ins}")
        out.append("")
        out.append("**target (source passage, byte-identical):**")
        out.append("")
        out.append("```text")
        out.append(row["target"])
        out.append("```")
        out.append("")
        out.append("**input (model output):**")
        out.append("")
        out.append("```text")
        out.append(row["input"])
        out.append("```")
        out.append("")
    return "\n".join(out)


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text())
    rows = read_jsonl(OUT / "train.jsonl") + read_jsonl(OUT / "val.jsonl")
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "filter_table.md").write_text(filter_table(manifest), encoding="utf-8")
    (ART / "twenty_rows.md").write_text(twenty_rows(rows), encoding="utf-8")
    print("wrote", ART / "filter_table.md", ART / "twenty_rows.md")


if __name__ == "__main__":
    main()
