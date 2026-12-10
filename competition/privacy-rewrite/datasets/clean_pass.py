"""Mechanical cleanup pass over dataset3.

Removes rows' defective insertions by deleting the whole sentence that carries them,
then re-derives every remaining insertion offset from the value strings and re-checks
that the target is still a subsequence of the input.

No model calls. Deterministic. Prints what it changed and writes nothing unless --apply.

Defect classes:
  space_coordinate  a coordinate pair written with a space, "-0.2147 78.5124"
  sentence_slice    a value that is a fragment of a sentence, not a single datum
"""

import argparse
import json
import re
import shutil
from difflib import SequenceMatcher
from pathlib import Path

DATA = Path(__file__).parent / "data" / "dataset3"
FILES = ("train.jsonl", "val.jsonl")

SPACE_COORD = re.compile(r"-?\d{1,3}\.\d{3,}\s+-?\d{1,3}\.\d{3,}")
SENTENCE_SLICE = re.compile(r"\.\s+[A-Z]|\.$")


def is_defective(label: str, value: str) -> str | None:
    v = value.strip()
    if SPACE_COORD.fullmatch(v):
        return "space_coordinate"
    if len(v) > 25 and SENTENCE_SLICE.search(v):
        return "sentence_slice"
    return None


def sentence_bounds(text: str, offset: int, length: int) -> tuple[int, int]:
    """Start and end of the sentence that contains text[offset:offset+length]."""
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+", text[:offset]):
        start = m.end()
    end_match = re.search(r"[.!?](?=\s|$)", text[offset + length:])
    end = offset + length + (end_match.end() if end_match else 0)
    while end < len(text) and text[end] == " ":
        end += 1
    return start, end


def rederive(input_text: str, target: str, insertions: list[dict]) -> list[dict] | None:
    """Recompute offsets by locating each surviving value in order. None if a value is gone."""
    out, cursor = [], 0
    for ins in insertions:
        idx = input_text.find(ins["value"], cursor)
        if idx < 0:
            return None
        out.append({"label": ins["label"], "value": ins["value"], "offset": idx})
        cursor = idx + len(ins["value"])
    return out


def insertion_only(input_text: str, target: str) -> bool:
    """True when target is a subsequence of input built from insert-only edits."""
    a = input_text.split()
    b = target.split()
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    stats = {"rows_seen": 0, "rows_changed": 0, "rows_dropped": 0,
             "insertions_removed": 0, "by_class": {}, "by_split": {}}
    kept: dict[str, list[dict]] = {f: [] for f in FILES}

    for fname in FILES:
        for line in (DATA / fname).open():
            row = json.loads(line)
            stats["rows_seen"] += 1
            bad = [(i, is_defective(i["label"], i["value"])) for i in row["insertions"]]
            bad = [(i, c) for i, c in bad if c]
            if not bad:
                kept[fname].append(row)
                continue

            stats["rows_changed"] += 1
            for _, cls in bad:
                stats["by_class"][cls] = stats["by_class"].get(cls, 0) + 1

            # Delete every sentence carrying a defective value, longest span first.
            spans = {sentence_bounds(row["input"], i["offset"], len(i["value"])) for i, _ in bad}
            new_input = row["input"]
            for start, end in sorted(spans, reverse=True):
                new_input = new_input[:start] + new_input[end:]
            new_input = re.sub(r"\s{2,}", " ", new_input).strip()

            survivors = [i for i in row["insertions"] if not is_defective(i["label"], i["value"])]
            rederived = rederive(new_input, row["target"], survivors)

            if not rederived or not insertion_only(new_input, row["target"]):
                if rederived is not None:
                    stats["insertions_removed"] += len(row["insertions"]) - 0
                stats["rows_dropped"] += 1
                continue

            stats["insertions_removed"] += len(row["insertions"]) - len(rederived)
            row["input"] = new_input
            row["insertions"] = rederived
            kept[fname].append(row)
            stats["by_split"][row["split"]] = stats["by_split"].get(row["split"], 0) + 1

    print(json.dumps(stats, indent=2))
    print(f"kept: " + ", ".join(f"{f}={len(kept[f])}" for f in FILES)
          + f"  total={sum(len(v) for v in kept.values())}")

    if args.apply:
        for fname in FILES:
            src = DATA / fname
            tmp = src.with_suffix(".jsonl.tmp")
            with tmp.open("w") as fh:
                for row in kept[fname]:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            shutil.move(tmp, src)
        print("written")


if __name__ == "__main__":
    main()
