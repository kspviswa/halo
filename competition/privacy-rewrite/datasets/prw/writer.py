"""Deterministic JSONL and manifest writers.

Every file is written to a temporary sibling and renamed into place, so an
interrupted run never leaves a half-written JSONL.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    lines = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    _atomic_write_text(path, lines)


def read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_manifest(path: Path, manifest: dict) -> None:
    text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    _atomic_write_text(path, text)


def write_dataset(out_dir: Path, rows: Iterable[dict]) -> dict:
    """Split rows by their ``split`` field into train.jsonl and val.jsonl."""
    train: List[dict] = []
    val: List[dict] = []
    for row in rows:
        if row["split"] == "val":
            val.append(row)
        else:
            train.append(row)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    return {"train": len(train), "val": len(val)}
