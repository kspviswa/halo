#!/usr/bin/env python3
"""CLI for the full dataset3 build (job 202).

    .venv/bin/python build_full.py
    .venv/bin/python build_full.py --target 30000

The key's hard limit is the only ceiling. The build reads the balance at the
start and before each round, stops below ``config.BUDGET_STOP_USD``, and always
writes train.jsonl, val.jsonl and manifest.json from the rows it has.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prw import config
from prw.build import build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=config.TARGET_ROWS_FULL)
    ap.add_argument("--values-per-row", type=int, default=config.VALUES_PER_ROW)
    ap.add_argument("--out", default=str(config.FULL_OUT))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--requeue-rejected", action="store_true", default=True)
    ap.add_argument("--no-requeue-rejected", dest="requeue_rejected", action="store_false")
    ap.add_argument(
        "--no-batch",
        action="store_true",
        default=True,
        help="never touch the batch endpoint (the spec forbids it)",
    )
    ap.add_argument("--batch", dest="no_batch", action="store_false")
    args = ap.parse_args()

    manifest = build(
        target_rows=args.target,
        values_per_row=args.values_per_row,
        use_batch=not args.no_batch,
        requeue_rejected=args.requeue_rejected,
        out_dir=Path(args.out),
        cache_path=Path(args.cache) if args.cache else None,
    )
    del manifest


if __name__ == "__main__":
    main()
