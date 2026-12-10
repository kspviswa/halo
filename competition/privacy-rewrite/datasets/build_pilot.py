#!/usr/bin/env python3
"""CLI for the dataset3 pilot build.

    .venv/bin/python build_pilot.py --target 200
    .venv/bin/python build_pilot.py --dry-run
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from prw import config
from prw.build import build
from prw.passages import iter_passages, split_for_report
from prw.values import ValuePool


def dry_run(limit: int) -> None:
    from prw.download import ensure_inputs

    shas = ensure_inputs()
    pool = ValuePool()
    print("HF commit SHAs:", json.dumps(shas, indent=2))
    print(
        "value pool: labels=%d distinct(label,value)=%d distinct(text)=%d"
        % (len(pool.labels), pool.distinct_values, pool.distinct_text)
    )
    splits = Counter()
    words = []
    for i, passage in enumerate(iter_passages()):
        if i >= limit:
            break
        splits[passage.split] += 1
        words.append(len(passage.text.split()))
    print(f"sampled {sum(splits.values())} passages, splits={dict(splits)}")
    print(
        "passage words: min=%d max=%d mean=%.1f"
        % (min(words), max(words), sum(words) / len(words))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=config.TARGET_ROWS)
    ap.add_argument("--values-per-row", type=int, default=config.VALUES_PER_ROW)
    ap.add_argument("--no-batch", action="store_true", help="skip the batch attempt")
    ap.add_argument("--requeue-rejected", action="store_true")
    ap.add_argument("--out", default=str(config.PILOT_OUT))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-limit", type=int, default=2000)
    args = ap.parse_args()

    if args.dry_run:
        dry_run(args.dry_run_limit)
        return

    from pathlib import Path

    manifest = build(
        target_rows=args.target,
        values_per_row=args.values_per_row,
        use_batch=not args.no_batch,
        requeue_rejected=args.requeue_rejected,
        out_dir=Path(args.out),
        cache_path=Path(args.cache) if args.cache else None,
    )
    summary = {
        "accepted_rows": manifest["accepted_rows"],
        "split_counts": manifest["split_counts"],
        "attempts": manifest["attempts"],
        "rejections_by_reason": manifest["rejections_by_reason"],
        "token_usage": manifest["token_usage"]["accepted_rows"],
        "cost_usd": manifest["cost_usd"],
        "endpoint": manifest["endpoint"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
