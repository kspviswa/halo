"""Build dataset3 rows: passages from dataset1 with dataset2 values inserted.

The model only ever produces the ``input``. The ``target`` is the source
passage, copied verbatim. A row is kept only if the model output differs from
the passage by insertions alone (word-token diff) and every chosen value sits
inside an inserted span. That check proves the prose survived; it does not
prove the result reads well.

Rule 1 (the value filter) is applied in ``prw.values``. Rule 2 (no
contradicting label) is applied here: a label whose fact the passage already
states is never offered.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import config
from .budget import fetch_balance_usd
from .contradict import PlaceFacts, existing_labels
from .download import ensure_inputs
from .model import ModelClient, build_messages, request_id
from .passages import iter_passages, passage_uid
from .text import check_insertion_only
from .values import Value, ValuePool
from .writer import write_dataset, write_manifest

ROUND_MAX = 100


def clean_output(text: str) -> str:
    """Strip formatting the model may wrap around the passage.

    Only whitespace, code fences, a leading label and matching outer quotes are
    removed. The insertion check runs on the result, so any real edit still
    fails the row.
    """
    t = (text or "").strip()
    if t.startswith("```") and t.endswith("```"):
        t = t[3:-3].strip()
        if "\n" in t:
            first, rest = t.split("\n", 1)
            if first.strip().lower() in ("", "text", "plaintext", "markdown"):
                t = rest.strip()
    lowered = t.lower()
    for prefix in (
        "rewritten passage:",
        "rewritten text:",
        "here is the rewritten passage:",
        "output:",
    ):
        if lowered.startswith(prefix):
            t = t[len(prefix) :].strip()
            lowered = t.lower()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'", "\u201c", "\u201d"):
        t = t[1:-1].strip()
    return t


_BOUNDARY_RE_CACHE: Dict[str, "re.Pattern[str]"] = {}


def value_present(text: str, value: str) -> bool:
    """Whether ``value`` already appears in ``text``.

    Short numeric values and short all-caps codes are matched on word
    boundaries (so age ``18`` is not "present" inside ``2018``), everything
    else as a case-insensitive substring.
    """
    if not value:
        return False
    if len(value) <= 3 and (value.isdigit() or value.isupper()):
        pat = _BOUNDARY_RE_CACHE.get(value)
        if pat is None:
            pat = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])"
            )
            _BOUNDARY_RE_CACHE[value] = pat
        return pat.search(text) is not None
    return value.lower() in text.lower()


def draw_group(
    pool: ValuePool,
    passage_text: str,
    per_group: int,
    existing,
    deferrals: Counter,
) -> List[Value]:
    """Draw values whose label the passage does not already state and whose
    value is not already present. Clashing values are deferred, not reused."""
    kept: List[Value] = []
    draws = 0
    while len(kept) < per_group and draws < per_group * 40:
        item = pool.next_value()
        if item is None:
            break
        draws += 1
        if item.label in existing:
            deferrals["label_conflict"] += 1
            pool.defer([item])
            continue
        if value_present(passage_text, item.value):
            deferrals["value_present"] += 1
            pool.defer([item])
            continue
        kept.append(item)
    return kept


def _try_balance(balance_fn: Callable[[], float]) -> Optional[float]:
    try:
        return float(balance_fn())
    except Exception:
        return None


def build(
    target_rows: int = config.TARGET_ROWS,
    values_per_row: int = config.VALUES_PER_ROW,
    use_batch: bool = True,
    requeue_rejected: bool = False,
    out_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    verbose: bool = True,
    client: Optional[ModelClient] = None,
    max_attempts: Optional[int] = None,
    balance_fn: Optional[Callable[[], float]] = None,
    stop_below_usd: float = config.BUDGET_STOP_USD,
    snapshot_every: int = config.SNAPSHOT_EVERY,
) -> dict:
    out_dir = out_dir or config.PILOT_OUT
    shas = ensure_inputs()

    pool = ValuePool()
    places = PlaceFacts(pool.by_label)
    passages = iter_passages()
    if client is None:
        client = ModelClient(cache_path=cache_path, use_batch=use_batch)
    balance_fn = balance_fn or fetch_balance_usd

    rows: List[dict] = []
    attempts: List[dict] = []
    rejections: Counter = Counter()
    deferrals: Counter = Counter()
    balance_checks: List[float] = []
    spent = 0.0
    accepted = 0
    stop_reason: Optional[str] = None
    last_snapshot = 0

    start_balance = _try_balance(balance_fn)
    if start_balance is not None:
        balance_checks.append(start_balance)
    if start_balance is not None and start_balance < stop_below_usd:
        stop_reason = "budget"
        if verbose:
            print(f"[build] start balance ${start_balance:.4f} below threshold; stopping")

    while stop_reason is None and accepted < target_rows:
        if max_attempts is not None and len(attempts) >= max_attempts:
            stop_reason = "attempt_limit"
            break

        balance = _try_balance(balance_fn)
        if balance is None:
            stop_reason = "balance_unavailable"
            break
        balance_checks.append(balance)
        if balance < stop_below_usd:
            stop_reason = "budget"
            if verbose:
                print(f"[build] balance ${balance:.4f} below ${stop_below_usd:.2f}; stopping")
            break

        need = target_rows - accepted
        round_size = min(ROUND_MAX, max(need * 2, 10))
        if max_attempts is not None:
            round_size = min(round_size, max_attempts - len(attempts))

        round_attempts: List[dict] = []
        for _ in range(round_size):
            passage = next(passages, None)
            if passage is None:
                stop_reason = "corpus_exhausted"
                break
            existing = existing_labels(passage.text, places)
            group = draw_group(pool, passage.text, values_per_row, existing, deferrals)
            if not group:
                stop_reason = "pool_exhausted"
                break
            messages = build_messages(passage.text, group)
            rid = request_id(messages, config.MAX_TOKENS)
            round_attempts.append(
                {
                    "id": rid,
                    "passage": passage,
                    "group": group,
                    "messages": messages,
                }
            )
        if not round_attempts:
            if stop_reason is None:
                stop_reason = "pool_exhausted"
            break

        results = client.run(
            [
                {"id": a["id"], "messages": a["messages"], "max_tokens": config.MAX_TOKENS}
                for a in round_attempts
            ]
        )

        for att in round_attempts:
            if accepted >= target_rows:
                break
            rec = results[att["id"]]
            passage = att["passage"]
            group = att["group"]
            uid = passage_uid(passage)
            cost = float(rec.get("cost") or 0.0)
            spent += cost

            log = {
                "uid": uid,
                "source_doc": passage.source_doc,
                "split": passage.split,
                "labels": [v.label for v in group],
                "values": [v.value for v in group],
                "prompt_tokens": int(rec.get("prompt_tokens") or 0),
                "completion_tokens": int(rec.get("completion_tokens") or 0),
                "cost": cost,
                "endpoint": rec.get("endpoint"),
            }

            if rec.get("error"):
                log["reason"] = "api_error"
                log["error"] = rec["error"]
                rejections["api_error"] += 1
                attempts.append(log)
                if requeue_rejected:
                    pool.requeue(group)
                continue

            if rec.get("finish_reason") == "length":
                log["reason"] = "truncated"
                rejections["truncated"] += 1
                attempts.append(log)
                if requeue_rejected:
                    pool.requeue(group)
                continue

            modified = clean_output(rec.get("text") or "")
            check = check_insertion_only(
                passage.text, modified, [(v.label, v.value) for v in group]
            )
            if not check.ok:
                reason = check.reasons[0] if check.reasons else "unknown"
                log["reason"] = reason
                log["reasons"] = list(check.reasons)
                rejections[reason] += 1
                attempts.append(log)
                if requeue_rejected:
                    pool.requeue(group)
                continue

            row = {
                "uid": uid,
                "source_doc": passage.source_doc,
                "split": passage.split,
                "input": modified,
                "target": passage.text,
                "insertions": [
                    {"value": ins.value, "label": ins.label, "offset": ins.offset}
                    for ins in check.insertions
                ],
            }
            rows.append(row)
            accepted += 1
            log["reason"] = "accepted"
            attempts.append(log)
            if verbose and accepted % 100 == 0:
                print(
                    f"[build] accepted {accepted}, attempts {len(attempts)}, "
                    f"balance ${balance:.4f}, spent ${spent:.4f}"
                )

        if snapshot_every and accepted - last_snapshot >= snapshot_every:
            snap = _make_manifest(
                rows=rows,
                attempts=attempts,
                rejections=rejections,
                deferrals=deferrals,
                shas=shas,
                client=client,
                pool=pool,
                target_rows=target_rows,
                values_per_row=values_per_row,
                spent=spent,
                stop_reason="in_progress",
                start_balance=start_balance,
                end_balance=balance,
                stop_below_usd=stop_below_usd,
                balance_checks=balance_checks,
                use_batch=use_batch,
            )
            write_dataset(out_dir, rows)
            write_manifest(out_dir / "manifest.json", snap)
            last_snapshot = accepted
            if verbose:
                print(f"[build] snapshot: {accepted} rows written to {out_dir}")

    if stop_reason is None:
        if accepted >= target_rows:
            stop_reason = "complete"
        elif max_attempts is not None and len(attempts) >= max_attempts:
            stop_reason = "attempt_limit"
        else:
            stop_reason = "complete"

    end_balance = _try_balance(balance_fn)
    if end_balance is not None:
        balance_checks.append(end_balance)

    manifest = _make_manifest(
        rows=rows,
        attempts=attempts,
        rejections=rejections,
        deferrals=deferrals,
        shas=shas,
        client=client,
        pool=pool,
        target_rows=target_rows,
        values_per_row=values_per_row,
        spent=spent,
        stop_reason=stop_reason,
        start_balance=start_balance,
        end_balance=end_balance,
        stop_below_usd=stop_below_usd,
        balance_checks=balance_checks,
        use_batch=use_batch,
    )

    split_counts = write_dataset(out_dir, rows)
    write_manifest(out_dir / "manifest.json", manifest)
    if verbose:
        print(
            f"[build] wrote {len(rows)} rows ({split_counts}) to {out_dir} "
            f"(stop={stop_reason}, spent ${spent:.6f}, rejections {dict(rejections)})"
        )
    return manifest


def _make_manifest(
    rows: List[dict],
    attempts: List[dict],
    rejections: Counter,
    deferrals: Counter,
    shas: Dict[str, str],
    client: ModelClient,
    pool: ValuePool,
    target_rows: int,
    values_per_row: int,
    spent: float,
    stop_reason: str,
    start_balance: Optional[float],
    end_balance: Optional[float],
    stop_below_usd: float,
    balance_checks: List[float],
    use_batch: bool,
) -> dict:
    split_counts = Counter(r["split"] for r in rows)

    prompt_all = sum(a["prompt_tokens"] for a in attempts)
    completion_all = sum(a["completion_tokens"] for a in attempts)
    accepted_attempts = [a for a in attempts if a["reason"] == "accepted"]
    prompt_acc = sum(a["prompt_tokens"] for a in accepted_attempts)
    completion_acc = sum(a["completion_tokens"] for a in accepted_attempts)
    cost_acc = sum(a["cost"] for a in accepted_attempts)

    value_to_rows: Dict[str, List[str]] = {}
    for row in rows:
        for ins in row["insertions"]:
            value_to_rows.setdefault(ins["value"], []).append(row["uid"])

    n = len(rows)
    rejected = sum(rejections.values())
    total_attempts = len(attempts)
    endpoint_counts = Counter(a.get("endpoint") for a in attempts)

    return {
        "dataset": "dataset3",
        "model": config.MODEL,
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
        "values_per_row": values_per_row,
        "target_rows": target_rows,
        "accepted_rows": n,
        "stop_reason": stop_reason,
        "split_counts": {"train": split_counts.get("train", 0), "val": split_counts.get("val", 0)},
        "hf_commit_shas": shas,
        "value_filter": pool.filter_stats,
        "value_pool": {
            "labels": len(pool.labels),
            "distinct_label_value": pool.distinct_values,
            "distinct_text": pool.distinct_text,
        },
        "draw_deferrals_by_reason": dict(sorted(deferrals.items())),
        "token_usage": {
            "all_attempts": {
                "prompt_tokens": prompt_all,
                "completion_tokens": completion_all,
                "total_tokens": prompt_all + completion_all,
            },
            "accepted_rows": {
                "prompt_tokens": prompt_acc,
                "completion_tokens": completion_acc,
                "total_tokens": prompt_acc + completion_acc,
            },
            "per_row_avg": {
                "prompt_tokens": (prompt_acc / n) if n else 0.0,
                "completion_tokens": (completion_acc / n) if n else 0.0,
                "total_tokens": ((prompt_acc + completion_acc) / n) if n else 0.0,
            },
        },
        "cost_usd": {
            "total_spent": spent,
            "accepted_rows_cost": cost_acc,
            "per_row_avg_accepted": (cost_acc / n) if n else 0.0,
            "ceiling": None,
            "note": "no cost ceiling; the OpenRouter key's hard limit is the ceiling",
        },
        "budget": {
            "start_balance_usd": start_balance,
            "end_balance_usd": end_balance,
            "stop_below_usd": stop_below_usd,
            "checks": balance_checks,
        },
        "attempts": {
            "total": total_attempts,
            "accepted": n,
            "rejected": rejected,
            "rejection_rate": (rejected / total_attempts) if total_attempts else 0.0,
        },
        "rejections_by_reason": dict(sorted(rejections.items())),
        "endpoint": {
            "batch_requested": use_batch,
            "batch_blocked": client.batch_blocked,
            "batch_error": client.batch_error,
            "counts": dict(sorted(endpoint_counts.items())),
        },
        "value_to_rows": {k: value_to_rows[k] for k in sorted(value_to_rows)},
        "rows": [
            {
                "uid": r["uid"],
                "source_doc": r["source_doc"],
                "split": r["split"],
                "insertions": r["insertions"],
            }
            for r in rows
        ],
        "attempt_log": attempts,
    }
