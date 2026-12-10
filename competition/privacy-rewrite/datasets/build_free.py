#!/usr/bin/env python3
"""Free-model continuation of dataset3 (job 204).

    .venv/bin/python build_free.py --target 75399 --concurrency 4

Rules carried over from job 202:

* the target of every row is the source passage, byte-identical;
* the model may only insert text (word-token diff rejects delete/replace);
* no form-syntax value, no space-format coordinate, no sentence fragment;
* no label whose fact the passage already states;
* split by report, never by passage;
* no report reused from dataset3, no ``(label, value)`` pair reused;
* no ``random``; a row the model fails is rejected, never synthesised.

Rows are appended the moment they pass validation. The manifest is rewritten
every ``--snapshot-every`` accepted rows. Nothing holds the dataset in memory.

The code proves the prose survived. It cannot judge whether the result reads
well, and it makes no such claim.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from clean_pass import is_defective
from prw import config
from prw.build import clean_output, draw_group
from prw.contradict import PlaceFacts, existing_labels
from prw.download import load_commit_shas
from prw.free_client import FreeClient
from prw.passages import Passage, iter_passages, passage_uid
from prw.text import check_insertion_only
from prw.values import Value, ValuePool
from prw.writer import write_manifest


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class ModelState:
    id: str
    accepted: int = 0
    invocations: int = 0
    attempted_items: int = 0
    rejections: Counter = field(default_factory=Counter)
    batch_size: int = config.FREE_INITIAL_BATCH
    consec_parse: int = 0
    consec_errors: int = 0
    status: str = "active"  # active | exhausted | unavailable | error
    batch_sizes_used: List[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "invocations": self.invocations,
            "attempted_items": self.attempted_items,
            "rejections_by_reason": dict(sorted(self.rejections.items())),
            "batch_size": self.batch_size,
            "batch_sizes_used": sorted(set(self.batch_sizes_used)),
            "status": self.status,
        }


def load_dataset3(used_docs: set, used_pairs: set, dataset_dir: Path = config.FULL_OUT) -> None:
    """Stream dataset3's rows to collect its reports and ``(label, value)`` pairs."""
    for split in ("train", "val"):
        path = dataset_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                used_docs.add(row["source_doc"])
                for ins in row["insertions"]:
                    used_pairs.add((ins["label"], ins["value"]))


def load_existing(
    out_dir: Path,
    done_uids: set,
    used_pairs: set,
    split_counts: Counter,
    per_model: Dict[str, ModelState],
    value_to_rows: Dict[str, List[str]],
) -> int:
    """Stream a partial dataset3b so a relaunch resumes instead of duplicating."""
    accepted = 0
    for split in ("train", "val"):
        path = out_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"warning: ignoring truncated tail in {path}",
                        file=sys.stderr,
                    )
                    break
                accepted += 1
                done_uids.add(row["uid"])
                split_counts[row["split"]] += 1
                model = row.get("model") or "unknown"
                if model not in per_model:
                    per_model[model] = ModelState(model)
                per_model[model].accepted += 1
                for ins in row["insertions"]:
                    used_pairs.add((ins["label"], ins["value"]))
                    value_to_rows.setdefault(ins["value"], []).append(row["uid"])
    return accepted


class FreeBuilder:
    def __init__(
        self,
        target_rows: int,
        values_per_row: int,
        out_dir: Path,
        concurrency: int,
        client: Optional[FreeClient] = None,
        pool: Optional[ValuePool] = None,
        passages: Optional[Iterable[Passage]] = None,
        used_docs: Optional[set] = None,
        used_pairs: Optional[set] = None,
        model_order: Optional[List[str]] = None,
        snapshot_every: int = config.FREE_SNAPSHOT_EVERY,
        log_every: int = config.FREE_LOG_EVERY,
        max_hours: float = 0.0,
        max_value_retries: int = config.FREE_MAX_VALUE_RETRIES,
        resume: bool = True,
        fresh: bool = False,
        verbose: bool = True,
    ):
        self.target_rows = target_rows
        self.values_per_row = values_per_row
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.concurrency = max(1, concurrency)
        self.snapshot_every = snapshot_every
        self.log_every = log_every
        self.max_hours = max_hours
        self.max_value_retries = max_value_retries
        self.verbose = verbose
        self.model_order = list(model_order or config.FREE_MODEL_ORDER)

        self.done_uids: set = set()
        self.used_docs: set = set(used_docs or ())
        self.used_pairs: set = set(used_pairs or ())
        self.split_counts: Counter = Counter()
        self.value_to_rows: Dict[str, List[str]] = {}
        self.per_model: Dict[str, ModelState] = {
            m: ModelState(m) for m in self.model_order
        }

        if fresh:
            for name in ("train.jsonl", "val.jsonl"):
                (self.out_dir / name).write_text("", encoding="utf-8")
        self.accepted = 0
        if resume and not fresh:
            self.accepted = load_existing(
                self.out_dir,
                self.done_uids,
                self.used_pairs,
                self.split_counts,
                self.per_model,
                self.value_to_rows,
            )

        self.rejections: Counter = Counter()
        self.rejections_by_model: Dict[str, Counter] = {
            m: Counter() for m in self.model_order
        }
        self.deferrals: Counter = Counter()
        self.value_retry: Counter = Counter()
        self.invocations = 0
        self.items_attempted = 0
        self.exhausted_order: List[str] = []
        self.batch_size_history: List[dict] = []
        self.effective_concurrency = self.concurrency
        self.quota_events = 0
        self.concurrency_history: List[dict] = [
            {"at": _now(), "concurrency": self.effective_concurrency, "reason": "initial"}
        ]
        self.started = time.time()
        try:
            self._shas = load_commit_shas()
        except Exception:
            self._shas = {}

        self.client = client or FreeClient()
        if pool is None:
            pool = ValuePool(
                exclude_pairs=self.used_pairs,
                value_predicate=lambda label, value: is_defective(label, value) is None,
            )
        self.pool = pool
        self.places = PlaceFacts(getattr(pool, "full_by_label", pool.by_label))
        self._passage_iter = iter(passages) if passages is not None else iter_passages()
        self._fresh = self._fresh_passages()

        self._train_fh = (self.out_dir / "train.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        )
        self._val_fh = (self.out_dir / "val.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        )
        self._last_snapshot = self.accepted
        self._stop_reason: Optional[str] = None
        self._pending_stop: Optional[str] = None

    # -- helpers ---------------------------------------------------------
    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"{_now()} {message}", flush=True)

    def _fresh_passages(self):
        for passage in self._passage_iter:
            if passage.source_doc in self.used_docs:
                continue
            if passage_uid(passage) in self.done_uids:
                continue
            yield passage

    def _active_model(self) -> Optional[ModelState]:
        for state in self.per_model.values():
            if state.status == "active":
                return state
        return None

    def _reject(self, state: ModelState, item: dict, reason: str) -> None:
        self.rejections[reason] += 1
        state.rejections[reason] += 1
        self.rejections_by_model.setdefault(state.id, Counter())[reason] += 1
        self._requeue(item["group"])

    def _requeue(self, group: List[Value]) -> None:
        for value in group:
            key = (value.label, value.value)
            self.value_retry[key] += 1
            if self.value_retry[key] <= self.max_value_retries:
                self.pool.requeue([value])

    def _take_batch(self, state: ModelState) -> Tuple[List[dict], Optional[str]]:
        items: List[dict] = []
        why: Optional[str] = None
        while len(items) < state.batch_size:
            try:
                passage = next(self._fresh)
            except StopIteration:
                why = "corpus_exhausted"
                break
            existing = existing_labels(passage.text, self.places)
            group = draw_group(
                self.pool,
                passage.text,
                self.values_per_row,
                existing,
                self.deferrals,
            )
            if not group:
                if self.pool.exhausted:
                    why = "pool_exhausted"
                    break
                continue
            if len(group) < self.values_per_row:
                self.pool.requeue(group)
                continue
            items.append(
                {
                    "id": passage_uid(passage),
                    "passage": passage,
                    "group": group,
                    "existing": existing,
                }
            )
        return items, why

    @staticmethod
    def _prompt_items(items: List[dict]) -> List[dict]:
        return [
            {
                "id": item["id"],
                "passage": item["passage"].text,
                "pairs": [(v.label, v.value) for v in item["group"]],
            }
            for item in items
        ]

    def _validate(self, item: dict, modified: str):
        passage = item["passage"]
        group = item["group"]
        if not modified or not modified.strip():
            return "empty_output", None
        if modified.strip() == passage.text.strip():
            return "no_op", None
        check = check_insertion_only(
            passage.text, modified, [(v.label, v.value) for v in group]
        )
        if not check.ok:
            return (check.reasons[0] if check.reasons else "unknown"), None
        already = item["existing"]
        for value in group:
            if is_defective(value.label, value.value) is not None:
                return "residual_defect", None
            if value.label in already:
                return "contradiction", None
        return None, check.insertions

    def _accept(self, state: ModelState, item: dict, modified: str, insertions) -> None:
        passage = item["passage"]
        uid = item["id"]
        row = {
            "uid": uid,
            "source_doc": passage.source_doc,
            "split": passage.split,
            "input": modified,
            "target": passage.text,
            "insertions": [
                {"value": ins.value, "label": ins.label, "offset": ins.offset}
                for ins in insertions
            ],
            "model": state.id,
        }
        handle = self._val_fh if passage.split == "val" else self._train_fh
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()

        self.accepted += 1
        state.accepted += 1
        self.split_counts[passage.split] += 1
        self.done_uids.add(uid)
        for value in item["group"]:
            self.used_pairs.add((value.label, value.value))
            self.value_to_rows.setdefault(value.value, []).append(uid)

        if self.log_every and self.accepted % self.log_every == 0:
            elapsed = time.time() - self.started
            rate = self.accepted / elapsed * 3600 if elapsed else 0.0
            self._log(
                f"progress accepted={self.accepted}/{self.target_rows} "
                f"model={state.id} batch={state.batch_size} "
                f"invocations={self.invocations} "
                f"splits={dict(self.split_counts)} rows_per_h={rate:.1f} "
                f"rejections={dict(self.rejections)}"
            )
        if (
            self.snapshot_every
            and self.accepted - self._last_snapshot >= self.snapshot_every
        ):
            self._snapshot("in_progress")
            self._last_snapshot = self.accepted
            self._log(f"snapshot written at {self.accepted} rows")

    def _process(
        self, state: ModelState, items: List[dict], result, retried: bool = False
    ) -> None:
        kind = result.error_kind
        if kind == "quota":
            state.status = "exhausted"
            self.exhausted_order.append(state.id)
            self.quota_events += 1
            target = 2 if self.quota_events == 1 else 1
            if target < self.effective_concurrency:
                self.effective_concurrency = target
                self.concurrency_history.append(
                    {
                        "at": _now(),
                        "concurrency": self.effective_concurrency,
                        "reason": f"quota_{self.quota_events}",
                    }
                )
            self._log(
                f"model exhausted (quota): {state.id}: {result.error} "
                f"concurrency={self.effective_concurrency}"
            )
            for item in items:
                self._requeue(item["group"])
            return
        if kind == "unavailable":
            state.status = "unavailable"
            self.exhausted_order.append(state.id)
            self._log(f"model unavailable: {state.id}: {result.error}")
            for item in items:
                self._requeue(item["group"])
            return
        if kind in ("parse", "empty", "transient"):
            if kind == "parse":
                state.consec_parse += 1
                if (
                    state.consec_parse >= 2
                    and state.batch_size > config.FREE_REDUCED_BATCH
                ):
                    state.batch_size = config.FREE_REDUCED_BATCH
                    self._log(
                        f"batch reduced to {state.batch_size} for {state.id} "
                        f"after {state.consec_parse} parse failures"
                    )
                elif (
                    state.consec_parse >= 4
                    and state.batch_size > config.FREE_MIN_BATCH
                ):
                    state.batch_size = config.FREE_MIN_BATCH
                    self._log(
                        f"batch reduced to {state.batch_size} for {state.id} "
                        f"after {state.consec_parse} parse failures"
                    )
                if (
                    state.consec_parse >= config.FREE_MAX_CONSEC_PARSE
                    and state.status == "active"
                ):
                    state.status = "error"
                    self.exhausted_order.append(state.id)
                    self._log(
                        f"model disabled after {state.consec_parse} parse failures: "
                        f"{state.id}"
                    )
            if not retried and len(items) > 1 and kind in ("parse", "empty", "transient"):
                half = max(1, len(items) // 2)
                self._log(
                    f"retrying {len(items)} items at <= {half} per call for {state.id} "
                    f"({kind})"
                )
                for start in range(0, len(items), half):
                    if state.status != "active":
                        for item in items[start:]:
                            self._requeue(item["group"])
                        break
                    chunk = items[start : start + half]
                    state.invocations += 1
                    self.invocations += 1
                    state.attempted_items += len(chunk)
                    self.items_attempted += len(chunk)
                    state.batch_sizes_used.append(len(chunk))
                    self.batch_size_history.append(
                        {
                            "at": _now(),
                            "model": state.id,
                            "size": len(chunk),
                            "reason": f"retry_{kind}",
                        }
                    )
                    retry = self.client.invoke(
                        state.id, self._prompt_items(chunk)
                    )
                    self._process(state, chunk, retry, retried=True)
                return
            reason = "parse_error" if kind == "parse" else kind
            for item in items:
                self._reject(state, item, reason)
            if kind == "transient":
                state.consec_errors += 1
                self._log(
                    f"transient on {state.id} "
                    f"({state.consec_errors} in a row): {result.error}"
                )
                if state.consec_errors >= config.FREE_MAX_CONSEC_TRANSIENT:
                    state.status = "error"
                    self.exhausted_order.append(state.id)
                    self._log(
                        f"model disabled after {state.consec_errors} transient "
                        f"errors: {state.id}"
                    )
            return

        # A parseable array: reset the consecutive-parse counter. If a smaller
        # retry is what got through, keep that size for this model.
        state.consec_parse = 0
        state.consec_errors = 0
        if retried and len(items) < state.batch_size:
            state.batch_size = len(items)
            self._log(
                f"batch size adopted as {state.batch_size} for {state.id} "
                f"after a successful retry"
            )
        for item in items:
            uid = item["id"]
            rewritten = result.results.get(uid)
            if rewritten is None:
                self._reject(state, item, "missing_item")
                continue
            modified = clean_output(rewritten)
            reason, insertions = self._validate(item, modified)
            if reason:
                self._reject(state, item, reason)
                continue
            self._accept(state, item, modified, insertions)

    # -- manifest --------------------------------------------------------
    def _manifest(self, stop_reason: str) -> dict:
        attempts = self.items_attempted
        rejected = sum(self.rejections.values())
        return {
            "dataset": "dataset3b",
            "model_order": self.model_order,
            "accepted_rows": self.accepted,
            "target_rows": self.target_rows,
            "values_per_row": self.values_per_row,
            "stop_reason": stop_reason,
            "split_counts": {
                "train": self.split_counts.get("train", 0),
                "val": self.split_counts.get("val", 0),
            },
            "hf_commit_shas": self._shas,
            "value_filter": self.pool.filter_stats,
            "value_pool": {
                "labels": len(self.pool.labels),
                "distinct_label_value": self.pool.distinct_values,
                "distinct_text": self.pool.distinct_text,
            },
            "draw_deferrals_by_reason": dict(sorted(self.deferrals.items())),
            "per_model": {m: s.as_dict() for m, s in self.per_model.items()},
            "models_exhausted_in_order": list(self.exhausted_order),
            "invocations": self.invocations,
            "attempts": {
                "total": attempts,
                "accepted": self.accepted,
                "rejected": rejected,
                "rejection_rate": (rejected / attempts) if attempts else 0.0,
            },
            "rejections_by_reason": dict(sorted(self.rejections.items())),
            "rejections_by_model": {
                model: dict(sorted(counter.items()))
                for model, counter in sorted(self.rejections_by_model.items())
                if counter
            },
            "concurrency": self.concurrency,
            "effective_concurrency": self.effective_concurrency,
            "concurrency_history": self.concurrency_history,
            "batch_size_history": self.batch_size_history,
            "started_at": datetime.fromtimestamp(
                self.started, timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updated_at": _now(),
            "wall_clock_seconds": round(time.time() - self.started, 3),
            "value_to_rows": self.value_to_rows,
        }

    def _snapshot(self, stop_reason: str) -> None:
        write_manifest(self.out_dir / "manifest.json", self._manifest(stop_reason))

    # -- main loop -------------------------------------------------------
    def run(self) -> dict:
        self._log(
            f"start: accepted={self.accepted} target={self.target_rows} "
            f"concurrency={self.concurrency} values_per_row={self.values_per_row} "
            f"models={len(self.model_order)} used_pairs={len(self.used_pairs)} "
            f"used_docs={len(self.used_docs)}"
        )
        try:
            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                inflight = deque()
                while self._stop_reason is None and self.accepted < self.target_rows:
                    if self.max_hours and (
                        time.time() - self.started > self.max_hours * 3600
                    ):
                        self._stop_reason = "max_hours"
                        break
                    while (
                        len(inflight) < self.effective_concurrency
                        and self._pending_stop is None
                    ):
                        state = self._active_model()
                        if state is None:
                            self._pending_stop = "quota_exhausted"
                            if not inflight:
                                self._stop_reason = "quota_exhausted"
                            break
                        items, why = self._take_batch(state)
                        if not items:
                            self._pending_stop = why or "corpus_exhausted"
                            if not inflight:
                                self._stop_reason = self._pending_stop
                            break
                        state.invocations += 1
                        self.invocations += 1
                        state.attempted_items += len(items)
                        self.items_attempted += len(items)
                        state.batch_sizes_used.append(len(items))
                        self.batch_size_history.append(
                            {
                                "at": _now(),
                                "model": state.id,
                                "size": len(items),
                                "reason": "batch",
                            }
                        )
                        future = executor.submit(
                            self.client.invoke, state.id, self._prompt_items(items)
                        )
                        inflight.append((future, state, items))
                        if why:
                            self._pending_stop = why
                    if self._stop_reason is not None:
                        break
                    if not inflight:
                        self._stop_reason = self._pending_stop or "corpus_exhausted"
                        break
                    future, state, items = inflight.popleft()
                    result = future.result()
                    self._process(state, items, result)
                    if self._pending_stop and not inflight:
                        self._stop_reason = self._pending_stop
        finally:
            self._train_fh.close()
            self._val_fh.close()

        if self._stop_reason is None:
            if self.accepted >= self.target_rows:
                self._stop_reason = "target_reached"
            else:
                self._stop_reason = "complete"

        manifest = self._manifest(self._stop_reason)
        write_manifest(self.out_dir / "manifest.json", manifest)
        self._log(
            f"stop: reason={self._stop_reason} accepted={self.accepted} "
            f"splits={dict(self.split_counts)} invocations={self.invocations} "
            f"rejections={dict(self.rejections)} "
            f"models={ {m: s.status for m, s in self.per_model.items()} }"
        )
        return manifest


def build_free(
    target_rows: int = config.TARGET_ROWS_TOTAL - 24_601,
    values_per_row: int = config.FREE_VALUES_PER_ROW,
    out_dir: Path = config.FREE_OUT,
    concurrency: int = config.FREE_CONCURRENCY,
    client: Optional[FreeClient] = None,
    pool: Optional[ValuePool] = None,
    passages: Optional[Iterable[Passage]] = None,
    used_docs: Optional[set] = None,
    used_pairs: Optional[set] = None,
    model_order: Optional[List[str]] = None,
    snapshot_every: int = config.FREE_SNAPSHOT_EVERY,
    log_every: int = config.FREE_LOG_EVERY,
    max_hours: float = 0.0,
    resume: bool = True,
    fresh: bool = False,
    verbose: bool = True,
) -> dict:
    if used_docs is None or used_pairs is None:
        docs, pairs = set(), set()
        load_dataset3(docs, pairs)
        used_docs = docs if used_docs is None else used_docs
        used_pairs = pairs if used_pairs is None else used_pairs
    builder = FreeBuilder(
        target_rows=target_rows,
        values_per_row=values_per_row,
        out_dir=Path(out_dir),
        concurrency=concurrency,
        client=client,
        pool=pool,
        passages=passages,
        used_docs=used_docs,
        used_pairs=used_pairs,
        model_order=model_order,
        snapshot_every=snapshot_every,
        log_every=log_every,
        max_hours=max_hours,
        resume=resume,
        fresh=fresh,
        verbose=verbose,
    )
    return builder.run()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target",
        type=int,
        default=config.TARGET_ROWS_TOTAL - 24_601,
        help="free-run rows to add (total target 100000 minus dataset3's 24601)",
    )
    ap.add_argument("--values-per-row", type=int, default=config.FREE_VALUES_PER_ROW)
    ap.add_argument("--out", default=str(config.FREE_OUT))
    ap.add_argument("--concurrency", type=int, default=config.FREE_CONCURRENCY)
    ap.add_argument("--snapshot-every", type=int, default=config.FREE_SNAPSHOT_EVERY)
    ap.add_argument("--log-every", type=int, default=config.FREE_LOG_EVERY)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument(
        "--models",
        default=None,
        help="comma-separated model ids to try, in order (default: the full list)",
    )
    ap.add_argument("--fresh", action="store_true", help="truncate dataset3b first")
    ap.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    args = ap.parse_args()

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else None
    )
    build_free(
        target_rows=args.target,
        values_per_row=args.values_per_row,
        out_dir=Path(args.out),
        concurrency=args.concurrency,
        model_order=models,
        snapshot_every=args.snapshot_every,
        log_every=args.log_every,
        max_hours=args.max_hours,
        resume=args.resume,
        fresh=args.fresh,
    )


if __name__ == "__main__":
    main()
