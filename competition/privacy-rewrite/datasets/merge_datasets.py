#!/usr/bin/env python3
"""Union dataset3 and dataset3b into dataset_final, then verify the union.

    .venv/bin/python merge_datasets.py
    .venv/bin/python merge_datasets.py --out data/dataset_final --sample 200

dataset3 wins on a report and a uid: a dataset3b row whose ``source_doc`` is
already in dataset3 is dropped, so no report is reused across the two runs.
dataset3's split assignment is copied unchanged. dataset3 rows gain a ``model``
field (from dataset3's manifest) so the union has one schema.

Verification streams the merged files and checks, at zero:

  * target is the source passage, byte-identical
  * no report straddles train and val
  * every row is an insertion-only edit of its target
  * no form-syntax value
  * no residual defect (space coordinate, sentence fragment)
  * no contradicted label
  * no repeated ``(label, value)`` pair
  * no no-op row (input equals target)

The insertion check proves the prose survived. It cannot judge naturalness.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Set

from clean_pass import is_defective
from prw import config
from prw.contradict import PlaceFacts, existing_labels
from prw.download import load_commit_shas
from prw.text import check_insertion_only
from prw.values import ValuePool, filter_reason
from prw.writer import write_manifest

_FAILURE_CAP = 50
_PLACE_LABELS = {"city", "state", "country"}
_TIME_LABELS = {"age", "gender", "date", "date_of_birth", "date_time"}


def _parse_uid(uid: str):
    case_id, rest = uid.rsplit("_p", 1)
    start_s, end_s = rest.split("_", 1)
    return case_id, int(start_s), int(end_s)


def _iter_file(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _iter_dataset(directory: Path) -> Iterable[dict]:
    for split in ("train", "val"):
        yield from _iter_file(directory / f"{split}.jsonl")


def merge_dirs(
    dataset3_dir: Path,
    dataset3b_dir: Path,
    out_dir: Path,
    dataset3_model: Optional[str] = None,
) -> dict:
    """Write the union. Returns counts; does not verify."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_tmp = out_dir / "train.jsonl.tmp"
    val_tmp = out_dir / "val.jsonl.tmp"
    split_counts: Counter = Counter()
    sources = {"dataset3": {"rows": 0}, "dataset3b": {"rows": 0}}
    dropped = {"duplicate_uid": 0, "duplicate_report": 0}
    models: Counter = Counter()
    dataset3_docs: Set[str] = set()
    seen_uids: Set[str] = set()

    with train_tmp.open("w", encoding="utf-8", newline="\n") as train_fh, val_tmp.open(
        "w", encoding="utf-8", newline="\n"
    ) as val_fh:
        def emit(row: dict, source: str) -> None:
            handle = val_fh if row["split"] == "val" else train_fh
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            split_counts[row["split"]] += 1
            sources[source]["rows"] += 1
            if source == "dataset3b":
                models[row.get("model") or "unknown"] += 1

        for row in _iter_dataset(dataset3_dir):
            uid = row["uid"]
            if uid in seen_uids:
                dropped["duplicate_uid"] += 1
                continue
            seen_uids.add(uid)
            dataset3_docs.add(row["source_doc"])
            if "model" not in row and dataset3_model:
                row["model"] = dataset3_model
            emit(row, "dataset3")

        for row in _iter_dataset(dataset3b_dir):
            uid = row["uid"]
            if uid in seen_uids:
                dropped["duplicate_uid"] += 1
                continue
            if row["source_doc"] in dataset3_docs:
                dropped["duplicate_report"] += 1
                continue
            seen_uids.add(uid)
            emit(row, "dataset3b")

    train_tmp.replace(out_dir / "train.jsonl")
    val_tmp.replace(out_dir / "val.jsonl")

    return {
        "accepted_rows": sum(split_counts.values()),
        "split_counts": {
            "train": split_counts.get("train", 0),
            "val": split_counts.get("val", 0),
        },
        "sources": sources,
        "dropped": dropped,
        "models": dict(sorted(models.items())),
        "dataset3_reports": len(dataset3_docs),
    }


def load_case_texts(case_ids: Set[str]) -> Dict[str, str]:
    """Stream MultiCaRe and keep only the case texts the dataset references."""
    import pyarrow.parquet as pq

    out: Dict[str, str] = {}
    reader = pq.ParquetFile(config.MULTICARE_CASES)
    for batch in reader.iter_batches(batch_size=2048, columns=["cases"]):
        for row in batch.to_pylist():
            for case in row["cases"] or []:
                cid = case.get("case_id")
                if cid in case_ids:
                    out[cid] = case.get("case_text") or ""
    return out


def verify_dirs(out_dir: Path, case_texts: Dict[str, str], places: PlaceFacts) -> dict:
    """Stream dataset_final and check every invariant. Returns a report."""
    report = {
        "accepted_rows": 0,
        "split_counts": {"train": 0, "val": 0},
        "target_not_source": [],
        "missing_case_text": [],
        "split_straddle": [],
        "insertion_failures": [],
        "form_syntax_values": [],
        "residual_defects": [],
        "contradictions": [],
        "duplicate_pairs": [],
        "no_op_rows": [],
        "insertions_total": 0,
        "distinct_pairs": 0,
    }
    counts = Counter()
    doc_split: Dict[str, str] = {}
    pair_first: Dict[tuple, str] = {}

    for split in ("train", "val"):
        for row in _iter_file(out_dir / f"{split}.jsonl"):
            report["accepted_rows"] += 1
            report["split_counts"][split] += 1
            uid = row["uid"]
            case_id, start, end = _parse_uid(uid)
            text = case_texts.get(case_id)
            if text is None:
                counts["missing_case_text"] += 1
                if len(report["missing_case_text"]) < _FAILURE_CAP:
                    report["missing_case_text"].append(uid)
            elif text[start:end] != row["target"]:
                counts["target_not_source"] += 1
                if len(report["target_not_source"]) < _FAILURE_CAP:
                    report["target_not_source"].append(uid)

            prior = doc_split.setdefault(row["source_doc"], row["split"])
            if prior != row["split"]:
                counts["split_straddle"] += 1
                if row["source_doc"] not in report["split_straddle"]:
                    report["split_straddle"].append(row["source_doc"])

            if row["input"].strip() == row["target"].strip():
                counts["no_op_rows"] += 1
                if len(report["no_op_rows"]) < _FAILURE_CAP:
                    report["no_op_rows"].append(uid)

            check = check_insertion_only(
                row["target"],
                row["input"],
                [(i["label"], i["value"]) for i in row["insertions"]],
            )
            if not check.ok:
                counts["insertion_failures"] += 1
                if len(report["insertion_failures"]) < _FAILURE_CAP:
                    report["insertion_failures"].append(
                        {"uid": uid, "reasons": check.reasons}
                    )

            insert_labels = {i["label"] for i in row["insertions"]}
            present = None
            if insert_labels & (_PLACE_LABELS | _TIME_LABELS):
                present = existing_labels(row["target"], places)

            for ins in row["insertions"]:
                label, value = ins["label"], ins["value"]
                report["insertions_total"] += 1
                reason = filter_reason(label, value)
                if reason is not None:
                    counts["form_syntax_values"] += 1
                    if len(report["form_syntax_values"]) < _FAILURE_CAP:
                        report["form_syntax_values"].append(
                            {"uid": uid, "label": label, "value": value, "reason": reason}
                        )
                defect = is_defective(label, value)
                if defect is not None:
                    counts["residual_defects"] += 1
                    if len(report["residual_defects"]) < _FAILURE_CAP:
                        report["residual_defects"].append(
                            {"uid": uid, "label": label, "value": value, "class": defect}
                        )
                if present is not None and label in present:
                    counts["contradictions"] += 1
                    if len(report["contradictions"]) < _FAILURE_CAP:
                        report["contradictions"].append(
                            {"uid": uid, "label": label, "value": value}
                        )
                key = (label, value)
                if key in pair_first:
                    counts["duplicate_pairs"] += 1
                    if len(report["duplicate_pairs"]) < _FAILURE_CAP:
                        report["duplicate_pairs"].append(
                            {
                                "label": label,
                                "value": value,
                                "rows": [pair_first[key], uid],
                            }
                        )
                else:
                    pair_first[key] = uid

    report["distinct_pairs"] = len(pair_first)
    report["failures"] = dict(sorted(counts.items()))
    return report


def write_eyeball(dataset3b_dir: Path, out_path: Path, sample: int = 200) -> int:
    """Deterministic stride sample of the free run, two streaming passes."""
    total = sum(1 for _ in _iter_dataset(dataset3b_dir))
    if total == 0:
        out_path.write_text("", encoding="utf-8")
        return 0
    k = min(sample, total)
    step = max(1, total // k)
    wanted = {i * step for i in range(k)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    index = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in _iter_dataset(dataset3b_dir):
            if index in wanted:
                fh.write("=" * 100 + "\n")
                fh.write(f"{row['uid']}  [{row['split']}]  model={row.get('model')}\n")
                fh.write(
                    "insertions: "
                    + json.dumps(
                        [
                            {"label": i["label"], "value": i["value"]}
                            for i in row["insertions"]
                        ],
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fh.write("TARGET:\n" + row["target"] + "\n\n")
                fh.write("INPUT:\n" + row["input"] + "\n\n")
                written += 1
            index += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset3", default=str(config.FULL_OUT))
    ap.add_argument("--dataset3b", default=str(config.FREE_OUT))
    ap.add_argument("--out", default=str(config.FINAL_OUT))
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--artifacts", default=None)
    args = ap.parse_args()

    d3 = Path(args.dataset3)
    d3b = Path(args.dataset3b)
    out = Path(args.out)
    artifacts = Path(args.artifacts) if args.artifacts else (out.parent / "verification")
    artifacts.mkdir(parents=True, exist_ok=True)

    dataset3_model = None
    d3_manifest_path = d3 / "manifest.json"
    if d3_manifest_path.exists():
        dataset3_model = json.loads(d3_manifest_path.read_text()).get("model")

    stats = merge_dirs(d3, d3b, out, dataset3_model=dataset3_model)
    print("merge:", json.dumps(stats, indent=2))

    case_ids: Set[str] = set()
    for row in _iter_dataset(out):
        case_ids.add(_parse_uid(row["uid"])[0])
    case_texts = load_case_texts(case_ids)
    pool = ValuePool()
    places = PlaceFacts(pool.by_label)
    report = verify_dirs(out, case_texts, places)

    manifest = {
        "dataset": "dataset_final",
        "accepted_rows": stats["accepted_rows"],
        "split_counts": stats["split_counts"],
        "sources": stats["sources"],
        "dropped": stats["dropped"],
        "models": stats["models"],
        "dataset3_reports": stats["dataset3_reports"],
        "hf_commit_shas": load_commit_shas(),
        "verification": report["failures"],
        "insertions_total": report["insertions_total"],
        "distinct_pairs": report["distinct_pairs"],
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_manifest(out / "manifest.json", manifest)
    (artifacts / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    written = write_eyeball(d3b, artifacts / "eyeball_free_sample.txt", args.sample)

    print("verification failures:", json.dumps(report["failures"], indent=2))
    print(f"eyeball sample: {written} rows -> {artifacts / 'eyeball_free_sample.txt'}")
    print(f"merged rows: {stats['accepted_rows']} -> {out}")


if __name__ == "__main__":
    main()
