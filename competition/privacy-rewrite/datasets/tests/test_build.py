import re
import tempfile
import unittest
from pathlib import Path

from prw.build import build
from prw.text import check_insertion_only
from prw.writer import read_jsonl


def _parse_request(messages):
    user = messages[1]["content"]
    m = re.search(
        r"PASSAGE:\n(.*?)\n\nVALUES TO INSERT \(label: value\):\n(.*?)\n\nRewrite",
        user,
        re.S,
    )
    passage = m.group(1)
    values = re.findall(r"^- (.+?): (.*)$", m.group(2), re.M)
    return passage, values


class FakeClient:
    """Offline stand-in that appends every requested value as an insertion."""

    def __init__(self):
        self.batch_blocked = False
        self.batch_error = None
        self.endpoint_counts = {"batch": 0, "sync": 0}

    def run(self, requests_):
        out = {}
        for req in requests_:
            passage, values = _parse_request(req["messages"])
            modified = passage + " " + " ".join(v for _label, v in values)
            out[req["id"]] = {
                "text": modified,
                "prompt_tokens": len(passage.split()),
                "completion_tokens": len(modified.split()),
                "cost": 0.0,
                "finish_reason": "stop",
                "error": None,
                "endpoint": "sync",
            }
        return out


class ParaphraseClient(FakeClient):
    def run(self, requests_):
        out = {}
        for req in requests_:
            passage, _values = _parse_request(req["messages"])
            out[req["id"]] = {
                "text": passage.replace("patient", "subject"),
                "prompt_tokens": len(passage.split()),
                "completion_tokens": len(passage.split()),
                "cost": 0.0,
                "finish_reason": "stop",
                "error": None,
                "endpoint": "sync",
            }
        return out


def _rich_balance():
    return 1000.0


def _all_rows(directory: Path):
    train = read_jsonl(directory / "train.jsonl")
    val = read_jsonl(directory / "val.jsonl")
    return train, val, train + val


class BuildTests(unittest.TestCase):
    def test_build_is_reproducible_and_rows_are_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "a"
            out2 = Path(tmp) / "b"
            kwargs = dict(
                target_rows=5,
                use_batch=False,
                client=FakeClient(),
                verbose=False,
                balance_fn=_rich_balance,
            )
            m1 = build(out_dir=out1, **kwargs)
            m2 = build(out_dir=out2, client=FakeClient(), **{k: v for k, v in kwargs.items() if k != "client"})
            for name in ("train.jsonl", "val.jsonl", "manifest.json"):
                self.assertEqual(
                    (out1 / name).read_bytes(),
                    (out2 / name).read_bytes(),
                    name,
                )
            self.assertEqual(m1["accepted_rows"], 5)

            _train, _val, rows = _all_rows(out1)
            self.assertEqual(len(rows), 5)
            self.assertEqual(m1["split_counts"]["train"] + m1["split_counts"]["val"], 5)
            for row in rows:
                self.assertIn(row["split"], ("train", "val"))
                self.assertEqual(row["target"], row["target"].strip())
                result = check_insertion_only(
                    row["target"],
                    row["input"],
                    [(i["label"], i["value"]) for i in row["insertions"]],
                )
                self.assertTrue(result.ok, result.reasons)
                for ins in row["insertions"]:
                    self.assertEqual(
                        row["input"][ins["offset"] : ins["offset"] + len(ins["value"])],
                        ins["value"],
                    )

    def test_rejected_rows_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build(
                target_rows=5,
                use_batch=False,
                out_dir=Path(tmp) / "c",
                client=ParaphraseClient(),
                verbose=False,
                max_attempts=10,
                balance_fn=_rich_balance,
            )
            self.assertEqual(manifest["accepted_rows"], 0)
            self.assertEqual(manifest["attempts"]["total"], 10)
            self.assertEqual(manifest["stop_reason"], "attempt_limit")
            self.assertGreaterEqual(
                manifest["rejections_by_reason"].get("delete_or_replace", 0), 1
            )
            # A valid, empty dataset is still written.
            train, val, rows = _all_rows(Path(tmp) / "c")
            self.assertEqual((train, val, rows), ([], [], []))

    def test_budget_stop_writes_partial_dataset(self):
        calls = {"n": 0}

        def balance():
            calls["n"] += 1
            # start, before round 1, before round 2, then end-of-run read
            return [1000.0, 1000.0, 0.10, 0.10, 0.10, 0.10][min(calls["n"] - 1, 5)]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "budget"
            manifest = build(
                target_rows=1000,
                use_batch=False,
                out_dir=out,
                client=FakeClient(),
                verbose=False,
                balance_fn=balance,
                snapshot_every=0,
            )
            self.assertEqual(manifest["stop_reason"], "budget")
            self.assertGreater(manifest["accepted_rows"], 0)
            self.assertLess(manifest["accepted_rows"], 1000)
            self.assertAlmostEqual(manifest["budget"]["end_balance_usd"], 0.10)
            train, val, rows = _all_rows(out)
            expected = manifest["accepted_rows"]
            self.assertEqual(len(rows), expected)
            self.assertEqual(manifest["split_counts"]["train"], len(train))
            self.assertEqual(manifest["split_counts"]["val"], len(val))
            # Every row in the partial dataset passed the insertion check.
            for row in rows:
                self.assertTrue(
                    check_insertion_only(
                        row["target"],
                        row["input"],
                        [(i["label"], i["value"]) for i in row["insertions"]],
                    ).ok
                )

    def test_distinct_values_are_used_at_most_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "unique"
            build(
                target_rows=40,
                use_batch=False,
                out_dir=out,
                client=FakeClient(),
                verbose=False,
                balance_fn=_rich_balance,
                snapshot_every=0,
            )
            _train, _val, rows = _all_rows(out)
            pii = []
            for row in rows:
                for ins in row["insertions"]:
                    pii.append((ins["label"], ins["value"]))
            # The full pool has >266k values and this build uses 120, so no
            # value should repeat while the pool lasts.
            self.assertEqual(len(pii), len(set(pii)))


if __name__ == "__main__":
    unittest.main()
