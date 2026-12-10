import json
import tempfile
import unittest
from pathlib import Path

from merge_datasets import merge_dirs, verify_dirs
from prw.contradict import PlaceFacts


def _row(case_id, doc, split, target, name, model=None):
    modified = target.replace("The patient", f"The patient {name}", 1)
    row = {
        "uid": f"{case_id}_p0_{len(target)}",
        "source_doc": doc,
        "split": split,
        "input": modified,
        "target": target,
        "insertions": [
            {"label": "first_name", "value": name, "offset": modified.find(name)}
        ],
    }
    if model:
        row["model"] = model
    return row


def _write(directory, train, val):
    Path(directory).mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("val", val)):
        path = Path(directory) / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
            encoding="utf-8",
        )


def _read(directory):
    out = []
    for split in ("train", "val"):
        path = Path(directory) / f"{split}.jsonl"
        out.extend(json.loads(line) for line in path.read_text().splitlines())
    return out


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.d3 = self.root / "d3"
        self.d3b = self.root / "d3b"
        self.out = self.root / "final"

        t1 = "The patient was admitted with chest pain."
        t2 = "The patient returned to the clinic."
        t3 = "The patient recovered after surgery."
        self.cases = {"C1": t1, "C1b": t2, "C2": t2, "C3": t3}

        _write(
            self.d3,
            [
                _row("C1", "DOC1", "train", t1, "Maria"),
                _row("C1b", "DOC1", "train", t2, "John"),
            ],
            [_row("C2", "DOC2", "val", t2, "Susan")],
        )
        _write(
            self.d3b,
            [
                _row("C3", "DOC3", "train", t3, "Alice", model="free-model"),
                _row("C4", "DOC1", "train", t3, "Peter", model="free-model"),
                _row("C1", "DOC9", "train", t1, "Zoe", model="free-model"),
            ],
            [],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_union_drops_duplicate_report_and_uid(self):
        stats = merge_dirs(self.d3, self.d3b, self.out, dataset3_model="base-model")
        rows = _read(self.out)
        self.assertEqual(len(rows), 4)
        self.assertEqual(stats["dropped"]["duplicate_report"], 1)
        self.assertEqual(stats["dropped"]["duplicate_uid"], 1)
        self.assertEqual(stats["split_counts"], {"train": 3, "val": 1})
        self.assertEqual(stats["sources"]["dataset3"]["rows"], 3)
        self.assertEqual(stats["sources"]["dataset3b"]["rows"], 1)
        base = [r for r in rows if r.get("model") == "base-model"]
        free = [r for r in rows if r.get("model") == "free-model"]
        self.assertEqual(len(base), 3)
        self.assertEqual(len(free), 1)
        self.assertEqual(len(base) + len(free), 4)
        self.assertEqual({r["split"] for r in rows}, {"train", "val"})

    def test_verification_is_clean(self):
        merge_dirs(self.d3, self.d3b, self.out, dataset3_model="base-model")
        report = verify_dirs(self.out, self.cases, PlaceFacts({}))
        self.assertEqual(report["accepted_rows"], 4)
        self.assertEqual(report["failures"], {})
        self.assertEqual(report["insertions_total"], 4)


if __name__ == "__main__":
    unittest.main()
