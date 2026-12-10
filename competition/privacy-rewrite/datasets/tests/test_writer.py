import tempfile
import unittest
from pathlib import Path

from prw.writer import read_jsonl, write_jsonl, write_manifest


class WriterTests(unittest.TestCase):
    def test_jsonl_round_trip(self):
        rows = [
            {
                "uid": "PMC1_01_p0_10",
                "source_doc": "PMC1",
                "split": "train",
                "input": "The patient Maria was admitted.",
                "target": "The patient was admitted.",
                "insertions": [{"value": "Maria", "label": "first_name", "offset": 12}],
            },
            {
                "uid": "PMC2_01_p0_10",
                "source_doc": "PMC2",
                "split": "val",
                "input": "A 45-year-old woman, \u00c9lodie, was seen.",
                "target": "A 45-year-old woman was seen.",
                "insertions": [
                    {"value": "\u00c9lodie", "label": "first_name", "offset": 18}
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            write_jsonl(path, rows)
            self.assertEqual(read_jsonl(path), rows)

    def test_manifest_is_stable(self):
        manifest = {"b": 2, "a": [1, 2], "c": {"z": "x"}}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.json"
            p2 = Path(tmp) / "m2.json"
            write_manifest(p1, manifest)
            write_manifest(p2, manifest)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())


if __name__ == "__main__":
    unittest.main()
