import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from build_free import FreeBuilder
from prw import config
from prw.free_client import InvokeResult
from prw.passages import Passage
from prw.values import Value


class FakePool:
    def __init__(self, values):
        self._all = list(values)
        self._i = 0
        self._pending = []
        self._deferred = []
        by_label = defaultdict(list)
        for value in self._all:
            by_label[value.label].append(value.value)
        self.by_label = dict(by_label)
        self.full_by_label = self.by_label
        self.labels = sorted(self.by_label)
        self.filter_stats = {}
        self.distinct_values = len(self._all)
        self.distinct_text = len({v.value for v in self._all})

    def next_value(self):
        if self._pending:
            return self._pending.pop(0)
        if self._i < len(self._all):
            value = self._all[self._i]
            self._i += 1
            return value
        if self._deferred:
            return self._deferred.pop(0)
        return None

    def requeue(self, values):
        self._pending.extend(values)

    def defer(self, values):
        self._deferred.extend(values)

    @property
    def exhausted(self):
        return self._i >= len(self._all) and not self._pending and not self._deferred


class AppendClient:
    def __init__(self, fail_models=(), parse_first=0, no_op=False):
        self.fail_models = set(fail_models)
        self.parse_left = parse_first
        self.no_op = no_op
        self.calls = []

    def invoke(self, model, items):
        self.calls.append(model)
        if model in self.fail_models:
            return InvokeResult(error_kind="quota", error="quota")
        if self.parse_left > 0:
            self.parse_left -= 1
            return InvokeResult(error_kind="parse", error="bad json")
        results = {}
        for item in items:
            passage = item["passage"]
            if self.no_op:
                results[item["id"]] = passage
            else:
                added = " ".join(value for _label, value in item["pairs"])
                results[item["id"]] = f"{passage} {added}"
        return InvokeResult(results=results)


class AlwaysTransient:
    def __init__(self):
        self.calls = 0

    def invoke(self, model, items):
        self.calls += 1
        return InvokeResult(error_kind="transient", error="timeout")


def _many_passages(n):
    out = []
    for i in range(n):
        text = f"The patient in note {i} was seen today."
        out.append(
            Passage(
                source_doc=f"DOC{i}",
                case_id=f"C{i}",
                split="train",
                start=0,
                end=len(text),
                text=text,
            )
        )
    return out


def _big_pool():
    values = [Value("first_name", f"Name{i}") for i in range(8)]
    values += [Value("city", f"City{i}") for i in range(8)]
    return FakePool(values)


def _pool():
    return FakePool(
        [
            Value("first_name", "Alice"),
            Value("city", "Boston"),
            Value("first_name", "Bob"),
            Value("city", "Denver"),
        ]
    )


def _passages():
    return [
        Passage(
            source_doc="DOC1",
            case_id="C1",
            split="train",
            start=0,
            end=37,
            text="The patient was admitted with pain.",
        ),
        Passage(
            source_doc="DOC2",
            case_id="C2",
            split="val",
            start=0,
            end=30,
            text="The patient returned to us.",
        ),
        Passage(
            source_doc="DOC3",
            case_id="C3",
            split="train",
            start=0,
            end=35,
            text="The patient recovered quickly.",
        ),
        Passage(
            source_doc="DOC4",
            case_id="C4",
            split="train",
            start=0,
            end=33,
            text="The patient left the ward.",
        ),
    ]


class FreeBuilderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def _builder(self, client, passages=None, model_order=None, target=2):
        builder = FreeBuilder(
            target_rows=target,
            values_per_row=2,
            out_dir=self.out,
            concurrency=1,
            client=client,
            pool=_pool(),
            passages=passages if passages is not None else _passages(),
            used_docs=set(),
            used_pairs=set(),
            model_order=model_order or ["m1"],
            snapshot_every=0,
            log_every=0,
            resume=False,
            verbose=False,
        )
        for state in builder.per_model.values():
            state.batch_size = 2
        return builder

    def _rows(self):
        rows = []
        for split in ("train", "val"):
            path = self.out / f"{split}.jsonl"
            if path.exists():
                rows.extend(json.loads(line) for line in path.read_text().splitlines())
        return rows

    def test_accepts_insertion_only_rows(self):
        builder = self._builder(AppendClient())
        manifest = builder.run()
        rows = self._rows()
        self.assertEqual(manifest["accepted_rows"], 2)
        self.assertEqual(manifest["stop_reason"], "target_reached")
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["model"] for row in rows}, {"m1"})
        texts = {p.text for p in _passages()}
        for row in rows:
            self.assertEqual(len(row["insertions"]), 2)
            self.assertIn(row["target"], texts)
            for ins in row["insertions"]:
                self.assertIn(ins["value"], row["input"])
                self.assertEqual(row["input"][ins["offset"] :].find(ins["value"]), 0)

    def test_rotates_to_next_model_on_quota(self):
        client = AppendClient(fail_models={"m1"})
        builder = self._builder(client, model_order=["m1", "m2"])
        manifest = builder.run()
        self.assertEqual(manifest["accepted_rows"], 2)
        self.assertEqual(builder.per_model["m1"].status, "exhausted")
        self.assertEqual(builder.per_model["m2"].accepted, 2)
        self.assertEqual(manifest["models_exhausted_in_order"], ["m1"])

    def test_retries_parse_failure_at_half_size(self):
        client = AppendClient(parse_first=1)
        builder = self._builder(client)
        manifest = builder.run()
        self.assertEqual(manifest["accepted_rows"], 2)
        self.assertEqual(builder.invocations, 3)
        self.assertEqual(builder.rejections.get("parse_error", 0), 0)

    def test_disables_model_after_repeated_transient_errors(self):
        builder = FreeBuilder(
            target_rows=100,
            values_per_row=2,
            out_dir=self.out,
            concurrency=1,
            client=AlwaysTransient(),
            pool=_big_pool(),
            passages=_many_passages(8),
            used_docs=set(),
            used_pairs=set(),
            model_order=["m1"],
            snapshot_every=0,
            log_every=0,
            max_value_retries=100,
            resume=False,
            verbose=False,
        )
        builder.per_model["m1"].batch_size = 1
        manifest = builder.run()
        self.assertEqual(builder.per_model["m1"].status, "error")
        self.assertEqual(manifest["accepted_rows"], 0)
        self.assertEqual(
            manifest["rejections_by_reason"]["transient"],
            config.FREE_MAX_CONSEC_TRANSIENT,
        )

    def test_places_use_full_vocabulary_not_draw_pool(self):
        pool = _pool()
        pool.full_by_label = dict(pool.by_label)
        pool.full_by_label["country"] = ["Argentina"]
        passage = Passage(
            source_doc="DOC1",
            case_id="C1",
            split="train",
            start=0,
            end=39,
            text="She moved to Argentina last year.",
        )
        builder = FreeBuilder(
            target_rows=1,
            values_per_row=2,
            out_dir=self.out,
            concurrency=1,
            client=AppendClient(),
            pool=pool,
            passages=[passage],
            used_docs=set(),
            used_pairs=set(),
            model_order=["m1"],
            snapshot_every=0,
            log_every=0,
            resume=False,
            verbose=False,
        )
        self.addCleanup(builder._train_fh.close)
        self.addCleanup(builder._val_fh.close)
        self.assertIn("country", builder.places.labels_present(passage.text))
        self.assertNotIn("Argentina", pool.by_label.get("country", []))

    def test_rejects_no_op_rows(self):
        builder = self._builder(AppendClient(no_op=True))
        manifest = builder.run()
        self.assertEqual(manifest["accepted_rows"], 0)
        self.assertEqual(manifest["stop_reason"], "corpus_exhausted")
        self.assertEqual(builder.rejections["no_op"], 4)


if __name__ == "__main__":
    unittest.main()
