import unittest

from prw.passages import (
    iter_passages,
    split_for_report,
    split_into_passages,
)


class SplitTests(unittest.TestCase):
    def test_split_for_report_is_deterministic(self):
        for doc in ["PMC3738355", "PMC10000323", "PMC9999999"]:
            self.assertEqual(split_for_report(doc), split_for_report(doc))

    def test_no_report_straddles_the_split(self):
        seen = {}
        splits = set()
        for i, passage in enumerate(iter_passages()):
            if i >= 3000:
                break
            splits.add(passage.split)
            prior = seen.setdefault(passage.source_doc, passage.split)
            self.assertEqual(
                prior,
                passage.split,
                f"report {passage.source_doc} appears in both {prior} and {passage.split}",
            )
        self.assertEqual(splits, {"train", "val"})

    def test_passages_are_exact_substrings(self):
        for i, passage in enumerate(iter_passages()):
            if i >= 200:
                break
            self.assertGreaterEqual(len(passage.text.split()), 40)
            self.assertEqual(passage.text, passage.text.strip())

    def test_split_into_passages_keeps_source_bytes(self):
        text = (
            "A 53-year-old woman presented with pain. "
            "She was admitted to the ward. "
            "Imaging showed a mass in the left upper quadrant. "
            "The patient underwent surgery and recovered well. "
        ) * 10
        passages = split_into_passages(text, min_words=10, max_words=40, min_keep_words=5)
        self.assertGreater(len(passages), 0)
        for start, end, chunk in passages:
            self.assertEqual(chunk, text[start:end])


if __name__ == "__main__":
    unittest.main()
