import unittest
from collections import Counter

from prw.build import draw_group
from prw.contradict import PlaceFacts, existing_labels
from prw.values import Value


PLACES = PlaceFacts(
    {
        "city": ["Boston", "New Haven"],
        "state": ["MD", "California", "New Hampshire"],
        "country": ["USA", "Canada"],
    }
)


class ContradictionTests(unittest.TestCase):
    def test_detects_age(self):
        self.assertIn("age", existing_labels("A 57-year-old man presented.", PLACES))
        self.assertIn("age", existing_labels("The child was 10 years old.", PLACES))
        self.assertIn("age", existing_labels("A newborn was admitted.", PLACES))
        self.assertNotIn("age", existing_labels("The lesion measured 5 cm.", PLACES))

    def test_detects_gender(self):
        self.assertIn("gender", existing_labels("A 57-year-old man presented.", PLACES))
        self.assertIn("gender", existing_labels("The female patient improved.", PLACES))
        self.assertNotIn("gender", existing_labels("The lesion was excised.", PLACES))

    def test_detects_date(self):
        self.assertIn("date", existing_labels("She was seen in April 2020.", PLACES))
        self.assertIn("date", existing_labels("On 10 August 2017 she improved.", PLACES))
        self.assertNotIn("date", existing_labels("The dose was 100 mg.", PLACES))

    def test_detects_places(self):
        self.assertIn("city", existing_labels("She lived in Boston.", PLACES))
        self.assertIn("city", existing_labels("He moved to New Haven.", PLACES))
        self.assertIn("state", existing_labels("The patient was from MD.", PLACES))
        self.assertIn("state", existing_labels("Seen in California.", PLACES))
        self.assertIn("country", existing_labels("Born in Canada.", PLACES))
        self.assertNotIn("city", existing_labels("She lived in a village.", PLACES))


class _FakePool:
    def __init__(self, items):
        self.items = list(items)
        self.deferred = []

    def next_value(self):
        if not self.items:
            return None
        return self.items.pop(0)

    def defer(self, values):
        self.deferred.extend(values)


class DrawGroupTests(unittest.TestCase):
    def test_label_already_present_is_not_offered(self):
        pool = _FakePool(
            [Value("age", "57"), Value("city", "Boston"), Value("first_name", "Maria")]
        )
        deferrals = Counter()
        group = draw_group(pool, "A 57-year-old man presented.", 2, {"age"}, deferrals)
        self.assertNotIn("age", [v.label for v in group])
        self.assertEqual([v.label for v in group], ["city", "first_name"])
        self.assertEqual(deferrals["label_conflict"], 1)

    def test_value_already_in_passage_is_not_offered(self):
        pool = _FakePool([Value("city", "Boston"), Value("first_name", "Maria")])
        deferrals = Counter()
        group = draw_group(pool, "She lived in Boston.", 1, set(), deferrals)
        self.assertEqual([v.label for v in group], ["first_name"])
        self.assertEqual(deferrals["value_present"], 1)


if __name__ == "__main__":
    unittest.main()
