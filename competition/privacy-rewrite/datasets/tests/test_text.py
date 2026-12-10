import unittest

from prw.text import check_insertion_only, target_matches


class InsertionCheckTests(unittest.TestCase):
    def test_accepts_pure_insertion(self):
        original = "The patient was admitted with chest pain."
        modified = "The patient Maria Gonzalez was admitted with chest pain."
        result = check_insertion_only(
            original, modified, [("first_name", "Maria Gonzalez")]
        )
        self.assertTrue(result.ok, result.reasons)
        self.assertEqual(len(result.insertions), 1)
        self.assertEqual(result.insertions[0].value, "Maria Gonzalez")
        self.assertEqual(modified[result.insertions[0].offset :].startswith("Maria Gonzalez"), True)

    def test_rejects_paraphrase(self):
        original = "The patient was admitted with chest pain."
        modified = "The patient was hospitalized with chest pain."
        result = check_insertion_only(original, modified, [])
        self.assertFalse(result.ok)
        self.assertIn("delete_or_replace", result.reasons)

    def test_rejects_missing_value(self):
        original = "The patient was admitted."
        modified = "The patient Maria was admitted."
        result = check_insertion_only(
            original, modified, [("first_name", "Maria"), ("city", "Boston")]
        )
        self.assertFalse(result.ok)
        self.assertIn("value_missing", result.reasons)

    def test_rejects_value_present_but_not_inserted(self):
        original = "The patient was admitted to Boston."
        modified = "The patient Maria was admitted to Boston."
        result = check_insertion_only(original, modified, [("city", "Boston")])
        self.assertFalse(result.ok)
        self.assertIn("value_not_inserted", result.reasons)

    def test_rejects_empty_output(self):
        result = check_insertion_only("The patient was admitted.", "   ", [])
        self.assertFalse(result.ok)
        self.assertIn("empty_output", result.reasons)

    def test_target_is_byte_identical(self):
        passage = "A 53-year-old woman presented with pain."
        self.assertTrue(target_matches(passage, passage))
        self.assertFalse(target_matches(passage, passage + " "))


if __name__ == "__main__":
    unittest.main()
