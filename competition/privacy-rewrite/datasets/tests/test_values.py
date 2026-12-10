import unittest
from unittest.mock import patch

from prw.values import ValuePool, filter_reason, is_eligible


class ValueFilterTests(unittest.TestCase):
    def test_rejects_form_heading(self):
        self.assertFalse(is_eligible("city", "**6. Current U.S. Address (City or Town)**"))
        self.assertFalse(is_eligible("occupation", "**Education Level:**"))

    def test_rejects_file_path(self):
        self.assertFalse(is_eligible("street_address", "/backup/identity"))
        self.assertFalse(is_eligible("street_address", "/etc/config"))
        self.assertFalse(is_eligible("url", "https://example.com/x"))

    def test_rejects_bare_coordinate(self):
        self.assertFalse(is_eligible("coordinate", "39.2904, -76.6122"))
        self.assertFalse(is_eligible("coordinate", "28.6432 N, 81.2886 W"))

    def test_rejects_gender_that_is_a_number(self):
        self.assertFalse(is_eligible("gender", "189-60-8267"))
        self.assertEqual(filter_reason("gender", "189-60-8267"), "shape")
        self.assertFalse(is_eligible("gender", "42"))
        self.assertTrue(is_eligible("gender", "M"))

    def test_rejects_placeholder_phrases_and_parenthetical(self):
        self.assertFalse(is_eligible("city", "(To be specified)"))
        self.assertFalse(is_eligible("first_name", "(To be filled by requestor)"))
        self.assertFalse(is_eligible("email", "(typing)"))
        self.assertFalse(is_eligible("postcode", "please provide new postcode here"))

    def test_accepts_well_formed_email(self):
        self.assertTrue(is_eligible("email", "jordan.lee@example.com"))

    def test_accepts_canadian_postcode(self):
        self.assertTrue(is_eligible("postcode", "K1A 0B1"))

    def test_accepts_two_word_city(self):
        self.assertTrue(is_eligible("city", "New Haven"))

    def test_rejects_mislabelled_values(self):
        # email holding a date, state holding a date
        self.assertFalse(is_eligible("email", "1955-07-15"))
        self.assertFalse(is_eligible("state", "2023-09-15"))

    def test_age_range(self):
        self.assertTrue(is_eligible("age", "100"))
        self.assertTrue(is_eligible("age", 57))
        self.assertFalse(is_eligible("age", "121"))


class ValuePoolFullTests(unittest.TestCase):
    def test_full_by_label_keeps_excluded_pairs(self):
        by_label = {"country": ["Argentina", "Chile"], "city": ["Boston"]}
        with patch(
            "prw.values.load_values_with_stats",
            return_value=(by_label, {}, {}),
        ):
            pool = ValuePool(exclude_pairs={("country", "Argentina")})
        self.assertNotIn("Argentina", pool.by_label["country"])
        self.assertIn("Argentina", pool.full_by_label["country"])
        self.assertEqual(pool.distinct_values, 2)


if __name__ == "__main__":
    unittest.main()
