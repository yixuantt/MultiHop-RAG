import unittest

from qa_evaluate import calculate_metrics, has_intersection


class QAEvaluateTests(unittest.TestCase):
    def test_partial_name_overlap_is_not_correct(self):
        self.assertFalse(has_intersection("sam altman", "sam bankman-fried"))
        self.assertFalse(has_intersection("the guardian", "the verge"))

    def test_full_gold_phrase_is_correct(self):
        self.assertTrue(has_intersection("sam bankman-fried", "sam bankman-fried"))
        self.assertTrue(has_intersection("it was sam bankman-fried.", "sam bankman-fried"))
        self.assertTrue(has_intersection("yes,", "yes"))

    def test_hyphen_and_punctuation_do_not_change_the_verdict(self):
        self.assertTrue(has_intersection("sam bankman fried", "sam bankman-fried"))
        self.assertTrue(has_intersection("insufficient information", "insufficient information."))
        self.assertFalse(has_intersection("bankman", "sam bankman-fried"))
        self.assertFalse(has_intersection("anything", ""))

    def test_leading_the_and_parenthetical_note_are_optional(self):
        self.assertTrue(has_intersection("the all blacks", "the all blacks (new zealand national rugby team)"))
        self.assertTrue(has_intersection("all blacks", "the all blacks (new zealand national rugby team)"))
        self.assertTrue(has_intersection("the federal reserve", "the federal reserve"))
        self.assertTrue(has_intersection("federal reserve", "the federal reserve"))
        self.assertFalse(has_intersection("the guardian", "the verge"))
        self.assertFalse(has_intersection("new zealand", "the all blacks (new zealand national rugby team)"))

    def test_yes_no_requires_leading_answer(self):
        self.assertFalse(has_intersection("i cannot answer: no passage mentions it", "no"))
        self.assertTrue(has_intersection("no, the reports differ.", "no"))

    def test_metrics_do_not_credit_wrong_answers(self):
        score = calculate_metrics(["Sam Altman", "Insufficient information"], ["Sam Bankman-Fried", "Insufficient information."])[3]
        self.assertEqual(score, 0.5)


if __name__ == "__main__":
    unittest.main()
