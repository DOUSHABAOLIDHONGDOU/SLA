import unittest

from evaluation.metrics import (
    exact_vqa_score,
    extract_choice,
    normalize_answer,
    paper_vqa_score,
    sample_score,
    vqa_score,
)


class MetricsTest(unittest.TestCase):
    def test_normalize_answer_strips_prefixes_and_punctuation(self):
        self.assertEqual(normalize_answer("  The answer is: South-Dakota! "), "south dakota")
        self.assertEqual(normalize_answer("Answer: 42."), "42")

    def test_paper_vs_exact_vqa_score(self):
        answers = ["dakota"] * 10
        self.assertEqual(exact_vqa_score("d", answers), 0.0)
        self.assertEqual(vqa_score("It is in South Dakota.", answers, scorer="exact"), 0.0)
        self.assertEqual(vqa_score("It is in South Dakota.", answers, scorer="paper"), 1.0)
        self.assertAlmostEqual(
            paper_vqa_score("cat", ["cat", "cat", "dog"]),
            2.0 / 3.0,
        )

    def test_single_reference_gqa_scoring(self):
        self.assertEqual(vqa_score("yes", ["yes"], scorer="exact"), 1.0)
        self.assertEqual(vqa_score("Yes, on the table", ["yes"], scorer="paper"), 1.0)
        self.assertEqual(vqa_score("no", ["yes"], scorer="paper"), 0.0)

    def test_multiple_choice_extraction_and_scoring(self):
        self.assertEqual(extract_choice("B"), "B")
        self.assertEqual(extract_choice("The correct option is (C)."), "C")
        self.assertEqual(sample_score("multiple_choice", "Option D", ["D"]), 1.0)
        self.assertEqual(sample_score("multiple_choice", "A", ["D"]), 0.0)


if __name__ == "__main__":
    unittest.main()
