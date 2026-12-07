import unittest

from src.prediction.self_report import QUESTIONS, score_responses


class TestSelfReport(unittest.TestCase):
    def test_all_zero_is_lowest_strain(self):
        result = score_responses([0] * len(QUESTIONS))
        self.assertEqual(result.raw_total, 3 * 3)  # three reverse-scored calm/coping items
        self.assertEqual(result.score_percent, 30.0)
        self.assertEqual(result.band, "Lower self-reported strain")

    def test_all_three_is_highest_strain(self):
        result = score_responses([3] * len(QUESTIONS))
        self.assertEqual(result.raw_total, 21)
        self.assertEqual(result.score_percent, 70.0)
        self.assertEqual(result.band, "Higher self-reported strain")

    def test_rejects_missing_or_invalid_responses(self):
        with self.assertRaises(ValueError):
            score_responses([0] * 9)
        with self.assertRaises(ValueError):
            score_responses([0] * 9 + [4])


if __name__ == "__main__":
    unittest.main()
