import unittest

from clinical_rag.thresholds import choose_threshold


class ThresholdCalibrationTests(unittest.TestCase):
    def test_prefers_high_recall_cutoff_that_meets_precision(self):
        distances = [0.05, 0.10, 0.18, 0.60, 0.70, 0.80]
        labels = [True, True, True, False, False, False]
        result = choose_threshold(distances, labels, minimum_precision=0.90)
        self.assertGreaterEqual(result.max_distance, 0.18)
        self.assertLess(result.max_distance, 0.60)
        self.assertEqual(result.precision, 1.0)
        self.assertEqual(result.recall, 1.0)
        self.assertTrue(result.met_minimum_precision)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            choose_threshold([], [])


if __name__ == "__main__":
    unittest.main()

