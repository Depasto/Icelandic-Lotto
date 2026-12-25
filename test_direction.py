import unittest

import numpy as np

from evaluate_direction import direction_labels, direction_metrics


class DirectionTests(unittest.TestCase):
    def test_threshold_includes_boundaries(self):
        np.testing.assert_array_equal(direction_labels([-0.2, -0.05, 0, 0.05, 0.2], 0.05), [-1, 0, 0, 0, 1])

    def test_counts_and_confusion(self):
        result = direction_metrics([-0.2, -0.1, 0.01, 0.2], [-0.2, 0.2, 0.01, 0.2], 0.05)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["confusion_actual_rows_predicted_columns"], [[1, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(result["by_state"]["rosnie"]["precision"], 0.5)
        self.assertEqual(result["by_state"]["spada"]["recall"], 0.5)

    def test_missing_class_is_not_given_artificial_accuracy(self):
        result = direction_metrics([-1, 1], [-1, 1], 0)
        self.assertEqual(result["balanced_accuracy_on_present_classes"], 1)
        self.assertIsNone(result["by_state"]["podobna"]["recall"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            direction_metrics([1, 2], [1], 0)
        with self.assertRaises(ValueError):
            direction_metrics([], [], 0)
        with self.assertRaises(ValueError):
            direction_labels([np.nan], 0)
        with self.assertRaises(ValueError):
            direction_labels([0], -0.1)


if __name__ == "__main__":
    unittest.main()
