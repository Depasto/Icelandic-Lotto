import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import check_grad

from spline_network import SplineNetwork


class SplineNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.arange(60, dtype=float)
        cls.y = 7 + 2 * (cls.x % 2)
        cls.network = SplineNetwork(knots=(4, 8), width=2, periodic_count=1,
                                    smoothness=1e-3, weight_decay=1e-4, max_iter=1000).fit(cls.x, cls.y)

    def test_seven_nine_pattern_survives_future_prediction(self):
        future = np.arange(60, 80, dtype=float)
        expected = 7 + 2 * (future % 2)
        predicted = self.network.predict(future)
        self.assertLess(float(np.mean(np.abs(predicted - expected))), 0.15)
        self.assertGreater(float(predicted.std()), 0.8)
        self.assertAlmostEqual(self.network.frequencies_[0], 0.5)

    def test_one_function_is_sum_of_all_components(self):
        x = np.asarray([0, 5.5, 23.2, 60, 80])
        components = self.network.components(x)
        np.testing.assert_allclose(sum(components.values()), self.network.predict(x), atol=1e-12)

    def test_objective_gradient_including_periodic_and_smooth_parts(self):
        params = self.network.initial_parameters_
        error = check_grad(lambda p: self.network._objective(p)[0],
                           lambda p: self.network._objective(p)[1], params)
        self.assertLess(error, 2e-4)

    def test_derivatives_match_finite_differences(self):
        x = np.asarray([0.3, 10.1, 21.7, 45.9, 60.2])
        step = 1e-4
        first = (self.network.predict(x + step) - self.network.predict(x - step)) / (2 * step)
        second = (self.network.predict(x + step) - 2 * self.network.predict(x)
                  + self.network.predict(x - step)) / step ** 2
        np.testing.assert_allclose(self.network.derivative(x), first, atol=1e-5)
        np.testing.assert_allclose(self.network.derivative(x, 2), second, atol=2e-5)

    def test_linear_segments_join_continuously_with_sharp_slope_changes(self):
        for point in range(1, 70):
            left, right = [point - 1e-7], [point + 1e-7]
            self.assertAlmostEqual(self.network.predict(left)[0], self.network.predict(right)[0], places=5)
        self.assertGreater(self.network.derivative([0.5])[0], 0)
        self.assertLess(self.network.derivative([1.5])[0], 0)
        self.assertTrue(np.isnan(self.network.derivative([1], 2)[0]))

    def test_each_segment_obeys_linear_rule(self):
        starts = np.arange(60, 70, dtype=float)
        slopes = self.network.derivative(starts)
        np.testing.assert_allclose(self.network.predict(starts + 0.3),
                                   self.network.predict(starts) + 0.3 * slopes, atol=1e-10)
        np.testing.assert_array_equal(self.network.states(starts), np.sign(slopes))

    def test_flat_state_is_exactly_zero(self):
        model = SplineNetwork(knots=(4,), width=2, seed=7).fit(np.arange(20), np.full(20, 8.0))
        np.testing.assert_allclose(model.predict(np.arange(30)), 8, atol=0.01)
        self.assertTrue(np.all(model.states(np.arange(20)) == 0))

    def test_integral_has_function_as_derivative(self):
        location, step = 5.2, 1e-4
        numerical = (self.network.integral(0, location + step)
                     - self.network.integral(0, location - step)) / (2 * step)
        self.assertAlmostEqual(numerical, self.network.predict([location])[0], places=4)

    def test_serialization_preserves_function_and_derivatives(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "network.joblib"
            joblib.dump(self.network, path)
            loaded = joblib.load(path)
            np.testing.assert_allclose(self.network.predict(self.x), loaded.predict(self.x))
            np.testing.assert_allclose(self.network.derivative(self.x), loaded.derivative(self.x))

    def test_model_uses_one_time_coordinate_and_no_history_window(self):
        np.testing.assert_allclose(self.network.predict([23]), self.network.predict([10, 23, 80])[1:2])
        self.assertEqual(self.network.origin_, 0)
        self.assertEqual(self.network.span_, 59)
        self.assertEqual(len(self.network.targets_), 60)


if __name__ == "__main__":
    unittest.main()
