import unittest

import numpy as np

from capacity_silence import fit_modes, select_modes, suppress


class SilenceTests(unittest.TestCase):
    def test_suppression_continuous_and_sign_preserving(self):
        scale = np.array([0., .01, .1, .25, .6, 1.])
        out = suppress(scale)
        self.assertEqual(out[0], 0.)
        np.testing.assert_array_equal(suppress(-scale), -out)
        self.assertTrue(np.all(out[1:] < scale[1:]))
        self.assertTrue(np.all(np.diff(out[1:] / scale[1:]) > 0))
        self.assertAlmostEqual(out[3], 0.125)

    def test_disabled_static_dynamic_and_no_test_labels(self):
        n = 900
        rng = np.random.default_rng(42)
        ctx = rng.uniform(-1, 1, (n, 5))
        x = rng.normal(size=(n, 12, 4))
        x[:, :, 2:] = 0
        y = (x[:, :, 0] + 1.4 * x[:, :, 1] * ctx[:, 0, None]).argmax(axis=1)
        modes, predictions = fit_modes(ctx, x, y, 700, 42)
        np.testing.assert_array_equal(modes, [1, 2, 0, 0])
        self.assertTrue((predictions["filtered6"][:, 2:] == 0.).all())
        y[700:] = (y[700:] + 1) % 12
        again, other = fit_modes(ctx, x, y, 700, 42)
        np.testing.assert_array_equal(modes, again)
        np.testing.assert_array_equal(predictions["filtered6"], other["filtered6"])

    def test_untestable_channels_are_off(self):
        modes = select_modes(np.ones((100, 5)), np.zeros((100, 10, 4)), np.zeros(100, dtype=int), 42)
        np.testing.assert_array_equal(modes, [0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
