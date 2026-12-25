import unittest

import numpy as np
from scipy.optimize import approx_fprime

from feature_inversion import evaluate_features
from gated_model import (_learn, _objective, apply_gates, build_context, fit_gated,
                         multipliers)
from shared_data import FEATURES, build_features
from shared_network import _eligible, _targets
from synthetic_history import synthetic_draws


class GatedModelTests(unittest.TestCase):
    def test_exact_joint_loss_gradient_for_variable_pools(self):
        rng = np.random.default_rng(42)
        pools = np.array([38, 40, 42, 45])
        valid = _eligible(pools, 4, 45)
        targets = np.array([[1, 2, 3, 4, n] for n in pools])
        context = rng.normal(size=(4, 3, 4))
        original = rng.normal(size=(4, 45)) * valid
        effects = rng.normal(scale=.1, size=(4, 3, 45)) * valid[:, None]
        args = (context, original, effects, valid, _targets(targets, valid))
        theta = rng.normal(scale=.1, size=12)
        numerical = approx_fprime(theta, lambda p: _objective(p, *args)[0], 1e-7)
        np.testing.assert_allclose(_objective(theta, *args)[1], numerical, atol=2e-6)

    def test_identity_neutral_and_reflection_match_independent_diagnostic(self):
        draws = synthetic_draws(41, False)
        x, _ = build_features(draws)
        pools = draws.maximum.to_numpy()
        targets = np.asarray(list(draws.combination))
        model = fit_gated(x[:30], pools[:30], targets[:30], warmup=5)
        diagnostic = evaluate_features(model.network, x[30:], pools[30:], targets[30:], model.reference)
        ones = np.ones((11, len(FEATURES)))
        np.testing.assert_array_equal(apply_gates(diagnostic.logits, diagnostic.effects, ones), diagnostic.logits)
        for j, name in enumerate(FEATURES):
            for value, key in [(0, "neutral"), (-1, "inverted")]:
                gates = ones.copy()
                gates[:, j] = value
                adjusted = apply_gates(diagnostic.logits, diagnostic.effects, gates)
                np.testing.assert_allclose(adjusted, diagnostic.policies(name)[key])
        scores, gates, _ = model.predict(x[30:], pools[30:])
        self.assertTrue((np.abs(gates) <= 2).all())
        for frame in scores.values():
            np.testing.assert_array_equal(frame[np.arange(45) >= pools[30:, None]], 0)

    def test_context_counts_strictly_active_peers(self):
        effects = np.zeros((2, 11, 45))
        effects[:, 0, :2] = [1., -1.]
        effects[0, 1, :2] = [-1., 1.]
        effects[0, 2, :2] = [1., -1.]
        x = np.zeros((2, 45, 11))
        x[0, :, FEATURES.index("previous_index")] = -.01
        context, _ = build_context(x, np.array([40, 45]), effects)
        np.testing.assert_array_equal(context[:, 0, 2], [-1, 1])
        np.testing.assert_array_equal(context[0, :3, -2:], [[.5, .5], [1, 0], [.5, .5]])
        np.testing.assert_array_equal(context[1, :, -2:], 0)

    def test_learn_reversal_and_amplification_when_context_switches_winner(self):
        # Two possible outcomes in a pool of six. A single directional signal
        # should reverse for one context, strengthen for the other.
        n = 60
        context = np.ones((n, 1, 2))
        context[::2, 0, 1] = -1
        original = np.zeros((n, 45))
        original[:, :2] = [1., -1.]
        effects = original[:, None]
        actual = np.tile([1, 3, 4, 5, 6], (n, 1))
        actual[::2, 0] = 2
        inputs = original, effects, np.full(n, 6), actual, None
        weights, _ = _learn(context, *inputs)
        gates = multipliers(context, weights)
        self.assertTrue(np.all(gates[::2] < -1))
        self.assertTrue(np.all(gates[1::2] > 1))
        fixed, _ = _learn(context[:, :, :1], *inputs)
        np.testing.assert_allclose(fixed, 0, atol=1e-8)

    def test_short_history_and_deadline(self):
        x = np.zeros((20, 45, 11))
        with self.assertRaises(ValueError):
            fit_gated(x, np.full(20, 38), [], warmup=17)
        with self.assertRaises(TimeoutError):
            fit_gated(x, np.full(20, 38), np.tile(np.arange(1, 6), (20, 1)), warmup=3, deadline=0)


if __name__ == "__main__":
    unittest.main()
