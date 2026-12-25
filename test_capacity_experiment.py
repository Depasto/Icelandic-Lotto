import unittest

import numpy as np
import pandas as pd

from capacity_experiment import (make_study, choices, hidden_rule, evaluate, summarize,
                                 AMPLITUDE, MODELS)
from synthetic_history import synthetic_draws


class CapacityExperimentTests(unittest.TestCase):
    def test_calendar_labels_and_options(self):
        draws = synthetic_draws(120, False)
        real = make_study(draws, "real", 7, 8)
        np.testing.assert_array_equal(real.options[np.arange(len(draws)), real.labels],
                                      np.array(list(draws.combination)))
        self.assertIsNone(real.oracle)
        self.assertTrue(np.all(real.options <= draws.maximum.to_numpy()[:, None, None]))
        for options in real.options:
            self.assertEqual(len(set(map(tuple, options))), 8)
            self.assertTrue(np.all(np.diff(options, axis=1) > 0))
        rng = np.random.default_rng(42)
        options, i = choices(rng, 6, 6, [1, 2, 3, 4, 6])
        self.assertEqual(len(set(map(tuple, options))), 6)
        np.testing.assert_array_equal(options[i], [1, 2, 3, 4, 6])

    def test_simulation_uses_only_calendar_and_same_alternatives(self):
        draws = synthetic_draws(160, False)
        calendar = draws[["date", "maximum"]]
        a = make_study(draws, "pair", 9, 12)
        b = make_study(calendar, "pair", 9, 12)
        c = make_study(calendar, "null", 9, 12)
        np.testing.assert_array_equal(a.options, c.options)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.context, b.context)
        np.testing.assert_array_equal(a.features, b.features)
        np.testing.assert_array_equal(c.oracle, 0)
        self.assertFalse(np.array_equal(a.labels, c.labels))

    def test_change_in_answer_affects_only_later_context_and_history(self):
        draws = synthetic_draws(100, False)
        a = make_study(draws, "real", 1, 8)
        draws.at[85, "combination"] = (1, 2, 3, 4, 5)
        b = make_study(draws, "real", 1, 8)
        np.testing.assert_array_equal(a.context[:86], b.context[:86])
        np.testing.assert_array_equal(a.features[:85], b.features[:85])
        # Only the actual candidate in the choice list changed on date 85.
        keep = np.arange(8) != a.labels[85]
        np.testing.assert_array_equal(a.features[85, keep], b.features[85, keep])
        self.assertFalse(np.allclose(a.context[86], b.context[86]))
        self.assertFalse(np.allclose(a.features[86], b.features[86]))

    def test_activation_fading_silence_and_reversal(self):
        for u, weight in [(-1, -1), (-0.5, -0.5), (-0.1, 0), (0.25, 0), (0.5, 0.5), (1, 1)]:
            control = np.array([u, 0., 0., -u, 1.])
            for scenario, peak in (("switch", AMPLITUDE), ("weak", 0.15)):
                np.testing.assert_allclose(hidden_rule(scenario, control),
                                           [peak*weight, -peak*weight, 0., 0.])

    def test_never_trains_on_oracle_and_never_beats_its_expected_score(self):
        data = make_study(synthetic_draws(125, False), "switch", 77, 12)
        scores, gates = evaluate(data, 95, 10, "switch", 0)
        self.assertEqual([s["model"] for s in scores], list(MODELS))
        for row in scores:
            self.assertLessEqual(row["expected_gain"], row["oracle_gain"] + 1e-12)
        data.oracle[:] = 0
        null, _ = evaluate(data, 95, 10, "null", 0)
        for measured, control in zip(scores, null):
            self.assertAlmostEqual(measured["observed_gain"], control["observed_gain"])
            self.assertLessEqual(control["expected_gain"], 1e-12)
        means, states = summarize(pd.DataFrame(scores), pd.DataFrame(gates))
        self.assertTrue((means.recovery <= 1 + 1e-12).all())
        self.assertTrue((states.groupby(["model", "feature"]).n.sum() == 30).all())


if __name__ == "__main__":
    unittest.main()
