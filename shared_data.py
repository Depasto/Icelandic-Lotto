"""Chronological, exposure-adjusted features for one shared rule over numbers."""

import numpy as np

from model import rank_combination, rank_scale


FEATURES = (
    "relative_position", "exposure", "frequency_residual", "weighted_residual",
    "previous_member", "pair_residual_with_previous", "previous_index",
    "previous_change", "previous_direction", "pool", "newly_eligible",
)


class History:
    """Observe only completed draws. Query before observing the next answer."""

    def __init__(self):
        self.observed = np.zeros(45)
        self.expected = np.zeros(45)
        self.variance = np.zeros(45)
        self.recent = np.zeros(45)
        self.recent_variance = np.zeros(45)
        self.pairs = np.zeros((45, 45))
        self.pair_variance = np.zeros((45, 45))
        self.last = None
        self.index = None
        self.change = 0.0

    def observe(self, combination, maximum):
        if not 5 <= maximum <= 45:
            raise ValueError("Invalid pool size.")
        q = rank_combination(combination, maximum) / rank_scale(maximum)
        members = np.asarray(combination, dtype=int) - 1
        p = 5 / maximum
        pair_p = 20 / (maximum * (maximum - 1))
        self.observed[members] += 1
        self.expected[:maximum] += p
        self.variance[:maximum] += p * (1 - p)
        # Half-life in observed draws. Earlier observations also enter the full totals.
        decay = 0.5 ** (1 / 52)
        self.recent *= decay
        self.recent[:maximum] -= p
        self.recent[members] += 1
        self.recent_variance *= decay ** 2
        self.recent_variance[:maximum] += p * (1 - p)
        self.pairs[:maximum, :maximum] -= pair_p
        self.pairs[np.ix_(members, members)] += 1
        np.fill_diagonal(self.pairs, 0)
        self.pair_variance[:maximum, :maximum] += pair_p * (1 - pair_p)
        self.last = members
        self.change = q - self.index if self.index is not None else 0.0
        self.index = q

    def features(self, maximum):
        if not 5 <= maximum <= 45:
            raise ValueError("Invalid pool size.")
        result = np.zeros((45, len(FEATURES)))
        # A small variance floor shrinks unreliable deviations for new numbers.
        result[:, 0] = 2 * np.arange(45) / (maximum - 1) - 1
        result[:, 1] = self.expected / (self.expected + 10)
        result[:, 2] = (self.observed - self.expected) / np.sqrt(4 + self.variance)
        result[:, 3] = self.recent / np.sqrt(4 + self.recent_variance)
        if self.last is not None:
            result[self.last, 4] = 1
            z = self.pairs[:, self.last] / np.sqrt(4 + self.pair_variance[:, self.last])
            result[:, 5] = z.sum(axis=1) / (5 - result[:, 4])
            result[:, 6] = 2 * self.index - 1
            result[:, 7] = self.change
            result[:, 8] = np.sign(self.change)
        result[:, 9] = maximum / 45
        result[:, 10] = self.expected == 0
        result[maximum:] = 0
        return result


def build_features(draws):
    """Return one pre-draw feature matrix per date and the state for the next draw."""
    if draws.date.isna().any() or draws.date.duplicated().any() or not draws.date.is_monotonic_increasing:
        raise ValueError("Unique, increasing draw dates required.")
    history = History()
    features = np.empty((len(draws), 45, len(FEATURES)))
    for i, row in enumerate(draws.itertuples(index=False)):
        features[i] = history.features(int(row.maximum))
        history.observe(row.combination, int(row.maximum))
    return features, history
