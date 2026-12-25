"""Exposure-adjusted waiting and trend, computed before each observed draw."""

import numpy as np

from model import rank_combination


EXTRA_NAMES = ("waiting_survival", "residual_trend")
_DECAY = 0.5 ** (1 / 52)


def extra_features(draws):
    """Return [draw, number, feature] values using only earlier outcomes.

    For previously seen numbers the waiting signal is 1 - 2*P(no hit)
    over eligible draws since the last appearance. Center it only among
    currently eligible numbers that already have a last appearance.

    Trend contrasts the 52-draw half-life weighted mean of y - 5/N against
    the full eligible history mean. Under independent uniform draws the
    variance is sum((w/W - 1/n)^2 * p * (1-p)), including the covariance of
    the two means. Add 4/n^2 to attenuate trends on short histories.
    """
    if draws.date.isna().any() or draws.date.duplicated().any() or not draws.date.is_monotonic_increasing:
        raise ValueError("Unique, increasing draw dates required.")
    features = np.zeros((len(draws), 45, len(EXTRA_NAMES)))
    seen = np.zeros(45, dtype=bool)
    survival = np.ones(45)
    count, weight = np.zeros((2, 45))
    residual, weighted_residual = np.zeros((2, 45))
    variance, weighted_variance, covariance = np.zeros((3, 45))

    for t, draw in enumerate(draws.itertuples(index=False)):
        maximum = draw.maximum
        if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
            raise ValueError("Each pool must contain between 5 and 45 numbers.")
        active = slice(0, maximum)
        known = np.flatnonzero(seen[active])
        if known.size:
            waiting = 1 - 2 * survival[known]
            features[t, known, 0] = waiting - waiting.mean()

        # Scale the difference by n to work in counts. A zero exposure gives
        # zero signal, and the variance regularizer becomes a constant four.
        ratio = np.divide(count, weight, out=np.zeros(45), where=weight > 0)
        delta = ratio * weighted_residual - residual
        var = ratio**2 * weighted_variance + variance - 2 * ratio * covariance
        features[t, active, 1] = delta[active] / np.sqrt(4 + np.maximum(var[active], 0))

        # The current combination enters the state only after both predictions.
        rank_combination(draw.combination, maximum)  # Validate the five distinct eligible members.
        members = np.asarray(draw.combination, dtype=int) - 1
        p = 5 / maximum
        v = p * (1 - p)
        seen[members] = True
        survival[active] *= 1 - p
        survival[members] = 1
        count[active] += 1
        residual[active] -= p
        residual[members] += 1
        variance[active] += v
        weight *= _DECAY
        weight[active] += 1
        weighted_residual *= _DECAY
        weighted_residual[active] -= p
        weighted_residual[members] += 1
        weighted_variance *= _DECAY**2
        weighted_variance[active] += v
        covariance *= _DECAY
        covariance[active] += v
    return features
