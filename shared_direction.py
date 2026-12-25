"""Direction probabilities of a normalized lexicographic five-set index."""

import math
from numbers import Integral

import numpy as np

from model import rank_scale, unrank_combination


def direction_probs(logits, maximum, previous_rank, previous_maximum):
    """Return [down, equal, up] under the full five-set distribution.

    Compare indices normalized in their respective pools. The observed history
    restricts tickets, but all real outcomes remain possible for this calculation.
    """
    for pool in (maximum, previous_maximum):
        if not isinstance(pool, Integral) or not 5 <= pool <= 45:
            raise ValueError("Both pools must be integers between 5 and 45.")
    if (isinstance(previous_rank, bool) or not isinstance(previous_rank, Integral)
            or not 0 <= previous_rank < math.comb(previous_maximum, 5)):
        raise ValueError("Previous rank is outside the previous pool.")
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 1 or not maximum <= scores.size <= 45 or not np.isfinite(scores[:maximum]).all():
        raise ValueError("Expected one finite logit per eligible number.")
    scores = scores[:maximum]
    if maximum == 5:
        return np.array([1., 0., 0.]) if previous_rank else np.array([0., 1., 0.])
    rank, remainder = divmod(int(previous_rank) * rank_scale(maximum), rank_scale(previous_maximum))
    boundary = unrank_combination(rank, maximum)

    # suffix[k, i] = log total weight of k-sets from zero-based positions i onward.
    # Generate each set exactly once, grouping it by its first member.
    suffix = np.full((6, maximum + 1), -np.inf)
    suffix[0] = 0.0
    for k in range(1, 6):
        first = scores + suffix[k - 1, 1:]
        suffix[k, :-1] = np.logaddexp.accumulate(first[::-1])[::-1]

    lower = upper = -np.inf
    prefix_weight, start = 0.0, 0
    for step, number in enumerate(boundary):
        i = number - 1
        # Partition by the first position where a set differs from the boundary.
        skipped = scores[start:i] + suffix[4 - step, start + 1:i + 1]
        lower = np.logaddexp(lower, prefix_weight + np.logaddexp.reduce(skipped))
        upper = np.logaddexp(upper, prefix_weight + suffix[5 - step, i + 1])
        prefix_weight += scores[i]
        start = i + 1
    # A non-integral cutoff puts its floor strictly below the previous index.
    if remainder:
        lower = np.logaddexp(lower, prefix_weight)
        prefix_weight = -np.inf
    masses = np.exp(np.array([lower, prefix_weight, upper]) - suffix[5, 0])
    return masses / masses.sum()
