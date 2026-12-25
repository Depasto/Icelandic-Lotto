"""Causal three-decile forecasts and their implied number inclusion rates."""

from fractions import Fraction
from functools import lru_cache
import math

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale, unrank_combination


_PRIOR = 50
_COLUMNS = ("index", "maximum", "lower_rank", "upper_rank", "predicted_mass", "uniform_mass")


def _prefix_counts(maximum, stop):
    """Number of sets containing each member among lexicographic ranks < stop."""
    if stop == math.comb(maximum, 5):
        return np.full(maximum, math.comb(maximum - 1, 4), dtype=np.int64)
    boundary = unrank_combination(stop, maximum)
    result = np.zeros(maximum, dtype=np.int64)
    # Partition earlier sets by the first value that differs from the boundary.
    first = 1
    for step, value in enumerate(boundary):
        remaining = 4 - step
        prefix = np.asarray(boundary[:step], dtype=int) - 1
        for smaller in range(first, value):
            completions = math.comb(maximum - smaller, remaining)
            result[prefix] += completions
            result[smaller - 1] += completions
            if remaining:
                # Each possible suffix member fixes one of the free slots.
                result[smaller:] += math.comb(maximum - smaller - 1, remaining - 1)
        first = value + 1
    return result


@lru_cache(maxsize=41)
def _deciles(maximum):
    total = math.comb(maximum, 5)
    edges = np.arange(11, dtype=np.int64) * total // 10
    counts = np.stack([_prefix_counts(maximum, int(edge)) for edge in edges])
    edges.setflags(write=False)
    counts.setflags(write=False)
    return edges, counts


def _estimate(maximum, global_counts, local_counts):
    edges, counts = _deciles(maximum)
    total = int(edges[-1])
    # Use integer numerators so exact ties always go to the leftmost interval.
    # Global frequencies shrink toward the current uniform bin probabilities.
    weights = global_counts * total + _PRIOR * np.diff(edges)
    if local_counts is not None:
        # Local frequencies shrink toward the global estimate.
        weights = local_counts * weights.sum() + _PRIOR * weights
    windows = weights[:-2] + weights[1:-1] + weights[2:]
    start = int(np.argmax(windows))
    low, stop = int(edges[start]), int(edges[start + 3])
    inside = stop - low
    predicted = float(windows[start] / weights.sum())
    uniform = inside / total
    member_counts = counts[start + 3] - counts[start]
    conditional_in = member_counts / inside
    conditional_out = (counts[-1] - member_counts) / (total - inside)
    # Equivalent to P_model(member)/(5/N) - 1, exactly zero at uniform mass.
    feature = (predicted - uniform) * (conditional_in - conditional_out) / (5 / maximum)
    return low, stop - 1, predicted, uniform, feature


def rank_interval_features(draws, next_maximum=None):
    """Return one soft feature per number and an inclusive interval per draw.

    The context uses the preceding own-pool normalized rank quartile and the
    direction of its change. The first two predictions use only global counts.
    Supplying next_maximum appends one forecast without observing a new result.
    """
    if draws.date.isna().any() or draws.date.duplicated().any() or not draws.date.is_monotonic_increasing:
        raise ValueError("Unique, increasing draw dates required.")
    pools = draws.maximum.tolist()
    if next_maximum is not None:
        pools.append(next_maximum)
    features = np.zeros((len(pools), 45, 1))
    details = []
    global_counts = np.zeros(10, dtype=np.int64)
    contexts = np.zeros((4, 3, 10), dtype=np.int64)
    older = previous = None
    for t, maximum in enumerate(pools):
        if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
            raise ValueError("Each pool must contain between 5 and 45 numbers.")
        maximum = int(maximum)
        total = math.comb(maximum, 5)
        local = None
        if older is not None:
            direction = (previous > older) - (previous < older)
            local = contexts[min(3, int(4 * previous)), direction + 1]
        if total < 10:
            # Empty bins make a ten-bin model uninformative for these pools.
            low, high, mass, uniform = 0, total - 1, 1.0, 1.0
        else:
            low, high, mass, uniform, feature = _estimate(maximum, global_counts, local)
            features[t, :maximum, 0] = feature
        details.append((t, maximum, low, high, mass, uniform))

        if t < len(draws):
            rank = int(rank_combination(draws.combination.iloc[t], maximum))
            if total >= 10:
                edges, _ = _deciles(maximum)
                bucket = np.searchsorted(edges, rank, side="right") - 1
                global_counts[bucket] += 1
                if local is not None:
                    local[bucket] += 1
            older, previous = previous, Fraction(rank, rank_scale(maximum))
    return features, pd.DataFrame(details, columns=_COLUMNS)
