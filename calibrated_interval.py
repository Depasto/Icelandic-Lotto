"""Causal Bayesian averaging of uniform, global and conditional rank forecasts."""

from fractions import Fraction
import math

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale
from rank_interval import _COLUMNS, _PRIOR, _deciles


_WEIGHTS = ("w_uniform", "w_global", "w_context")
_TOLERANCE = 16 * np.finfo(float).eps


def _distributions(edges, global_counts, local_counts):
    uniform = np.diff(edges) / edges[-1]
    marginal = (global_counts + _PRIOR * uniform) / (global_counts.sum() + _PRIOR)
    if local_counts is None:
        conditional = marginal
    else:
        conditional = (local_counts + _PRIOR * marginal) / (local_counts.sum() + _PRIOR)
    return np.stack((uniform, marginal, conditional))


def _interval(maximum, edges, counts, distribution):
    """Choose one interval from the predictive mixture before observing its label."""
    windows = distribution[:-2] + distribution[1:-1] + distribution[2:]
    start = int(np.flatnonzero(windows >= windows.max() - _TOLERANCE)[0])
    low, stop = int(edges[start]), int(edges[start + 3])
    inside = stop - low
    outside = int(edges[-1]) - inside
    uniform = inside / int(edges[-1])
    mass = float(windows[start])
    if abs(mass - uniform) <= _TOLERANCE:
        mass = uniform
    members = counts[start + 3] - counts[start]
    contrast = members / inside - (counts[-1] - members) / outside
    lift = (mass - uniform) * contrast / (5 / maximum)
    return low, stop - 1, mass, uniform, lift


def calibrated_interval_features(draws, next_maximum=None):
    """Return relative number inclusion lifts and pre-draw interval diagnostics.

    Start with equal model probabilities. Each observed bin multiplies each
    model's weight by its probability of that bin, regardless of which interval
    was selected. Histograms and weights change only after a forecast is fixed.
    """
    if draws.date.isna().any() or draws.date.duplicated().any() or not draws.date.is_monotonic_increasing:
        raise ValueError("Unique, increasing draw dates required.")
    pools = draws.maximum.tolist()
    if next_maximum is not None:
        pools.append(next_maximum)
    features = np.zeros((len(pools), 45, 1))
    details = []
    global_counts = np.zeros(10, dtype=int)
    contexts = np.zeros((4, 3, 10), dtype=int)
    log_weights = np.zeros(3)
    older = previous = None
    for t, maximum in enumerate(pools):
        if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
            raise ValueError("Each pool must contain between 5 and 45 numbers.")
        maximum = int(maximum)
        total = math.comb(maximum, 5)
        weights = np.exp(log_weights - log_weights.max())
        weights /= weights.sum()
        if total < 10:
            # Tiny pools have empty bins and provide no evidence for the models.
            low, high, mass, uniform = 0, total - 1, 1.0, 1.0
        else:
            local = None
            if older is not None:
                direction = (previous > older) - (previous < older)
                local = contexts[min(3, int(4 * previous)), direction + 1]
            edges, counts = _deciles(maximum)
            models = _distributions(edges, global_counts, local)
            low, high, mass, uniform, lift = _interval(maximum, edges, counts, weights @ models)
            features[t, :maximum, 0] = lift
        details.append((t, maximum, low, high, mass, uniform, *weights))

        if t < len(draws):
            rank = int(rank_combination(draws.combination.iloc[t], maximum))
            if total >= 10:
                bucket = np.searchsorted(edges, rank, side="right") - 1
                log_weights += np.log(models[:, bucket])
                log_weights -= log_weights.max()
                global_counts[bucket] += 1
                if local is not None:
                    local[bucket] += 1
            older, previous = previous, Fraction(rank, rank_scale(maximum))
    return features, pd.DataFrame(details, columns=(*_COLUMNS, *_WEIGHTS))
