"""Score five-number predictions by intersection, independently of rank distance.

Uniform probabilities use exact combinatorial counts, including exclusions by
combination identity, without enumerating the space of possible predictions.
"""

import math
from numbers import Integral

import numpy as np


DEFAULT_POINTS = (0, 1, 3, 20, 60, 100)
MAXIMUM = 45


def _integer(value, name, minimum, maximum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be an integer from {minimum} through {maximum}.")
    return int(value)


def _maximum(value):
    return _integer(value, "maximum", 5, MAXIMUM)


def _combination(value, maximum):
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError("A combination must contain five distinct integers.") from error
    if len(values) != 5:
        raise ValueError("A combination must contain five distinct integers.")
    values = tuple(_integer(number, "number", 1, maximum) for number in values)
    if len(set(values)) != 5:
        raise ValueError("A combination must contain five distinct integers.")
    return tuple(sorted(values))


def _sequence(values, name):
    try:
        return list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence.") from error


def _hits(hits):
    values = np.asarray(hits, dtype=object)
    if values.ndim != 1:
        raise ValueError("hits must be a one-dimensional sequence.")
    return np.asarray([_integer(value, "hit count", 0, 5) for value in values], dtype=np.int64)


def _points(points):
    try:
        values = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("points must contain six finite nonnegative nondecreasing rewards.") from error
    if (values.shape != (6,) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(np.diff(values) < 0)):
        raise ValueError("points must contain six finite nonnegative nondecreasing rewards.")
    return values


def match_counts(actual_combinations, predicted_combinations, maxima):
    """Return per-row intersections after validating both legal combinations.

    ``maxima`` may be one integer for every row or a sequence of the same
    length as the observations. Number order within a combination is ignored.
    Historical pool sizes must be supplied for their corresponding rows.
    """
    actual = _sequence(actual_combinations, "actual_combinations")
    predicted = _sequence(predicted_combinations, "predicted_combinations")
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted combinations must have matching lengths.")
    if isinstance(maxima, (Integral, bool, np.bool_)):
        pools = [_maximum(maxima)] * len(actual)
    else:
        pools = [_maximum(value) for value in _sequence(maxima, "maxima")]
        if len(pools) != len(actual):
            raise ValueError("maxima must match the number of combination pairs.")
    return np.asarray([
        len(set(_combination(observed, maximum)).intersection(_combination(forecast, maximum)))
        for observed, forecast, maximum in zip(actual, predicted, pools)
    ], dtype=np.int64)


def hits_to_points(hits, points=DEFAULT_POINTS):
    """Map integer hit counts 0..5 to a configurable six-value reward table."""
    return _points(points)[_hits(hits)]


def overlap_summary(hits, points=DEFAULT_POINTS):
    """Summarize nonempty observations; all event rates are fractions 0..1."""
    hits = _hits(hits)
    if not len(hits):
        raise ValueError("At least one hit count is required for a summary.")
    rewards = hits_to_points(hits, points)
    histogram = np.bincount(hits, minlength=6)
    result = {
        "samples": len(hits),
        "mean_hits": float(np.mean(hits)),
        "hit_histogram": {str(number): int(count) for number, count in enumerate(histogram)},
        "mean_overlap_points": float(np.mean(rewards)),
    }
    for name, threshold in [("at_least_3", 3), ("at_least_4", 4), ("exact5", 5)]:
        count = int(histogram[threshold:].sum())
        result[f"{name}_count"] = count
        result[f"{name}_rate"] = count / len(hits)
    return result


def uniform_hit_distribution(maximum, actual_combination=None, excluded=()):
    """Return probabilities for 0..5 matches from a uniform legal prediction.

    With no exclusions, the distribution is hypergeometric and does not need
    an actual combination. If any exclusions are supplied, a legal actual
    combination is required to count their intersections. Exclusions must be
    five distinct integers in 1..45; valid sets containing a number outside
    the current pool are ignored. Duplicate or differently ordered exclusions
    count once. Exhausting the legal prediction space raises ValueError.

    The result conditions on the given actual outcome and the remaining
    prediction space. It does not assert that the future actual outcome is
    unable to repeat a historical combination.
    """
    maximum = _maximum(maximum)
    actual = (None if actual_combination is None
              else set(_combination(actual_combination, maximum)))
    excluded = _sequence(excluded, "excluded")
    if excluded and actual is None:
        raise ValueError("actual_combination is required when exclusions are supplied.")
    removed = {_combination(combination, MAXIMUM) for combination in excluded}
    removed = {combination for combination in removed if combination[-1] <= maximum}
    available = math.comb(maximum, 5) - len(removed)
    if available == 0:
        raise ValueError("No unseen legal combinations remain.")

    counts = [math.comb(5, hits) * math.comb(maximum - 5, 5 - hits)
              if 5 - hits <= maximum - 5 else 0 for hits in range(6)]
    for combination in removed:
        counts[len(actual.intersection(combination))] -= 1
    return np.asarray(counts, dtype=np.float64) / available
