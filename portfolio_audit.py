"""Exhaustive distribution of the best match in each prefix of a ranking."""

from functools import lru_cache
from itertools import combinations
import math

import numpy as np


@lru_cache(maxsize=1)
def _outcomes(maximum):
    """All legal outcomes, including combinations already drawn in the past."""
    rows = np.fromiter(combinations(range(maximum), 5), dtype=(np.int8, 5),
                       count=math.comb(maximum, 5))
    columns = rows.T.copy()
    columns.setflags(write=False)
    return columns


def best_hit_counts(tickets, maximum=45, cutoffs=(1, 10, 50, 100, 500, 1000)):
    """Count outcomes by maximum number of matches among the first k tickets.

    Row i corresponds to cutoffs[i], even when cutoffs repeat or are unsorted.
    Column j counts outcomes with a best match of exactly j. Each possible
    five-set contributes once per row, regardless of ties between tickets.
    """
    if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
        raise ValueError("Pool size must be an integer from 5 through 45.")
    maximum = int(maximum)
    tickets = np.asarray(tickets)
    if (tickets.ndim != 2 or tickets.shape[1] != 5 or tickets.dtype.kind not in "iu"
            or np.any(tickets < 1) or np.any(tickets > maximum)):
        raise ValueError("Supply five integers from the active pool per ticket.")
    tickets = np.sort(tickets.astype(np.int8), axis=1) - 1
    if np.any(np.diff(tickets, axis=1) == 0) or len(np.unique(tickets, axis=0)) != len(tickets):
        raise ValueError("Tickets must be distinct and contain five different numbers.")
    cutoffs = np.asarray(cutoffs)
    if (cutoffs.ndim != 1 or not cutoffs.size or cutoffs.dtype.kind not in "iu"
            or np.any(cutoffs < 1) or np.any(cutoffs > len(tickets))):
        raise ValueError("Each cutoff must be an available positive integer prefix length.")
    cutoffs = cutoffs.astype(np.intp)
    limit = int(cutoffs.max())
    columns = tickets[:limit].T
    positions = np.arange(1, limit + 1, dtype=np.int32)
    outcomes = _outcomes(maximum)
    at_least = np.empty((len(cutoffs), 6), dtype=np.int64)
    at_least[:, 0] = outcomes.shape[1]
    at_least[:, 5] = cutoffs  # Exactly one outcome per distinct ticket.
    for size in range(1, 5):
        # A match of size >= s occurs when any s-subset of the drawn numbers
        # also occurs in a ticket. Track its earliest position for all k at once.
        first = np.full((maximum,) * size, limit + 1, dtype=np.int32)
        for subset in combinations(range(5), size):
            np.minimum.at(first, tuple(columns[i] for i in subset), positions)
        earliest = np.full(outcomes.shape[1], limit + 1, dtype=np.int32)
        for subset in combinations(range(5), size):
            matches = first[tuple(outcomes[i] for i in subset)]
            np.minimum(earliest, matches, out=earliest)
        cumulative = np.bincount(earliest, minlength=limit + 2).cumsum()
        at_least[:, size] = cumulative[cutoffs]
    at_least[:, :-1] -= at_least[:, 1:]
    return at_least
