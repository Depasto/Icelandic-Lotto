"""Exact coverage of 3+ and 4+ outcomes at the front of a ticket ranking."""

from functools import lru_cache
from itertools import combinations
import math

import numpy as np


_CHOOSE = np.array([[math.comb(n, k) for n in range(45)] for k in range(1, 6)],
                   dtype=np.int32)


def _subsets(n, size):
    return np.fromiter(combinations(range(n), size), dtype=(np.int8, (size,)),
                       count=math.comb(n, size))


def _colex(values):
    """Dense IDs of sorted, zero-based subsets, with the final axis as members."""
    ids = np.zeros(values.shape[:-1], dtype=np.int32)
    for i in range(values.shape[-1]):
        ids += _CHOOSE[i, values[..., i]]
    return ids


def _outcomes(maximum, size):
    """Map each triple or quadruple to all full outcomes containing it."""
    subsets = _subsets(maximum, size)
    completions = _subsets(maximum - size, 5 - size)
    table = np.empty((len(subsets), len(completions)), dtype=np.int32)
    # Bound temporary storage even for C(45, 3) * C(42, 2) completions.
    block_size = (1 << 17) // len(completions)
    for start in range(0, len(subsets), block_size):
        fixed = subsets[start:start + block_size]
        available = np.ones((len(fixed), maximum), dtype=bool)
        available[np.arange(len(fixed))[:, None], fixed] = False
        others = np.nonzero(available)[1].reshape(len(fixed), -1)
        full = np.empty((len(fixed), len(completions), 5), dtype=np.int8)
        full[:, :, :size] = fixed[:, None, :]
        full[:, :, size:] = others[:, completions]
        full.sort(axis=-1)
        table[_colex(fixed)] = _colex(full)
    table.setflags(write=False)
    return table


@lru_cache(maxsize=1)
def _tables(maximum):
    # Keep one pool, about 70 MiB for both tables combined at the largest N.
    return tuple((_subsets(5, size), _outcomes(maximum, size)) for size in (3, 4))


def coverage_counts(tickets, maximum, cutoffs=(1, 10, 50, 100)):
    """Count distinct full outcomes with at least 3 and at least 4 matches.

    The result has one row per requested prefix length in the original order.
    History restricts proposed tickets only. All possible future outcomes count.
    """
    if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
        raise ValueError("Pool size must be an integer from 5 through 45.")
    tickets = np.asarray(tickets)
    cutoffs = np.asarray(cutoffs)
    if tickets.ndim != 2 or tickets.shape[1] != 5 or tickets.dtype.kind not in "iu":
        raise ValueError("Expected five integers per ticket.")
    if (cutoffs.ndim != 1 or not cutoffs.size or cutoffs.dtype.kind not in "iu"
            or np.any(cutoffs < 1) or np.any(cutoffs > min(len(tickets), 100))):
        raise ValueError("Prefix lengths must be between 1 and 100 and available in the ranking.")
    first = np.sort(tickets[:cutoffs.max()], axis=1)
    if np.any(first < 1) or np.any(first > maximum) or np.any(np.diff(first, axis=1) == 0):
        raise ValueError("Each ticket must contain five distinct eligible numbers.")
    first = first.astype(np.int8) - 1
    counts = np.empty((len(cutoffs), 2), dtype=np.int64)
    order = np.argsort(cutoffs)
    covered = np.zeros(math.comb(maximum, 5), dtype=bool)
    for column, (positions, table) in enumerate(_tables(int(maximum))):
        covered.fill(False)
        subset_ids = _colex(first[:, positions])
        start = 0
        for i in order:
            stop = cutoffs[i]
            covered[table[subset_ids[start:stop]]] = True
            counts[i, column] = np.count_nonzero(covered)
            start = stop
    return counts
