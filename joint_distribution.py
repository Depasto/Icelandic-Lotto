"""Exact joint probabilities for the whole-ticket model in CoveragePool order."""

from functools import lru_cache
import math

import numpy as np

from capacity_model import FEATURES, ticket_features
from prefix_coverage import _subsets
from shared_data import History


@lru_cache(maxsize=1)
def _lookups(maximum):
    # Reversing the sequence and reflecting each sorted tuple maps lex to colex.
    # All tuples ending in e (zero based) start at C(e, k) in colex order.
    quads = (maximum - 1 - _subsets(maximum, 4)[::-1, ::-1]).T.copy()
    starts = np.array([math.comb(e, 4) for e in range(maximum)], dtype=np.int32)
    abc = np.arange(quads.shape[1], dtype=np.int32) - starts[quads[3]]
    return quads, abc, starts


@lru_cache(maxsize=1)
def _patterns(maximum):
    # Both cyclic features depend only on the current pool. Use the same
    # implementation as in training, in bounded chunks, once per pool size.
    tickets = maximum - _subsets(maximum, 5)[::-1, ::-1]
    result = np.empty((2, len(tickets)), dtype=np.int8)
    empty = History()
    for start in range(0, len(tickets), 8192):
        chunk = slice(start, start + 8192)
        result[:, chunk] = ticket_features(empty, tickets[chunk], maximum)[:, :2].T
    return result


def outcome_probabilities(history, maximum, gates):
    """Return one normalized mass per legal outcome indexed by zero-based colex.

    History only determines the two memory features. Even an already observed
    set remains in the normalizer. Filtering applies to proposals separately.
    """
    if not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
        raise ValueError("Pool size must be an integer from 5 through 45.")
    maximum = int(maximum)
    gates = np.asarray(gates, dtype=np.float64)
    if gates.shape != (len(FEATURES),) or not np.isfinite(gates).all():
        raise ValueError("Expected one finite weight per ticket feature.")
    count = math.comb(maximum, 5)
    if not np.any(gates):
        return np.full(count, 1.0 / count)

    if gates[0] or gates[1]:
        pair, triple = _patterns(maximum)
        scores = gates[0] * pair + gates[1] * triple
    else:
        scores = np.zeros(count)

    if gates[2] or gates[3]:
        (a, b, c, d), abc, starts = _lookups(maximum)
        if gates[2]:
            z = history.pairs / np.sqrt(4 + history.pair_variance)
            # Adding d to abc contributes exactly three pairs. Reuse these
            # contributions for the fourth and fifth members of every outcome.
            added = z[a, d] + z[b, d] + z[c, d]
            pairs4 = z[a, b] + z[a, c] + z[b, c] + added
        if gates[3]:
            recent = history.recent / np.sqrt(4 + history.recent_variance)
            recent4 = recent[a] + recent[b] + recent[c] + recent[d]

        for e in range(4, maximum):
            size = starts[e]
            block = scores[math.comb(e, 5):math.comb(e + 1, 5)]
            if gates[2]:
                # abcd contributes six pairs, abce adds ae, be, ce, then de.
                memory = pairs4[:size] + added[size:][abc[:size]]
                memory += z[d[:size], e]
                memory /= math.sqrt(10)
                block += gates[2] * np.clip(memory, -3, 3)
            if gates[3]:
                singles = (recent4[:size] + recent[e]) / math.sqrt(5)
                block += gates[3] * np.clip(singles, -3, 3)

    scores -= scores.max()
    np.exp(scores, out=scores)
    scores /= scores.sum()
    return scores
