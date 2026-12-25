"""Reorder existing tickets for short lists without using the target draw."""

from functools import lru_cache
import math

import numpy as np

from prefix_coverage import _colex, _tables, coverage_counts


@lru_cache(maxsize=41)
def pair_cost(maximum):
    """Count outcomes shared by two 3+ neighborhoods as a function of ticket overlap."""
    costs = np.zeros(6, dtype=np.int64)
    for shared in range(6):
        outside = maximum - 10 + shared
        if outside < 0:
            continue
        unique = 5 - shared
        for both in range(shared + 1):
            for left in range(max(3 - both, 0), unique + 1):
                for right in range(max(3 - both, 0), unique + 1):
                    rest = 5 - both - left - right
                    if 0 <= rest <= outside:
                        costs[shared] += (math.comb(shared, both) * math.comb(unique, left)
                                          * math.comb(unique, right) * math.comb(outside, rest))
    return costs


def _gains(available, triples, quadruples, ids):
    # A 3-, 4- or 5-match outcome occurs 1, 4 or 10 times in the triple
    # rows, and 0, 1 or 5 times in the quadruple rows. Correct the overcount.
    return (np.count_nonzero(available[triples], axis=(1, 2))
            - 3 * np.count_nonzero(available[quadruples], axis=(1, 2))
            + 6 * available[ids])


def _greedy(tickets, maximum, depth):
    # A pair of tickets sharing at most two numbers cannot have any common
    # 4+ outcome. This restriction preserves the maximum possible 4+ coverage.
    overlap_cost = pair_cost(maximum)
    costs = np.zeros(len(tickets), dtype=np.int64)
    allowed = np.ones(len(tickets), dtype=bool)
    used = np.zeros(len(tickets), dtype=bool)
    available = np.ones(math.comb(maximum, 5), dtype=bool)
    values = np.sort(tickets, axis=1).astype(int) - 1
    (pos3, table3), (pos4, table4) = _tables(int(maximum))
    triples = _colex(values[:, pos3])
    quadruples = _colex(values[:, pos4])
    ids = _colex(values)
    masks = (np.int64(1) << values).sum(axis=1)
    selected = []
    for _ in range(depth):
        remaining = np.flatnonzero(allowed)
        if len(remaining) == 0:
            return None
        # Stable tie breaks respect the upstream order. Among a short list
        # of low-overlap tickets maximize exact additional 3+ coverage.
        order = np.argsort(costs[remaining], kind="stable")[:4]
        choices = remaining[order]
        neighbors = table3[triples[choices]]
        gain = _gains(available, neighbors, table4[quadruples[choices]], ids[choices])
        best = int(np.argmax(gain))
        pick = choices[best]
        used[pick] = True
        selected.append(pick)
        available[neighbors[best]] = False
        if hasattr(np, "bitwise_count"):
            overlap = np.bitwise_count(masks & masks[pick])
        else:
            overlap = np.isin(values, values[pick]).sum(axis=1)
        allowed &= overlap < 3
        costs += overlap_cost[overlap]
    return np.concatenate((selected, np.flatnonzero(~used)))


def rerank(tickets, maximum, cutoffs=(1, 10, 50, 100)):
    """Return original row indices in the new order and exact before/after counts."""
    tickets = np.asarray(tickets)
    before = coverage_counts(tickets, maximum, cutoffs)
    ordered = np.sort(tickets, axis=1)
    if (np.any(ordered < 1) or np.any(ordered > maximum)
            or np.any(ordered[:, 1:] == ordered[:, :-1])
            or len(np.unique(ordered, axis=0)) != len(tickets)):
        raise ValueError("Tickets must be distinct legal five-sets.")
    order = _greedy(ordered, maximum, max(cutoffs))
    if order is not None:
        after = coverage_counts(ordered[order], maximum, cutoffs)
        if np.all(after >= before):
            return order, before, after
    # Keep the original ranking when the construction stalls or any monitored
    # prefix loses exact coverage. This check uses no realized outcomes.
    return np.arange(len(tickets)), before, before.copy()
