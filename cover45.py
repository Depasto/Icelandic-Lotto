"""A 1,000-row 5/45 template with at least three matches on a row for every result."""
from functools import lru_cache
from itertools import combinations
import math

import numpy as np
from scipy.sparse import csr_matrix

from prefix_coverage import _colex, _subsets, _tables

N = 45
SIZE = 1000
TOTAL = math.comb(N, 5)
TRIPLES = _subsets(5, 3)


def _transversals():
    """729 tickets visiting all five groups. Every cross-group triple appears once."""
    # Encode x + y*i as x + 3*y over GF(3), with i*i = -1.
    def add(a, b):
        return (a % 3 + b % 3) % 3 + 3 * ((a // 3 + b // 3) % 3)

    def mul(a, b):
        x, y = a % 3, a // 3
        u, v = b % 3, b // 3
        return (x*u - y*v) % 3 + 3 * ((x*v + y*u) % 3)

    # Evaluate each quadratic (including lower degrees) at five distinct points.
    a, b, c = np.indices((9, 9, 9)).reshape(3, -1, 1)
    t = np.arange(5)
    return 9*t + add(mul(add(mul(a, t), b), t), c)


def _local_blocks():
    """Extend to a maximal family within at most two of the five groups."""
    groups = np.arange(45).reshape(5, 9)
    pairs = _subsets(18, 5)
    choices = np.unique(np.vstack([np.r_[groups[i], groups[j]][pairs]
                                   for i, j in combinations(range(5), 2)]), axis=0)
    ids = _colex(choices[:, TRIPLES])
    first = (choices // 9 == choices[:, :1] // 9).sum(axis=1)
    # This deterministic order gives 271 blocks. The two constants were
    # found on the combinatorial problem alone, without any draw history.
    order = np.random.default_rng(166).permutation(len(choices))
    priority = order[np.maximum(first, 5-first)[order] >= 4][:166]
    used = np.zeros(math.comb(45, 3), dtype=bool)
    picked = []
    for i in np.r_[priority, order]:
        if not used[ids[i]].any():
            used[ids[i]] = True
            picked.append(i)
    if len(picked) != 271 or not used[ids].any(axis=1).all():
        raise RuntimeError("The two-group construction did not yield 271 covering blocks.")
    return choices[picked]


def _order(blocks):
    """Add the row that covers most new 3+ outcomes, breaking ties by row ID."""
    incidence = _tables(N)[0][1]
    outcomes = np.sort(incidence[_colex(blocks[:, TRIPLES])].reshape(len(blocks), -1), axis=1)
    unique = np.ones_like(outcomes, dtype=bool)
    unique[:, 1:] = outcomes[:, 1:] != outcomes[:, :-1]
    # One row covers itself, 200 one-number swaps and 7800 two-number swaps.
    ids = outcomes[unique].reshape(len(blocks), 8001)
    del outcomes, unique
    by_result = csr_matrix((np.ones(ids.size, dtype=np.int8), ids.ravel(),
                            np.arange(len(blocks)+1, dtype=np.int32)*ids.shape[1]),
                           shape=(len(blocks), TOTAL)).tocsc()
    # Disjoint triple sets imply at most ten tickets per possible result.
    offset = by_result.indptr
    lengths = np.diff(offset)
    neighbors = np.full((TOTAL, 10), len(blocks), dtype=np.int16)
    for j in range(10):
        take = lengths > j
        neighbors[take, j] = by_result.indices[offset[:-1][take] + j]
    gains = np.full(len(blocks), ids.shape[1], dtype=int)
    remaining = np.ones(TOTAL, dtype=bool)
    order = []
    for _ in range(len(blocks)):
        pick = int(np.argmax(gains))
        candidates = ids[pick]
        new = candidates[remaining[candidates]]
        if gains[pick] != len(new) or not len(new):
            raise RuntimeError("Inconsistent incremental coverage.")
        remaining[new] = False
        gains -= np.bincount(neighbors[new].ravel(), minlength=len(blocks)+1)[:-1]
        order.append(pick)
    if remaining.any():
        raise RuntimeError("Incomplete 3+ coverage.")
    return blocks[order]


@lru_cache(maxsize=1)
def template():
    """Zero-based number labels. Sorting the rows affects only short prefixes."""
    blocks = np.vstack((_transversals(), _local_blocks()))
    if len(blocks) != SIZE or np.unique(_colex(blocks[:, TRIPLES])).size != 10*SIZE:
        raise RuntimeError("Duplicate triple in 5/45 template.")
    result = _order(blocks)
    result.setflags(write=False)
    return result


def make_ranking(history, seed=42, attempts=256):
    """Relabel the fixed template, rejecting any overlap with known winning sets."""
    forbidden = set()
    for row in history:
        if (len(row) != 5 or any(not isinstance(i, (int, np.integer)) or not 1 <= i <= N for i in row)
                or len(set(row)) != 5):
            raise ValueError("Invalid historical set.")
        forbidden.add(tuple(sorted(row)))
    blocks = template()
    rng = np.random.default_rng(seed)
    for _ in range(attempts):
        labels = rng.permutation(N) + 1
        tickets = np.sort(labels[blocks], axis=1)
        if forbidden.isdisjoint(map(tuple, tickets)):
            return tickets
    raise RuntimeError("No history-free relabelling found within the attempt budget.")
