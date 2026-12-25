"""Greedy whole-portfolio selection with an optional bounded index indicator.

Coverage is the exact union of legal five-number OUTCOMES matched in at least
four places. Historical exclusions apply to proposed tickets, not outcomes.
Combining this coverage with neural preferences is a ranking heuristic, not a
calibrated probability of success under the learned distribution.
"""

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit


def _candidates(candidates, maximum):
    if isinstance(maximum, (bool, np.bool_)) or not isinstance(maximum, (int, np.integer)) or not 5 <= maximum <= 45:
        raise ValueError("maximum must be an integer in 5..45.")
    values = np.asarray(candidates)
    if values.ndim != 2 or values.shape[1] != 5 or not len(values) or values.dtype.kind not in "iu":
        raise ValueError("Candidates must be a nonempty integer array of shape (K,5).")
    values = np.sort(values.astype(np.int64), axis=1)
    if np.any(values < 1) or np.any(values > maximum) or np.any(np.diff(values, axis=1) == 0):
        raise ValueError("Every candidate must have five distinct numbers from the pool.")
    if len(np.unique(values, axis=0)) != len(values):
        raise ValueError("Candidates must be distinct complete sets.")
    return values


class CoveragePool:
    """Sparse incidence between proposed tickets and all outcomes they cover.

    Outcome IDs use the exact combinatorial colex rank, internally only. User
    facing combination indices keep the project's original lexicographic order.
    A ticket covers itself and 5*(N-5) one-number replacements. Each row is
    unique, so sparse counts need no duplicate correction.
    """

    def __init__(self, candidates, maximum):
        values = _candidates(candidates, maximum)
        self.candidates = values
        self.maximum = int(maximum)
        self.total_outcomes = math.comb(self.maximum, 5)
        self.outcomes_per_ticket = 1 + 5 * (self.maximum - 5)
        choose = np.asarray([[math.comb(v, k) if k <= v else 0 for k in range(6)]
                             for v in range(self.maximum + 1)], dtype=np.int64)
        original = choose[values - 1, np.arange(1, 6)].sum(axis=1)
        neighbors = [original[:, None]]
        additions = np.arange(1, self.maximum + 1)
        allowed = ~(values[:, :, None] == additions[None, None, :]).any(axis=1)
        for drop in range(5):
            kept = np.delete(values, drop, axis=1)
            base = choose[kept - 1, np.arange(1, 5)].sum(axis=1)
            positions = (kept[:, None, :] < additions[None, :, None]).sum(axis=2)
            encoded = base[:, None] + choose[additions[None, :] - 1, positions + 1]
            for position in range(4):
                delta = (choose[kept[:, position] - 1, position + 2] -
                         choose[kept[:, position] - 1, position + 1])
                encoded += (additions[None, :] < kept[:, position, None]) * delta[:, None]
            neighbors.append(encoded[allowed].reshape(len(values), self.maximum - 5))
        self.outcomes = np.concatenate(neighbors, axis=1).astype(np.int32)
        width = self.outcomes_per_ticket
        incidence = csr_matrix((np.ones(self.outcomes.size, dtype=np.int8),
                                self.outcomes.ravel(),
                                np.arange(len(values) + 1, dtype=np.int32) * width),
                               shape=(len(values), self.total_outcomes)).tocsc()
        self.inverted_candidates = incidence.indices
        self.offsets = incidence.indptr

    def covered_count(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(self.candidates)):
            raise ValueError("Invalid candidate indices.")
        return int(len(np.unique(self.outcomes[indices].ravel())))


def index_compatibility(normalized_ranks, predicted_index, previous_index,
                        index_width=0.2, direction_width=0.1):
    """Bounded soft bonus for the predicted rank region and implied direction.

    Both historical reference and candidates are normalized in their own pools.
    No candidate is removed by this indicator, even on the opposite side.
    """
    q = np.asarray(normalized_ranks, dtype=float)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Normalized ranks must lie in [0,1].")
    scalars = np.asarray([predicted_index, previous_index, index_width, direction_width], dtype=float)
    if (not np.isfinite(scalars).all() or not 0 <= predicted_index <= 1 or
            not 0 <= previous_index <= 1 or index_width <= 0 or direction_width <= 0):
        raise ValueError("Invalid index forecast, previous index or widths.")
    near = np.exp(-0.5 * ((q - predicted_index) / index_width) ** 2)
    delta = predicted_index - previous_index
    sign = 0 if abs(delta) <= 1e-12 else np.sign(delta)
    direction = expit(sign * (q - previous_index) / direction_width)
    return 0.5 * (near + direction)


def select_portfolio(candidates, model_logp, candidate_normalized_ranks,
                     predicted_index, last_actual_normalized, ticket_count,
                     index_weight=0.0, coverage_weight=1.0, maximum=45, coverage=None):
    """Select a greedy ranking of tickets using marginal EXACT uniform coverage.

    score = sigmoid(logP(ticket)+log(C(N,5))) + index_weight*index_bonus
            + coverage_weight*newly_covered_outcomes/(1+5*(N-5)).

    The probability ratio produces a bounded neural ranking preference. It does
    not make the combined score a probability. Marginal selection scores and
    component arrays returned here correspond to the returned selected order.
    """
    values = _candidates(candidates, maximum)
    count = len(values)
    if isinstance(ticket_count, (bool, np.bool_)) or not isinstance(ticket_count, (int, np.integer)) or not 1 <= ticket_count <= count:
        raise ValueError("ticket_count must be an integer in 1..len(candidates).")
    logp = np.asarray(model_logp, dtype=float)
    ranks = np.asarray(candidate_normalized_ranks, dtype=float)
    if (logp.shape != (count,) or not np.isfinite(logp).all() or np.any(logp > 1e-8)
            or ranks.shape != (count,)):
        raise ValueError("Require one finite log probability and normalized rank per candidate.")
    if not np.isfinite([index_weight, coverage_weight]).all() or min(index_weight, coverage_weight) < 0:
        raise ValueError("Selector weights must be finite and nonnegative.")
    bonus = index_compatibility(ranks, predicted_index, last_actual_normalized)
    preferences = expit(logp + math.log(math.comb(maximum, 5)))
    modular = preferences + index_weight * bonus
    if coverage is None:
        coverage = CoveragePool(values, maximum)
    elif coverage.maximum != maximum or not np.array_equal(coverage.candidates, values):
        raise ValueError("Coverage cache does not match these candidates and pool.")
    covered = np.zeros(coverage.total_outcomes, dtype=bool)
    selected = np.empty(ticket_count, dtype=int)
    selection_scores = np.empty(ticket_count, dtype=float)
    marginal = np.empty(ticket_count, dtype=int)
    if coverage_weight == 0:
        order = np.lexsort((ranks, -modular))[:ticket_count]
        for position, chosen in enumerate(order):
            newly = coverage.outcomes[chosen][~covered[coverage.outcomes[chosen]]]
            covered[newly] = True
            marginal[position] = len(newly)
        selected[:] = order
        selection_scores[:] = modular[order]
    else:
        gains = np.full(count, coverage.outcomes_per_ticket, dtype=np.int32)
        unavailable = np.zeros(count, dtype=bool)
        tie_order = np.argsort(ranks, kind="stable")
        scale = coverage_weight / coverage.outcomes_per_ticket
        for position in range(ticket_count):
            score = modular + scale * gains
            score[unavailable] = -np.inf
            chosen = int(tie_order[np.argmax(score[tie_order])])
            selected[position] = chosen
            selection_scores[position] = score[chosen]
            unavailable[chosen] = True
            outcomes = coverage.outcomes[chosen]
            newly = outcomes[~covered[outcomes]]
            marginal[position] = len(newly)
            covered[newly] = True
            if len(newly):
                starts = coverage.offsets[newly]
                lengths = coverage.offsets[newly + 1] - starts
                # Expand sparse column ranges with NumPy, without per-outcome loops.
                positions = (np.repeat(starts - np.cumsum(lengths) + lengths, lengths)
                             + np.arange(int(lengths.sum())))
                affected = coverage.inverted_candidates[positions]
                gains -= np.bincount(affected, minlength=count).astype(np.int32)
    covered_count = int(np.count_nonzero(covered))
    return {"selected_indices": selected, "selection_scores": selection_scores,
            "model_preferences": preferences[selected], "index_bonuses": bonus[selected],
            "marginal_new_outcomes": marginal, "covered_outcomes": covered_count,
            "uniform_future_coverage": covered_count / coverage.total_outcomes}
