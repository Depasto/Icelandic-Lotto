"""Rank distinct tickets and evaluate their joint coverage of one future draw.

Each list is selected without its answer. Random references use the same
ticket count, pool size, and exclusion of historically observed combinations.
"""

import math
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import unrank_combination
from overlap_scoring import hits_to_points, uniform_hit_distribution
from set_data import CandidateHistory, candidate_features


DEFAULT_HIT_POINTS = (0, 1, 3, 20, 60, 100)


def _sizes(ticket_count, proposal_count):
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           for v in (ticket_count, proposal_count)) or not 1 <= ticket_count <= proposal_count:
        raise ValueError("Require integer 1 <= ticket_count <= proposal_count.")


def _select(estimator, records, prefix, query, ranks, maximum, ticket_count):
    features = candidate_features(ranks, maximum)
    scores = estimator.score(records, [prefix], np.asarray(query)[None, :], features[None, :, :])[0]
    if scores.shape != (len(ranks),) or not np.isfinite(scores).all():
        raise ValueError("Model must return a finite score for each proposal.")
    order = np.lexsort((ranks, -scores))[:ticket_count]
    return ranks[order], scores[order], features[order]


def rank_portfolio(estimator, featurizer, history, date, maximum, ticket_count=1000,
                   proposal_count=4096, seed=42):
    """Choose and rank K tickets from a larger, target-independent proposal pool."""
    _sizes(ticket_count, proposal_count)
    date = pd.Timestamp(date)
    if history.empty or pd.isna(date) or date <= pd.Timestamp(history.date.max()):
        raise ValueError("Forecast date must follow a nonempty history.")
    with threadpool_limits(limits=1):
        state = CandidateHistory(history)
        ranks = state.candidates(maximum, count=proposal_count, seed=seed + len(history))
        chosen, scores, _ = _select(estimator, featurizer.transform(history), len(history),
                                   featurizer.query(date, maximum, len(history)),
                                   ranks, maximum, ticket_count)
    return pd.DataFrame({
        "position": np.arange(1, ticket_count + 1), "rank": chosen,
        "combination": [",".join(map(str, unrank_combination(int(rank), maximum))) for rank in chosen],
        "model_score": scores, "maximum": maximum, "date": str(date.date()),
    })


def uniform_portfolio_probability(good, total, tickets):
    """Chance of at least one good ticket in a uniform sample without replacement."""
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           for v in (good, total, tickets)) or not (0 <= good <= total and 0 <= tickets <= total) or total < 1:
        raise ValueError("Invalid numbers of favorable, available or sampled tickets.")
    if good == 0 or tickets == 0:
        return 0.0
    if tickets > total - good:
        return 1.0
    denominators = total - np.arange(tickets, dtype=np.float64)
    return float(-np.expm1(np.log1p(-good / denominators).sum()))


def evaluate_portfolios(estimator, featurizer, draws, indices, ticket_count=1000,
                        proposal_count=4096, seed=42, hit_points=DEFAULT_HIT_POINTS,
                        deadline=None):
    """Evaluate best hit counts for whole K-ticket lists on chronological prefixes.

    This is distinct from the number of matches made by the ticket at rank one.
    The baseline is the exact conditional random expectation, not a noisy sample.
    A deadline raises TimeoutError between draws, rather than reporting a partial
    backtest as complete. No estimator fitting happens here.
    """
    _sizes(ticket_count, proposal_count)
    raw_indices = np.asarray(indices)
    if (raw_indices.ndim != 1 or not raw_indices.size or raw_indices.dtype.kind not in "iuf"
            or not np.isfinite(raw_indices).all() or np.any(raw_indices != np.rint(raw_indices))
            or np.any(raw_indices < 1) or np.any(raw_indices >= len(draws))):
        raise ValueError("Indices must identify targets with nonempty earlier history.")
    indices = raw_indices.astype(int)
    records = featurizer.transform(draws.iloc[:int(indices.max())])
    history = CandidateHistory()
    seen = set()
    cursor = 0
    rows = [None] * len(indices)
    combinations = list(draws.combination)
    pools = draws.maximum.to_numpy()
    with threadpool_limits(limits=1):
        for position in np.argsort(indices, kind="stable"):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Portfolio evaluation time budget reached; no complete report produced.")
            index = int(indices[position])
            while cursor < index:
                history.append(combinations[cursor], int(pools[cursor]))
                seen.add(tuple(combinations[cursor]))
                cursor += 1
            row = draws.iloc[index]
            maximum = int(row.maximum)
            ranks = history.candidates(maximum, count=proposal_count, seed=seed + index)
            chosen, _, features = _select(estimator, records, index,
                                         featurizer.query(row.date, maximum, index),
                                         ranks, maximum, ticket_count)
            # The target is consulted only after fixing the selected list.
            actual = tuple(row.combination)
            hits = (features[:, np.asarray(actual, dtype=int) - 1] > 0).sum(axis=1)
            best = int(hits.max())
            blocked = {c for c in seen if max(c) <= maximum}
            probabilities = uniform_hit_distribution(maximum, actual, excluded=blocked)
            available = math.comb(maximum, 5) - len(blocked)
            chance = {}
            for minimum, label in ((3, "at_least_3"), (4, "at_least_4"), (5, "exact5")):
                good = int(round(float(np.sum(probabilities[minimum:])) * available))
                chance[label] = uniform_portfolio_probability(good, available, ticket_count)
            rows[position] = {
                "index": index, "date": str(row.date.date()), "maximum": maximum,
                "best_hits": best, "rank_one_hits": int(hits[0]),
                "exact3_tickets": int(np.count_nonzero(hits == 3)),
                "exact4_tickets": int(np.count_nonzero(hits == 4)),
                "exact5_tickets": int(np.count_nonzero(hits == 5)),
                "best_overlap_points": float(hits_to_points(np.asarray([best]), hit_points)[0]),
                "rank_one_combination_index": int(chosen[0]),
                "random_at_least_3_probability": chance["at_least_3"],
                "random_at_least_4_probability": chance["at_least_4"],
                "random_exact5_probability": chance["exact5"],
            }
    per_draw = pd.DataFrame(rows)
    best = per_draw.best_hits.to_numpy()
    summary = {
        "samples": len(per_draw), "ticket_count": ticket_count, "proposal_count": proposal_count,
        "mean_best_overlap_points": float(per_draw.best_overlap_points.mean()),
        "mean_best_hits": float(best.mean()),
        "best_hit_histogram": {str(i): int(np.count_nonzero(best == i)) for i in range(6)},
        "at_least_3_count": int(np.count_nonzero(best >= 3)),
        "at_least_3_rate": float(np.mean(best >= 3)),
        "at_least_4_count": int(np.count_nonzero(best >= 4)),
        "at_least_4_rate": float(np.mean(best >= 4)),
        "exact5_count": int(np.count_nonzero(best == 5)),
        "exact5_rate": float(np.mean(best == 5)),
        "uniform_random_expected_counts": {
            name: float(per_draw[f"random_{name}_probability"].sum())
            for name in ("at_least_3", "at_least_4", "exact5")},
        "random_reference": "Exactly K distinct uniformly sampled history-excluded tickets per draw; analytical conditional expectation.",
        "score_interpretation": "Model ranking preferences, not calibrated draw probabilities.",
    }
    return {"summary": summary, "per_draw": per_draw}
