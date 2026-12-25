"""Paired portfolio evaluation for feature removal and inversion."""

import numpy as np
import pandas as pd

from hybrid_model import check_deadline, uniform_proposals
from hybrid_selector import CoveragePool
from model import rank_combination, rank_scale
from shared_direction import direction_probs
from shared_experiment import _known
from shared_network import log_partition
from weighted_selection import select_mass


def compare_portfolios(draws, start, scores, args, deadline):
    """Evaluate every variant on the same eligible proposals at each date.

    Each score matrix contains one 45-number forecast per test draw in order.
    All selections and direction forecasts are fixed before scoring that draw.
    """
    check_deadline(deadline)
    if not scores:
        raise ValueError("At least one forecast is required.")
    scores = {name: np.asarray(values, dtype=float) for name, values in scores.items()}
    size = len(next(iter(scores.values())))
    if (start < 1 or size < 1 or start + size > len(draws)
            or any(values.shape != (size, 45) for values in scores.values())):
        raise ValueError("Expected matched forecasts with 45 columns and a preceding draw.")
    dates = draws.date.iloc[:start + size]
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Expected draws in strictly increasing date order.")

    known = _known(draws.iloc[:start])
    previous_maximum = int(draws.maximum.iloc[start - 1])
    previous_rank = rank_combination(draws.combination.iloc[start - 1], previous_maximum)
    rows = []
    for offset in range(size):
        check_deadline(deadline)
        index = start + offset
        maximum = int(draws.maximum.iloc[index])
        candidates, ranks = uniform_proposals(maximum, known, args.proposal_count,
                                              seed=args.seed + index + 2_000_003)
        graph = CoveragePool(candidates, maximum)
        results = {}
        reused = {}
        for name, values in scores.items():
            check_deadline(deadline)
            logits = values[offset]
            # Conditional variants use the original network on untouched dates.
            key = logits.tobytes()
            if key not in reused:
                z = log_partition(logits[None], maximum)[0]
                selection = select_mass(graph, ranks, logits, z, args.tickets)
                direction = direction_probs(logits, maximum, previous_rank, previous_maximum)
                reused[key] = selection, int(np.argmax(direction)) - 1, z
            results[name] = reused[key]

        actual = draws.combination.iloc[index]
        actual_rank = rank_combination(actual, maximum)
        actual_direction = np.sign(actual_rank * rank_scale(previous_maximum)
                                   - previous_rank * rank_scale(maximum))
        counts = np.isin(candidates, actual).sum(axis=1)
        for name, (selection, forecast, z) in results.items():
            positions = selection["selected_indices"]
            hits = counts[positions]
            logp = scores[name][offset, np.asarray(actual) - 1].sum() - z
            rows.append({"index": index, "date": str(dates.iloc[index].date()), "maximum": maximum,
                         "policy": name, "best_hits": int(hits.max()),
                         "best_position": int(np.argmax(hits)) + 1, "rank_one_hits": int(hits[0]),
                         "rank_one_combination_index": int(ranks[positions[0]]),
                         "covered_outcomes": selection["covered_outcomes"],
                         "uniform_future_coverage": selection["uniform_future_coverage"],
                         "covered_probability": selection["covered_probability"],
                         "direction_correct": bool(forecast == actual_direction),
                         "target_log_probability": float(logp),
                         **{f"exact_{k}": int(np.count_nonzero(hits == k)) for k in (3, 4, 5)}})
        known.append(actual)
        previous_rank, previous_maximum = actual_rank, maximum
    check_deadline(deadline)
    return pd.DataFrame(rows)
