"""Reproduce the next ranking for four score policies on one proposal pool."""

import numpy as np
import pandas as pd

from hybrid_model import uniform_proposals
from hybrid_selector import CoveragePool
from model import rank_combination
from number_ranges import maximum_on_date
from shared_data import FEATURES
from shared_direction import direction_probs
from shared_experiment import _known
from shared_network import inclusion_probabilities, log_partition
from weighted_selection import select_mass


def next_rankings(bundle, date, *, extra_inputs=None):
    """Rank the same unseen proposals by each policy without updating the model."""
    date = pd.Timestamp(date)
    draws = bundle["draws"]
    if pd.isna(date) or date.normalize() <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the latest known result.")
    maximum = maximum_on_date(date, bundle["schedule"])
    args = bundle["ranking_args"]
    features = bundle["history"].features(maximum)
    names = list(FEATURES)
    if extra_inputs:
        names.extend(extra_inputs)
        features = np.column_stack((features, *extra_inputs.values()))
    requested = getattr(bundle["model"], "feature_names", FEATURES)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate input names.")
    if requested != FEATURES and not any(k.startswith("extra_") for k in requested):
        features = features[:, [names.index(k) for k in requested]]
        names = list(requested)
    scores, gates, norms = bundle["model"].predict(features[None], np.array([maximum], dtype=int))
    tables, numbers, prediction = rank_scores(draws, date, maximum, args, features, names,
                                              scores, bundle["selected"]["policy"])
    return tables, numbers, prediction, gates[0], norms[0]


def rank_scores(draws, date, maximum, args, features, names, scores, selected):
    """Rank multiple frozen forecasts on a single shared pool of unseen five-sets."""
    candidates, ranks = uniform_proposals(maximum, _known(draws), args["proposal_count"],
                                          seed=args["seed"] + len(draws) + 2_000_003)
    graph = CoveragePool(candidates, maximum)
    previous_maximum = int(draws.maximum.iloc[-1])
    previous_rank = rank_combination(draws.combination.iloc[-1], previous_maximum)
    tables = {}
    prediction = {"date": str(date.date()), "maximum": maximum, "ticket_count": args["tickets"],
                  "proposal_count": args["proposal_count"], "policy": selected}
    numbers = pd.DataFrame(features[:maximum], columns=names)
    numbers.insert(0, "number", np.arange(1, maximum + 1))
    for policy in scores:
        logits = scores[policy][0]
        z = log_partition(logits[None], maximum)[0]
        result = select_mass(graph, ranks, logits, z, args["tickets"])
        indices = result["selected_indices"]
        tables[policy] = pd.DataFrame({
            "position": np.arange(1, args["tickets"] + 1), "rank": ranks[indices],
            "combination": [",".join(map(str, row)) for row in candidates[indices]],
            "marginal_new_outcomes": result["marginal_new_outcomes"],
            "marginal_probability": result["marginal_probability"],
            "date": prediction["date"], "maximum": maximum})
        direction = direction_probs(logits, maximum, previous_rank, previous_maximum)
        prediction[policy] = {
            "rank_one": tables[policy].combination.iloc[0],
            "covered_probability": result["covered_probability"],
            "uniform_future_coverage": result["uniform_future_coverage"],
            "covered_outcomes": result["covered_outcomes"],
            "direction": dict(zip(("down", "equal", "up"), direction))}
        numbers[f"{policy}_logit"] = logits[:maximum]
        numbers[f"{policy}_inclusion_probability"] = inclusion_probabilities(logits[None], maximum)[0, :maximum]
    return tables, numbers, prediction
