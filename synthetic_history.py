"""Chronological null and planted-signal controls for the shared number model."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale


@lru_cache(maxsize=8)
def _overlap_probabilities(maximum, effect):
    """Mass of K under P(next set) proportional to exp(effect * K)."""
    weights = np.array([math.comb(5, k) * math.comb(maximum - 5, 5 - k)
                        * math.exp(effect * k) for k in range(6)])
    return weights / weights.sum()


def synthetic_draws(count, planted, seed=423):
    """Generate legal sets without using real outcomes or future ranks.

    The pool schedule scales to each requested length. Dates encode order only.
    In the planted condition, the previous normalized index switches the sign
    of the log weight for each repeated member. A whole set can occur again.
    """
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    rng = np.random.default_rng(seed)
    boundaries = np.rint(np.array([854, 1591, 1742]) * count / 1809).astype(int)
    maxima = np.repeat([38, 40, 42, 45], np.diff(np.r_[0, boundaries, count]))
    combinations = []
    normalized = []
    for maximum in maxima:
        maximum = int(maximum)
        if not planted or not combinations:
            numbers = rng.choice(maximum, size=5, replace=False) + 1
        else:
            previous = combinations[-1]
            remaining = [n for n in range(1, maximum + 1) if n not in previous]
            effect = 1 if normalized[-1] < 0.5 else -1
            k = rng.choice(6, p=_overlap_probabilities(maximum, effect))
            numbers = np.r_[rng.choice(previous, size=k, replace=False),
                            rng.choice(remaining, size=5-k, replace=False)]
        combination = tuple(sorted(map(int, numbers)))
        combinations.append(combination)
        normalized.append(rank_combination(combination, maximum) / rank_scale(maximum))
    return pd.DataFrame({"date": pd.date_range("1992-01-04", periods=count, freq="D"),
                         "combination": combinations, "maximum": maxima,
                         "normalized_rank": normalized})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1809, 5000, 20000])
    parser.add_argument("--history-seed", type=int, default=423)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_shared/synthetic.json"))
    args = parser.parse_args(argv)
    from shared_model import evaluate_signal

    report = {
        "history_seed": args.history_seed, "model_seed": args.seed, "warmup": args.warmup,
        "threads": args.threads,
        "design": "One seeded history per condition and length. Pool boundaries rescaled "
                  "to each length, so runs are not nested prefixes or independent replications. "
                  "Dates label sequence positions only. Last 20% held out chronologically.",
        "null": "Independent uniform sets of five distinct numbers from the active pool.",
        "planted": "Every possible next set has weight exp(effect * K), where K counts members "
                   "shared with the preceding draw. Effect is +1 if the preceding own-pool normalized "
                   "rank is below 0.5, otherwise -1. The first draw is uniform.",
        "interpretation": "These controls check for recognition of one specified dependency. "
                          "They cannot establish a predictive signal in real draws.",
        "runs": [],
    }
    for length in args.lengths:
        boundary = int(0.8 * length)
        for condition in ("null", "planted"):
            print(f"{condition}  N={length}", flush=True)
            draws = synthetic_draws(length, condition == "planted", args.history_seed)
            scores = evaluate_signal(draws, boundary, length, warmup=args.warmup,
                                     threads=args.threads, seed=args.seed)
            report["runs"].append({
                "condition": condition, "length": length, "boundary": boundary,
                "test_rows": length - boundary,
                **{name: scores[name] for name in ("selected", "test", "challenger_test",
                                                   "validation", "train")},
            })
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False,
                                      default=lambda value: value.item()) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
