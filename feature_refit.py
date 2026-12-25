"""Chronological leave-one-input-out fits of the shared network and its gates.

Each fit masks the same input in training, internal validation and prediction.
Positive full_minus_removed values favor keeping the input. All log differences
use natural logs per draw. Paired standard errors describe variation across dates
and do not adjust for temporal dependence or multiple comparisons.

These are input-column ablations. The legal pool and any information available
through other features or derived gate contexts remain available to each fit.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from feature_inversion import LABELS
from gated_model import fit_gated
from hybrid_model import check_deadline, split_plan
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule
from shared_data import FEATURES, build_features
from shared_network import log_prob


def _predictions(x, maxima, targets, start, end, config, removed=None):
    features = x[:end]
    if removed is not None:
        features = features.copy()
        features[:, :, FEATURES.index(removed)] = 0.0
    fitted = fit_gated(features[:start], maxima[:start], targets[:start],
                       fixed_steps=1, **config)
    scores, _, _ = fitted.predict(features[start:], maxima[start:end])
    return scores


def _comparison(full, removed, uniform):
    delta = full - removed
    return {
        "full_vs_uniform": float((full - uniform).mean()),
        "removed_vs_uniform": float((removed - uniform).mean()),
        "full_minus_removed": float(delta.mean()),
        "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else np.nan,
        "positive_dates": int((delta > 1e-12).sum()),
    }


def evaluate_refits(draws, windows, *, warmup=64, threads=1, seed=42, deadline=None):
    """Keep 11 inputs and identical initialization in all variants of each period."""
    data = draws.iloc[:windows[-1][1]]
    x, _ = build_features(data)
    maxima = data.maximum.to_numpy(dtype=int)
    targets = np.asarray(list(data.combination), dtype=int)
    config = dict(warmup=warmup, threads=threads, seed=seed, deadline=deadline)
    rows = []
    for period, (start, end) in zip(("validation1", "validation2", "test"), windows, strict=True):
        check_deadline(deadline)
        actual = targets[start:end]
        pools = maxima[start:end]
        scores = _predictions(x, maxima, targets, start, end, config)
        uniform = log_prob(scores["uniform"], pools, actual)
        full = {k: log_prob(scores[k], pools, actual) for k in ("gated", "network")}
        for feature in FEATURES:
            check_deadline(deadline)
            reduced = _predictions(x, maxima, targets, start, end, config, removed=feature)
            row = dict(period=period, feature=feature, label=LABELS[feature], samples=end - start)
            for name, baseline in full.items():
                removed = log_prob(reduced[name], pools, actual)
                stats = _comparison(baseline, removed, uniform)
                row.update({f"{name}_{key}": value for key, value in stats.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def run(args):
    deadline = time.monotonic() + args.max_total_seconds
    draws = load_draws(args.data, schedule=load_schedule(args.ranges))
    boundary, stop, windows = split_plan(draws, args)
    frame = evaluate_refits(draws, [*windows, (boundary, stop)], warmup=args.warmup,
                            seed=args.seed, threads=args.threads, deadline=deadline)
    check_deadline(deadline)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "refit.csv"
    frame.to_csv(path, index=False)
    print(f"Zapisano {len(frame)} porównań w {path}. Dodatnie full_minus_removed "
          "oznacza lepszą ocenę prawdziwych wyników po zachowaniu cechy.")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_direction"))
    parser.add_argument("--test-start-date", default="2019-09-21")
    parser.add_argument("--test-end-date", default="2026-09-05")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-total-seconds", type=int, default=300)
    args = parser.parse_args(argv)
    if min(args.threads, args.max_total_seconds, args.warmup) < 1 or args.seed < 0:
        parser.error("Provide positive thread count, warmup and time limit, and a nonnegative seed.")
    with threadpool_limits(limits=args.threads):
        return run(args)


if __name__ == "__main__":
    main()
