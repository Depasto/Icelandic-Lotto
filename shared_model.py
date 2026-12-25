"""Chronological selection of one rule for all numbers, with a uniform fallback."""

import math
import time

import numpy as np

from shared_data import build_features
from shared_network import SharedNumberNetwork, log_prob


CHECKPOINTS = (1, 3, 8, 20, 40)


def _fit(x, maxima, targets, warmup, end, iterations, threads, seed, deadline):
    rows = slice(warmup, end)
    model = SharedNumberNetwork(hidden=6, l2=0.003, seed=seed, threads=threads)
    remaining = 40 if deadline is None else min(40, deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("Time limit reached before fitting.")
    model.fit(x[rows], maxima[rows], targets[rows], max_iter=iterations,
              checkpoints=CHECKPOINTS, max_seconds=remaining)
    if model.timed_out_:
        raise TimeoutError("Fit time limit reached before the required checkpoints.")
    return model


def _measure(logp, uniform):
    gain = logp - uniform
    return {"draws": len(gain), "nll": float(-logp.mean()), "uniform_nll": float(-uniform.mean()),
            "gain": float(gain.mean()), "standard_error": float(gain.std(ddof=1) / math.sqrt(len(gain)))
            if len(gain) > 1 else 0.0}


def choose_checkpoint(folds):
    """Conservative screening rule. The standard error is a heuristic, not a significance test."""
    rows = []
    for iteration in CHECKPOINTS:
        gains = [fold[iteration] for fold in folds]
        all_gains = np.concatenate(gains)
        rows.append({"iteration": iteration, "fold_gains": [float(x.mean()) for x in gains],
                     "gain": float(all_gains.mean()),
                     "standard_error": float(all_gains.std(ddof=1) / math.sqrt(len(all_gains)))})
    best = max(rows, key=lambda row: row["gain"])
    use_network = min(best["fold_gains"]) > 0 and best["gain"] > best["standard_error"]
    choice = {"policy": "network" if use_network else "uniform", "challenger_iteration": best["iteration"],
              "deployed_iteration": best["iteration"] if use_network else 0}
    return choice, rows


def _validation(x, maxima, targets, uniform, boundary, warmup, threads, seed, deadline):
    boundaries = (boundary // 2, 3 * boundary // 4, boundary)
    gain_vectors, details = [], []
    for start, end in zip(boundaries, boundaries[1:]):
        net = _fit(x, maxima, targets, warmup, start, max(CHECKPOINTS), threads, seed, deadline)
        data = slice(start, end)
        gain, curve = {}, []
        for step in (0, *CHECKPOINTS):
            scores = net.logits(x[data], maxima[data], theta=net.snapshots_[step])
            logp = log_prob(scores, maxima[data], targets[data])
            gain[step] = logp - uniform[data]
            curve.append({"iteration": step, **_measure(logp, uniform[data])})
        gain_vectors.append(gain)
        details.append({"train_end_exclusive": start, "validation_end_exclusive": end,
                        "optimizer": net.details(), "curve": curve})
    choice, rows = choose_checkpoint(gain_vectors)
    return choice, {"folds": details, "checkpoints": rows,
                    "rule": "Best pooled mean log gain over uniform. Require positive gain in both "
                            "validation periods and pooled gain exceeding one empirical standard error. "
                            "This screening heuristic does not establish significance."}


def fit_and_evaluate(draws, boundary, stop, *, warmup=64, threads=1, seed=42, deadline=None):
    """Fit on development data and return a frozen challenger and held-out predictions."""
    if not 0 <= warmup < boundary // 2 or not boundary < stop <= len(draws) or boundary < 4:
        raise ValueError("Need two development folds after warmup and a nonempty test.")
    data = draws.iloc[:stop]
    x, _ = build_features(data)
    maxima = data.maximum.to_numpy(dtype=int)
    targets = np.asarray(list(data.combination), dtype=int)
    uniform = -np.log(np.array([math.comb(int(m), 5) for m in maxima], dtype=float))
    selected, validation = _validation(x, maxima, targets, uniform, boundary, warmup, threads, seed, deadline)
    net = _fit(x, maxima, targets, warmup, boundary, selected["challenger_iteration"], threads, seed, deadline)
    scores = net.logits(x, maxima)
    challenger = log_prob(scores, maxima, targets)
    deployed = challenger if selected["policy"] == "network" else uniform
    train, test = slice(warmup, boundary), slice(boundary, stop)
    report = {"selected": selected, "validation": validation, "optimizer": net.details(),
              "train": _measure(deployed[train], uniform[train]),
              "test": _measure(deployed[test], uniform[test]),
              "challenger_train": _measure(challenger[train], uniform[train]),
              "challenger_test": _measure(challenger[test], uniform[test]),
              "by_pool_note": "Network before fallback. The selected policy is reported in train and test.",
              "by_pool": {}}
    for maximum in np.unique(maxima[test]):
        entry = {}
        for name, part in (("train", train), ("test", test)):
            mask = maxima[part] == maximum
            if mask.any():
                entry[name] = _measure(challenger[part][mask], uniform[part][mask])
        report["by_pool"][str(maximum)] = entry
    return report, net, scores[test]


def evaluate_signal(draws, boundary, stop, *, warmup=64, threads=1, seed=42):
    """Same evaluation protocol for real histories and synthetic controls."""
    return fit_and_evaluate(draws, boundary, stop, warmup=warmup, threads=threads, seed=seed)[0]


def fit_final(draws, selected, *, warmup=64, threads=1, seed=42, deadline=None):
    """Refit at the frozen challenger iteration, preserving the validation decision."""
    x, history = build_features(draws)
    net = _fit(x, draws.maximum.to_numpy(dtype=int), np.asarray(list(draws.combination)),
               warmup, len(draws), selected["challenger_iteration"], threads, seed, deadline)
    return net, history
