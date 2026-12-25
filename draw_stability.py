"""Exploratory change-point scan with a pool-aware Monte Carlo reference."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from model import load_draws


INDICATORS = ("sum", "odd_count", "adjacent_pairs", "overlap_with_previous")


def null_moments(maxima):
    """Exact mean and variance of each statistic for uniform five-subsets."""
    n = np.asarray(maxima, dtype=float)
    if np.any((n < 6) | (n > 45)) or np.any(np.diff(n) < 0):
        raise ValueError("This reference assumes nondecreasing pools of size 6 to 45.")
    odd = np.ceil(n / 2) / n
    member = 5 / n
    means = np.stack([5 * (n + 1) / 2, 5 * odd, 20 / n, 5 * member])
    # Odds and overlap have hypergeometric variance. With nondecreasing pools
    # all five members of the previous draw remain eligible at transitions.
    # For adjacent pairs, two links can share one endpoint or be disjoint.
    factor = 5 * (n - 5) / (n - 1)
    variances = np.stack([5 * (n - 5) * (n + 1) / 12,
                          factor * odd * (1 - odd),
                          20 * (n - 5) * (n - 4) / (n ** 2 * (n - 1)),
                          factor * member * (1 - member)])
    return means, variances


def sample_histories(rng, maxima, batch):
    """Floyd sampling, vectorized across histories and dates, shape [B,5,T]."""
    numbers = np.empty((batch, 5, len(maxima)), dtype=np.int16)
    bounds = np.r_[0, np.flatnonzero(np.diff(maxima)) + 1, len(maxima)]
    for start, stop in zip(bounds, bounds[1:]):
        n = int(maxima[start])
        for j in range(5):
            high = n - 4 + j
            proposed = rng.integers(1, high + 1, (batch, stop - start), dtype=np.int16)
            for k in range(j):
                proposed[proposed == numbers[:, k, start:stop]] = high
            numbers[:, j, start:stop] = proposed
    return numbers


def statistics(numbers):
    """Order-invariant counts. First draw has no previous overlap."""
    b, _, t = numbers.shape
    values = np.zeros((b, len(INDICATORS), t))
    values[:, 0] = numbers.sum(axis=1)
    values[:, 1] = (numbers % 2).sum(axis=1)
    for i in range(5):
        for j in range(i):
            values[:, 2] += np.abs(numbers[:, i] - numbers[:, j]) == 1
        for j in range(5):
            values[:, 3, 1:] += numbers[:, i, 1:] == numbers[:, j, :-1]
    values[:, 3, 0] = np.nan
    return values


def _p_value(observed, simulated):
    # Include the observed statistic and count numerical ties conservatively.
    return float((1 + np.count_nonzero(simulated >= observed - 1e-12)) / (len(simulated) + 1))


def _fixed_contrasts(numbers, values, split, side, maximum):
    """Compare equal same-pool windows, omitting cross-window overlaps."""
    b = len(numbers)
    stats, counts = [], []
    for start in (split - side, split):
        stop = start + side
        probe = values[:, :, start:stop].copy()
        probe[:, 3, 0] = np.nan
        stats.append(np.nanmean(probe, axis=2))
        indices = numbers[:, :, start:stop] - 1 + maximum * np.arange(b)[:, None, None]
        counts.append(np.bincount(indices.ravel(), minlength=b * maximum).reshape(b, maximum))
    _, variance = null_moments([maximum])
    sizes = np.array([side, side, side, side - 1])
    probes = (stats[1] - stats[0]) / np.sqrt(2 * variance[:, 0] / sizes)
    p = 5 / maximum
    member = (counts[1] - counts[0]) / np.sqrt(2 * side * p * (1 - p))
    return np.column_stack((probes, member)), stats, counts


def analyze(draws, *, repetitions=4999, seed=423, min_side=52, max_seconds=30):
    """Test a fixed set of indicators, sharing the simulated draws across all tests."""
    start = time.monotonic()
    n = len(draws)
    if (repetitions < 1 or min_side < 2 or n < 2 * min_side + 1
            or not draws.date.is_monotonic_increasing or draws.date.duplicated().any()):
        raise ValueError("Need ordered unique dates, positive simulations and two valid segments.")
    maxima = draws.maximum.to_numpy(dtype=int)
    numbers = np.asarray(list(draws.combination), dtype=np.int16).T[None]
    means, variance = null_moments(maxima)
    sigma = np.sqrt(variance)
    dates = draws.date.dt.strftime("%Y-%m-%d").to_numpy()
    # Zero-based split is the first draw in the second segment.
    splits = np.arange(min_side, n - min_side + 1)
    boundaries = np.flatnonzero(np.diff(maxima)) + 1
    boundary_positions = np.flatnonzero(np.isin(splits, boundaries))
    first = np.array([0, 0, 0, 1])[:, None]
    left = splits - first
    total = n - first
    scale = np.sqrt(left * (n - splits) / total)

    def scan(values):
        z = (values - means) / sigma
        z[:, 3, 0] = 0  # excluded from both the total and the left sample size
        cumulative = np.cumsum(z, axis=2)
        summed = cumulative[:, :, -1:]
        # Standardized difference between post- and pre-split means.
        contrast = (summed * (left / total) - cumulative[:, :, splits - 1]) / scale
        contrast[:, left < min_side] = 0
        return contrast, (summed / np.sqrt(total))[:, :, 0]

    observed = statistics(numbers)
    contrast, pooled = scan(observed)
    observed_abs = np.abs(contrast[0])
    fixed_date, side = "2009-02-14", 39
    match = np.flatnonzero(dates == fixed_date)
    split = int(match[0]) if len(match) else -1
    fixed = (side <= split <= n - side and
             np.all(maxima[split - side:split + side] == 40))
    fixed_report = None
    if fixed:
        local, stats, counts = _fixed_contrasts(numbers, observed, split, side, 40)
        local_maxima = np.empty(repetitions)
    rng = np.random.default_rng(seed)
    peaks = np.empty((repetitions, len(INDICATORS)))
    changes = np.zeros(repetitions)
    departures = np.empty(repetitions)
    for offset in range(0, repetitions, 64):
        if time.monotonic() - start > max_seconds:
            raise TimeoutError("Time limit reached. No partial Monte Carlo report generated.")
        batch = min(64, repetitions - offset)
        rows = slice(offset, offset + batch)
        samples = sample_histories(rng, maxima, batch)
        simulated = statistics(samples)
        if fixed:
            local_null, _, _ = _fixed_contrasts(samples, simulated, split, side, 40)
            local_maxima[rows] = np.abs(local_null).max(axis=1)
        differences, all_dates = scan(simulated)
        absolute = np.abs(differences)
        peaks[rows] = absolute.max(axis=2)
        departures[rows] = np.abs(all_dates).max(axis=1)
        if len(boundary_positions):
            changes[rows] = absolute[:, :, boundary_positions].max(axis=(1, 2))
    joint = peaks.max(axis=1)

    def peak(i, j):
        return {"indicator": INDICATORS[i], "first_date_after_split": dates[splits[j]],
                "before_count": int(left[i, j]), "after_count": int(n - splits[j]),
                "contrast": float(contrast[0, i, j])}

    i, j = np.unravel_index(observed_abs.argmax(), observed_abs.shape)
    primary = {**peak(i, j), "p": _p_value(observed_abs[i, j], joint),
               "split_dates": len(splits), "comparisons": int((left >= min_side).sum())}
    individual = {}
    for i, indicator in enumerate(INDICATORS):
        j = int(observed_abs[i].argmax())
        individual[indicator] = {
            **peak(i, j), "p_adjusted_over_dates": _p_value(observed_abs[i, j], peaks[:, i]),
            "p_adjusted_over_dates_and_indicators": _p_value(observed_abs[i, j], joint),
            "whole_period_standardized_sum": float(pooled[0, i]),
        }
    known = []
    for j in boundary_positions:
        i = int(observed_abs[:, j].argmax())
        known.append({**peak(i, j), "old_maximum": int(maxima[splits[j] - 1]),
                      "new_maximum": int(maxima[splits[j]]),
                      "p_adjusted_over_pool_changes_and_indicators": _p_value(observed_abs[i, j], changes)})
    if fixed:
        probes = {}
        for i, indicator in enumerate(INDICATORS):
            probes[indicator] = {"before_mean": float(stats[0][0, i]), "after_mean": float(stats[1][0, i]),
                                 "contrast": float(local[0, i])}
        for i in range(40):
            probes[f"number_{i+1}"] = {"before_count": int(counts[0][0, i]),
                                      "after_count": int(counts[1][0, i]),
                                      "contrast": float(local[0, 4+i])}
        fixed_report = {
            "first_date_after_split": fixed_date, "maximum": 40, "draws_per_side": side,
            "before": [dates[split-side], dates[split-1]], "after": [dates[split], dates[split+side-1]],
            "method": "Separate fixed-date test. Maximum absolute standardized difference "
                      "across the four indicators and 40 per-number inclusion counts. "
                      "Overlap uses 38 pairs within each window, without the transition pair.",
            "p": _p_value(np.abs(local[0]).max(), local_maxima),
            "max_absolute_contrast": float(np.abs(local[0]).max()), "statistics": probes,
        }
    by_pool = []
    for maximum in np.unique(maxima):
        mask = maxima == maximum
        table = {}
        for i, name in enumerate(INDICATORS):
            values = observed[0, i, mask]
            table[name] = {"samples": int(np.isfinite(values).sum()),
                           "mean": float(np.nanmean(values)) if np.isfinite(values).any() else None,
                           "expected": float(means[i, mask][0])}
        by_pool.append({"maximum": int(maximum), "count": int(mask.sum()),
                        "first_date": dates[mask][0], "last_date": dates[mask][-1], "indicators": table})
    return {
        "draws": n, "first_date": dates[0], "last_date": dates[-1],
        "repetitions": repetitions, "seed": seed, "minimum_per_side": min_side,
        "null": "Independent uniform five-subsets without replacement within each draw. "
                "Repeat the observed dates and their pool sizes. Complete sets may recur.",
        "method": "Each statistic uses the exact null mean and SD for that date. "
                  "Overlap uses the preceding observed draw and omits the first date. "
                  "Primary statistic is the largest absolute standardized difference of means "
                  "over eligible splits and four indicators. Positive contrasts mean later values "
                  "were higher after pool adjustment. Simulate all indicators and dates jointly. "
                  "Monte Carlo p = (1 + simulated maxima at least as large) / (1 + repetitions).",
        "primary_scan": primary, "indicators": individual, "by_pool": by_pool,
        "secondary_pool_changes": known, "secondary_fixed_2009_02_14": fixed_report,
        "secondary_whole_period": {"p": _p_value(np.abs(pooled[0]).max(), departures)},
        "limitations": "Secondary analyses have separate corrections, not one joint correction across "
                       "analyses. This exploratory scan can miss brief, subtle or distribution-preserving "
                       "changes, especially near the ends. Statistics alone cannot identify changes to "
                       "equipment, procedures or algorithms. Overlap concerns adjacent available records.",
        "elapsed_seconds": time.monotonic() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_stability/report.json"))
    parser.add_argument("--repetitions", type=int, default=4999)
    parser.add_argument("--seed", type=int, default=423)
    with threadpool_limits(limits=1):
        args = parser.parse_args(argv)
        report = analyze(load_draws(args.data), repetitions=args.repetitions, seed=args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["primary_scan"], report["secondary_pool_changes"], report["secondary_whole_period"])
    return report


if __name__ == "__main__":
    main()
