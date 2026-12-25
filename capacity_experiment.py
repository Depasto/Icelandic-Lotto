"""Chronological, conditional-choice calibration for additive and whole-set models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from threadpoolctl import threadpool_limits

from capacity_baselines import score_baselines, WARMUP
from capacity_model import TicketGates, ticket_features, context_before, FEATURES, CONTEXT
from model import load_draws
from shared_data import History

SCENARIOS = ("null", "pair", "triple", "memory", "switch", "weak", "real")
MODELS = ("compact", "number6", "number21", "static", "gate6", "gate21")
# A likelihood ratio boundary per experiment, with a union bound over six frozen models.
LOG_CUTOFF = math.log(len(MODELS) / 0.05)
CRITERIA = dict(recovery=0.80, active_sign=0.90, max_off_fraction=0.20)
AMPLITUDE = 0.9


@dataclass
class Study:
    draws: pd.DataFrame
    options: np.ndarray
    labels: np.ndarray
    context: np.ndarray
    features: np.ndarray
    oracle: np.ndarray | None


def hidden_rule(scenario, context):
    """Coefficients used by the simulator only. Neither states nor weights enter fit."""
    if scenario == "null":
        return np.zeros(4)
    if scenario in ("pair", "triple", "memory"):
        return AMPLITUDE * np.eye(4)[("pair", "triple", "memory").index(scenario)]
    if scenario not in ("switch", "weak"):
        raise ValueError("Unknown synthetic rule.")
    # Inactive central zone, linear ramp, saturated outer zone, both signs.
    u = context[[0, 3]]
    ramp = np.sign(u) * np.clip((np.abs(u) - 0.25) / 0.5, 0, 1)
    return np.r_[ramp, 0., 0.] * (AMPLITUDE if scenario == "switch" else 0.15)


def choices(rng, maximum, k, fixed=None):
    """Uniform distinct alternatives. For real data insert the observation at random."""
    if not 2 <= k <= min(256, math.comb(maximum, 5)):
        raise ValueError("Invalid choice count.")
    label = int(rng.integers(k)) if fixed is not None else None
    # Drawing all options again is cheap for the historical pools 38 to 45.
    # A set of tuples also handles unlikely collisions in smaller test pools.
    unique = set()
    if fixed is not None:
        unique.add(tuple(sorted(fixed)))
    rows = []
    while len(unique) < k:
        keys = rng.random((k - len(unique), maximum))
        options = np.sort(np.argpartition(keys, 4, axis=1)[:, :5], axis=1) + 1
        for row in map(tuple, options):
            if row not in unique:
                rows.append(row)
                unique.add(row)
    if fixed is not None:
        rows.insert(label, tuple(sorted(fixed)))
    return np.asarray(rows, dtype=np.int16), label


def make_study(calendar, scenario, seed, k=32):
    if scenario not in SCENARIOS or not len(calendar) or not calendar.date.is_monotonic_increasing or calendar.date.duplicated().any():
        raise ValueError("Choose a known scenario and a strictly increasing calendar.")
    # Separate streams keep alternatives matched between synthetic scenarios.
    options_rng, winner_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    n = len(calendar)
    options = np.empty((n, k, 5), dtype=np.int16)
    labels = np.empty(n, dtype=int)
    ctx = np.empty((n, len(CONTEXT)))
    features = np.empty((n, k, len(FEATURES)))
    oracle = None if scenario == "real" else np.empty((n, len(FEATURES)))
    history = History()
    results, ranks = [], []
    for t, row in enumerate(calendar.itertuples(index=False)):
        maximum = int(row.maximum)
        observed = row.combination if scenario == "real" else None
        options[t], label = choices(options_rng, maximum, k, observed)
        ctx[t] = context_before(history, t, maximum)
        features[t] = ticket_features(history, options[t], maximum)
        if oracle is not None:
            oracle[t] = hidden_rule(scenario, ctx[t])
            p = softmax(features[t] @ oracle[t])
            label = winner_rng.choice(k, p=p)
        labels[t] = label
        result = tuple(map(int, options[t, label]))
        history.observe(result, maximum)
        results.append(result)
        ranks.append(history.index)
    draws = calendar[["date", "maximum"]].reset_index(drop=True).copy()
    draws["combination"] = results
    draws["normalized_rank"] = ranks
    return Study(draws, options, labels, ctx, features, oracle)


def gate_metrics(study, boundary, gates, scenario, replica, name, cutoff=LOG_CUTOFF, logits=None):
    """Compare forecasts to realized winners and, in simulation, the exact rule."""
    x, y = study.features, study.labels
    test = slice(boundary, None)
    if logits is None:
        logits = np.einsum("tkf,tf->tk", x[test], gates)
    diagnostics = []
    k = x.shape[1]
    truth = None if study.oracle is None else study.oracle[test]
    if truth is not None:
        oracle_log = log_softmax(np.einsum("tkf,tf->tk", x[test], truth), axis=1)
        p = np.exp(oracle_log)
        best_gain = float((p * (oracle_log + np.log(k))).sum(axis=1).mean())
    else:
        best_gain = np.nan
    logp = log_softmax(logits, axis=1)
    observed = logp[np.arange(len(y[test])), y[test]] + np.log(k)
    gain = np.nan if truth is None else (p * (logp + np.log(k))).sum(axis=1).mean()
    score = dict(scenario=scenario, replica=replica, model=name, n=len(observed),
                       oracle_gain=best_gain, expected_gain=gain,
                       observed_gain=observed.mean(), log_ratio=observed.sum(),
                       detected=observed.sum() >= cutoff)
    if truth is not None and gates is not None:
        peak = 0.15 if scenario == "weak" else AMPLITUDE
        for j, feature in enumerate(FEATURES):
            target, estimate = truth[:, j], gates[:, j]
            off = np.abs(target) < 1e-10
            full = np.abs(target) >= peak - 1e-10
            states = {"off": off, "fading": ~off & ~full,
                      "positive": full & (target > 0), "negative": full & (target < 0)}
            for state, mask in states.items():
                if mask.any():
                    a, b = target[mask], estimate[mask]
                    diagnostics.append(dict(scenario=scenario, replica=replica, model=name,
                        feature=feature, state=state, n=len(a), oracle_abs=np.abs(a).mean(),
                        mean_abs=np.abs(b).mean(), mae=np.abs(a-b).mean(),
                        sign_correct=np.nan if state == "off" else (a*b > 0).mean()))
    return score, diagnostics


def evaluate(study, boundary, seed, scenario, replica):
    if not WARMUP + 4 <= boundary < len(study.draws):
        raise ValueError("Incomplete train or test window.")
    train, test = slice(WARMUP, boundary), slice(boundary, None)
    ctx, x, y = study.context, study.features, study.labels
    predictions = score_baselines(study.draws, study.options, boundary, seed)
    diagnostics, training, weights = [], {}, {}
    for width, name in ((0, "static"), (6, "gate6"), (21, "gate21")):
        net = TicketGates(width, seed).fit(ctx[train], x[train], y[train])
        training[name] = dict(gate_iterations=net.iterations_, gate_converged=net.converged_)
        gates = net.gates(ctx[test])
        weights[name] = gates
    scores = []
    for name in MODELS:
        score, rows = gate_metrics(study, boundary, weights.get(name), scenario, replica, name,
                                   logits=predictions.get(name))
        score.update(training.get(name, {}))
        scores.append(score)
        diagnostics.extend(rows)
    return scores, diagnostics


def _run(args):
    calendar, scenario, replica, seed, k, boundary = args
    with threadpool_limits(limits=1):
        study = make_study(calendar, scenario, seed + replica, k)
        return evaluate(study, boundary, 42 + replica, scenario, replica)


def summarize(scores, gates):
    means = scores.groupby(["scenario", "model"], sort=False).agg(
        runs=("replica", "size"), detected=("detected", "sum"),
        oracle_gain=("oracle_gain", "mean"), expected_gain=("expected_gain", "mean"),
        observed_gain=("observed_gain", "mean"), sd_observed=("observed_gain", "std")).reset_index()
    means["recovery"] = means.expected_gain / means.oracle_gain.where(means.oracle_gain > 1e-10)
    # Pool diagnostics by number of held-out feature observations, not by replica.
    for field in ("oracle_abs", "mean_abs", "mae", "sign_correct"):
        gates[field] = gates[field] * gates.n
    groups = gates.groupby(["scenario", "model", "feature", "state"], sort=False)
    states = groups[["n", "oracle_abs", "mean_abs", "mae", "sign_correct"]].sum(min_count=1).reset_index()
    for field in ("oracle_abs", "mean_abs", "mae", "sign_correct"):
        states[field] = states[field] / states.n
    return means, states


def verdicts(means, states, models=("static", "gate6", "gate21")):
    results = {}
    for model in models:
        gains = means[means.model == model].set_index("scenario")
        focus = states[(states.model == model) & (states.scenario == "switch")
                       & states.feature.isin(FEATURES[:2])]
        full = focus[focus.state.isin(["positive", "negative"])]
        worst_sign = full.sign_correct.min()
        worst_off = focus[focus.state == "off"].mean_abs.max() / AMPLITUDE
        strong = gains.loc[["pair", "triple", "memory", "switch"], "recovery"]
        checks = dict(recovery=bool((strong >= CRITERIA["recovery"]).all()),
                      sign=bool(len(full) == 4 and worst_sign >= CRITERIA["active_sign"]),
                      off=bool(worst_off <= CRITERIA["max_off_fraction"]))
        results[model] = dict(min_recovery=float(strong.min()), min_active_sign=float(worst_sign),
                              max_off_fraction=float(worst_off), checks=checks, passed=all(checks.values()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_capacity"))
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--choices", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7100)
    args = parser.parse_args()
    if args.replicas < 1 or not 2 <= args.choices <= 256:
        parser.error("Choose positive replicas and 2 to 256 alternatives.")
    calendar = load_draws(args.data)
    calendar = calendar[calendar.date <= "2026-09-05"].reset_index(drop=True)
    boundary = int((calendar.date < "2019-09-21").sum())
    args.output.mkdir(exist_ok=True, parents=True)
    config = dict(seed=args.seed, model_seed=42, replicas=args.replicas, choices=args.choices,
                  warmup=WARMUP, train_end=boundary, test=len(calendar)-boundary,
                  test_from=str(calendar.date.iloc[boundary].date()), test_to=str(calendar.date.iloc[-1].date()),
                  scenarios=SCENARIOS, models=MODELS, criteria=CRITERIA, log_cutoff=LOG_CUTOFF,
                  design="Synthetic conditional choice among random sets. Real replicas use the same outcomes "
                         "with different distractors. Real results are exploratory and are not independent trials.")
    def save_report(status, **extra):
        (args.output / "report.json").write_text(json.dumps(
            dict(config, status=status, **extra), allow_nan=False, indent=2) + "\n", encoding="utf-8")
    save_report("running")
    tasks = [(calendar, s, r, args.seed, args.choices, boundary)
             for r in range(args.replicas) for s in SCENARIOS]
    scores, gates = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (values, details) in enumerate(pool.map(_run, tasks), 1):
            scores.extend(values)
            gates.extend(details)
            if i % len(SCENARIOS) == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    scores, gates = pd.DataFrame(scores), pd.DataFrame(gates)
    means, states = summarize(scores, gates.copy())
    for name, frame in (("replicas", scores), ("gate_replicas", gates), ("summary", means), ("states", states)):
        frame.to_csv(args.output / (name + ".csv"), index=False)
    save_report("complete", verdicts=verdicts(means, states))
    print(means.pivot(index="scenario", columns="model", values="recovery").round(3))


if __name__ == "__main__":
    main()
