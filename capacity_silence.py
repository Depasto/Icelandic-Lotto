"""Fresh replication with per-feature validation and continuous gate shrinkage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from capacity_experiment import (gate_metrics, CRITERIA, SCENARIOS, WARMUP, make_study,
                                 summarize, verdicts)
from capacity_model import TicketGates, FEATURES
from model import load_draws


SCALE = 0.25
CUTOFF = math.log(2 * len(FEATURES) / 0.05)
MODES = ("off", "static", "dynamic")


def suppress(g):
    """Continuous signed shrinkage for effects below a fixed noise scale."""
    return g * g**2 / (g**2 + SCALE**2)


def select_modes(ctx, x, labels, seed):
    """Use only the last training quarter for selecting a mode per channel."""
    end = int(0.75 * len(ctx))
    values = []
    for width in (0, 6):
        model = TicketGates(width, seed).fit(ctx[:end], x[:end], labels[:end])
        gates = model.gates(ctx[end:])
        if width:
            gates = suppress(gates)
        scores = x[end:] * gates[:, None, :]
        logp = log_softmax(scores, axis=1)
        values.append((logp[np.arange(len(logp)), labels[end:]] + np.log(x.shape[1])).sum(axis=0))
    gains = np.stack(values)
    return np.where(gains.max(axis=0) >= CUTOFF, 1 + np.argmax(gains, axis=0), 0)


@dataclass
class FittedModes:
    modes: np.ndarray
    fixed: TicketGates
    dynamic: TicketGates

    def predict(self, context):
        fixed, raw = self.fixed.gates(context), self.dynamic.gates(context)
        selected = np.where(self.modes == 0, 0., np.where(self.modes == 1, fixed, suppress(raw)))
        return {"raw6": raw, "filtered6": selected}


def train_modes(ctx, x, labels, seed):
    """Keep the fitted scorers for later dates, with no future labels attached."""
    inputs = ctx[WARMUP:], x[WARMUP:], labels[WARMUP:]
    modes = select_modes(*inputs, seed)
    return FittedModes(modes, *(TicketGates(w, seed).fit(*inputs) for w in (0, 6)))


def fit_modes(ctx, x, labels, boundary, seed):
    model = train_modes(ctx[:boundary], x[:boundary], labels[:boundary], seed)
    return model.modes, model.predict(ctx[boundary:])


def _run(args):
    calendar, scenario, r, seed, boundary = args
    with threadpool_limits(limits=1):
        study = make_study(calendar, scenario, seed + r)
        modes, predictions = fit_modes(study.context, study.features, study.labels, boundary, 142 + r)
        mode_rows = [dict(scenario=scenario, replica=r, feature=f, mode=MODES[m])
                     for f, m in zip(FEATURES, modes)]
        scores, states = [], []
        for name, gates in predictions.items():
            score, rows = gate_metrics(study, boundary, gates, scenario, r, name,
                                       cutoff=math.log(2 / 0.05))
            scores.append(score)
            states.extend(rows)
    return scores, states, mode_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--seed", type=int, default=9400)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_capacity/filtered"))
    args = parser.parse_args()
    if args.replicas < 1:
        parser.error("Choose at least one replica.")
    calendar = load_draws(args.data)
    calendar = calendar[calendar.date <= "2026-09-05"].reset_index(drop=True)
    boundary = int((calendar.date < "2019-09-21").sum())
    args.output.mkdir(exist_ok=True, parents=True)
    tasks = [(calendar, s, r, args.seed, boundary) for r in range(args.replicas) for s in SCENARIOS]
    scores, gates, modes = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (values, details, decisions) in enumerate(pool.map(_run, tasks), 1):
            scores.extend(values)
            gates.extend(details)
            modes.extend(decisions)
            if i % len(SCENARIOS) == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    scores, gates, modes = pd.DataFrame(scores), pd.DataFrame(gates), pd.DataFrame(modes)
    means, states = summarize(scores, gates.copy())
    for name, frame in (("replicas", scores), ("gate_replicas", gates), ("summary", means),
                        ("states", states), ("modes", modes)):
        frame.to_csv(args.output / (name + ".csv"), index=False)
    report = dict(seed=args.seed, model_seed=142, choices=32, replicas=args.replicas, scale=SCALE,
                  train_end=boundary, test=len(calendar)-boundary, criteria=CRITERIA,
                  selection_log_cutoff=CUTOFF, test_log_cutoff=math.log(2 / 0.05),
                  verdicts=verdicts(means, states, models=("raw6", "filtered6")))
    (args.output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(means.pivot(index="scenario", columns="model", values="recovery").round(3))


if __name__ == "__main__":
    main()
