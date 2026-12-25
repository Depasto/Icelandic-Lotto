"""Chronological checks of previous movement, conditional exposure and extra inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from feature_extensions import EXTRA_NAMES, extra_features
from feature_inversion import feature_effects
from gated_model import fit_gated
from hybrid_model import fingerprint, split_plan, write_json
from inversion_portfolio import compare_portfolios
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule
from shared_data import FEATURES, build_features
from shared_network import log_prob


def movement_inputs(x, keep_sign):
    """Mask the signed change everywhere, including the gate context."""
    masked = x.copy()
    masked[:, :, FEATURES.index("previous_change")] = 0
    if not keep_sign:
        masked[:, :, FEATURES.index("previous_direction")] = 0
    return masked


def switches(original, off, movement):
    """Choose from already computed lists using only the two preceding results."""
    gated, network = original["gated"], original["network"]
    up = np.asarray(movement)[:, None] > 0
    down = np.asarray(movement)[:, None] < 0
    # A tie leaves all three policies on the gated prediction.
    return {"conditional": np.where(up, off, gated),
            "switch": np.where(up, network, gated),
            "mirror": np.where(down, network, gated)}


def policies(x, extras, pools, targets, start, config):
    """Use one fixed base training step as in the saved real-data experiment."""
    def fit(data):
        model = fit_gated(data[:start], pools[:start], targets[:start], fixed_steps=1, **config)
        values, gates, _ = model.predict(data[start:], pools[start:])
        return model, values, gates

    model, base, gates = fit(x)
    _, effects = feature_effects(model.network, x[start:], pools[start:], model.reference)
    j = FEATURES.index("exposure")
    off = base["gated"] - gates[:, j, None] * effects[:, j]
    movement = x[start:, 0, FEATURES.index("previous_direction")]
    scores = {k: base[k] for k in ("uniform", "network", "gated")}
    scores["off"] = off
    scores.update(switches(base, off, movement))
    for key, keep_sign in (("no_movement", False), ("sign_only", True)):
        scores[key] = fit(movement_inputs(x, keep_sign))[1]["gated"]
    # The initial scale depends on the number of input columns. A matched
    # zero-padded run isolates the additional information at equal width.
    for key, added in (("padded", np.zeros_like(extras)), ("augmented", extras)):
        scores[key] = fit(np.concatenate((x, added), axis=2))[1]["gated"]
    return scores, movement


def run_window(task):
    period, draws, start, args, deadline = task
    with threadpool_limits(limits=1):
        x, _ = build_features(draws)
        pools = draws.maximum.to_numpy(dtype=int)
        targets = np.asarray(list(draws.combination), dtype=int)
        config = dict(threads=1, warmup=args.warmup, seed=args.seed, deadline=deadline)
        scores, movement = policies(x, extra_features(draws), pools, targets, start, config)
        table = compare_portfolios(draws, start, scores, args, deadline)
        table["period"] = period
        table["previous_direction"] = movement[table["index"].to_numpy() - start].astype(int)
        for key, values in scores.items():
            np.testing.assert_allclose(table.loc[table.policy == key, "target_log_probability"],
                                       log_prob(values, pools[start:], targets[start:]), atol=1e-11)
        print(f"{period} gotowe, {len(movement)} dat.", flush=True)
        return table


def summarize(frame):
    rows = []
    groups = list(frame.groupby("period", sort=False))
    groups.append(("test45", frame[(frame.period == "test") & (frame.maximum == 45)]))
    for period, group in groups:
        uniform = group[group.policy == "uniform"].set_index("index").target_log_probability
        for policy, part in group.groupby("policy", sort=False):
            gain = part.set_index("index").target_log_probability - uniform
            rows.append(dict(period=period, policy=policy, samples=len(part),
                             hit3=int((part.best_hits >= 3).sum()), hit4=int((part.best_hits >= 4).sum()),
                             hit5=int((part.best_hits == 5).sum()),
                             direction_correct=int(part.direction_correct.sum()), gain_vs_uniform=gain.mean()))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_direction"))
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--test-start-date", default="2019-09-21")
    parser.add_argument("--test-end-date", default="2026-09-05")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tickets", type=int, default=1000)
    parser.add_argument("--proposal-count", type=int, default=4096)
    parser.add_argument("--max-total-seconds", type=int, default=480)
    args = parser.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.seed < 0 or args.max_total_seconds < 1:
        parser.error("Check the number of tickets, proposals, seed and time budget.")
    started = time.monotonic()
    draws = load_draws(args.data, schedule=load_schedule(args.ranges))
    boundary, stop, windows = split_plan(draws, args)
    windows.append((boundary, stop))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"status": "incomplete", "windows": windows, "extra_features": EXTRA_NAMES,
              "settings": vars(args), "test_data_sha256": fingerprint(draws.iloc[boundary:stop]),
              "note": "Exploratory. The split rules were proposed after seeing the test outcomes. "
                      "Fixed one-step base fits throughout to match set_gated on this history."}
    write_json(args.output / "report.json", report)
    tasks = [(period, draws.iloc[:end], start, args, started + args.max_total_seconds)
             for period, (start, end) in zip(("validation1", "validation2", "test"), windows)]
    if args.workers == 1:
        tables = list(map(run_window, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tables = list(pool.map(run_window, tasks))
    frame = pd.concat(tables, ignore_index=True)
    summary = summarize(frame)
    frame.to_csv(args.output / "comparison.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.pivot(index="policy", columns="period", values="hit4"))
    report.update(status="complete", elapsed_seconds=time.monotonic() - started)
    write_json(args.output / "report.json", report)
    return summary


if __name__ == "__main__":
    main()
