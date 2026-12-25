"""Fit the estimated-index feature and compare it with a width-matched control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from feature_inversion import feature_effects
from gated_model import fit_gated
from gated_ranking import next_rankings
from hybrid_model import fingerprint, split_plan, write_json
from inversion_portfolio import compare_portfolios
from model import load_draws
from number_ranges import load_schedule, maximum_on_date
from rank_interval import rank_interval_features
from shared_data import build_features


def interval_rankings(bundle, date):
    maximum = maximum_on_date(pd.Timestamp(date), bundle["schedule"])
    features, intervals = rank_interval_features(bundle["draws"], next_maximum=maximum)
    forecast = next_rankings(bundle, date, extra_inputs={"interval_lift": features[-1, :, 0]})
    return forecast, intervals.iloc[-1].to_dict()


def _fit(x, maxima, targets, args, deadline):
    return fit_gated(x, maxima, targets, warmup=args.warmup, threads=1,
                     seed=args.seed, deadline=deadline, fixed_steps=1)


def run_window(task):
    period, draws, start, args, deadline = task
    with threadpool_limits(limits=1):
        x, _ = build_features(draws)
        extra, details = rank_interval_features(draws)
        maxima = draws.maximum.to_numpy(dtype=int)
        targets = np.asarray(list(draws.combination), dtype=int)
        scores = {}
        for key, feature in (("interval", extra), ("interval_control", np.zeros_like(extra))):
            inputs = np.concatenate((x, feature), axis=2)
            model = _fit(inputs[:start], maxima[:start], targets[:start], args, deadline)
            values, gates, _ = model.predict(inputs[start:], maxima[start:])
            scores[key] = values["gated"]
            if key == "interval":
                actual_gates = gates[:, -1]
                # Direct contribution with the same weights and peer gates.
                # Refitting without the column is the separate interval_control.
                _, effects = feature_effects(model.network, inputs[start:], maxima[start:],
                                             model.reference)
                scores["interval_gate_off"] = values["gated"] - actual_gates[:, None] * effects[:, -1]
        frame = compare_portfolios(draws, start, scores, args, deadline)
        frame["period"] = period
        frame["previous_direction"] = np.sign(draws.normalized_rank.diff().shift().to_numpy()[
            frame["index"].to_numpy()]).astype(int)
        table = details.iloc[start:].copy()
        table["date"] = draws.date.iloc[start:].dt.strftime("%Y-%m-%d").to_numpy()
        table["period"] = period
        table["gate"] = actual_gates
        table["actual_rank"] = draws["rank"].iloc[start:].to_numpy()
        table["inside"] = table.actual_rank.between(table.lower_rank, table.upper_rank)
        table["brier_gain"] = ((table.inside - table.uniform_mass) ** 2
                               - (table.inside - table.predicted_mass) ** 2)
        print(period, int(table.inside.sum()), len(table), flush=True)
        return frame, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_direction"))
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    opts = parser.parse_args(argv)
    out = opts.output
    # Share all data, dates and proposal settings with direction_check.
    original = json.loads((out / "report.json").read_text())
    args = argparse.Namespace(**original["settings"])
    schedule = load_schedule(Path(args.ranges))
    draws = load_draws(Path(args.data), schedule=schedule)
    boundary, stop, windows = split_plan(draws, args)
    if fingerprint(draws.iloc[boundary:stop]) != original["test_data_sha256"]:
        raise ValueError("Draws changed. Repeat direction_check.py on this history first.")
    windows.append((boundary, stop))
    deadline = time.monotonic() + args.max_total_seconds
    tasks = [(period, draws.iloc[:end], start, args, deadline)
             for period, (start, end) in zip(("validation1", "validation2", "test"), windows)]
    if opts.workers == 1:
        runs = list(map(run_window, tasks))
    else:
        with ProcessPoolExecutor(max_workers=opts.workers) as pool:
            runs = list(pool.map(run_window, tasks))
    results, details = (pd.concat(items, ignore_index=True) for items in zip(*runs))
    results.to_csv(out / "interval_comparison.csv", index=False)
    details.to_csv(out / "intervals.csv", index=False)
    with threadpool_limits(limits=1):
        x, history = build_features(draws)
        extra, _ = rank_interval_features(draws)
        model = _fit(np.concatenate((x, extra), axis=2), draws.maximum.to_numpy(dtype=int),
                     np.asarray(list(draws.combination)), args, deadline)
        ranking = dict(seed=args.seed, tickets=args.tickets, proposal_count=args.proposal_count)
        bundle = {"model": model, "draws": draws, "history": history, "schedule": schedule,
                  "ranking_args": ranking, "selected": {"policy": "gated"}}
        date = draws.date.iloc[-1] + pd.Timedelta(days=7)
        forecast, interval = interval_rankings(bundle, date)
        tables, numbers, prediction, gates, _ = forecast
        tables["gated"].to_csv(out / "interval_ranking.csv", index=False)
        numbers.to_csv(out / "interval_numbers.csv", index=False)
        joblib.dump(bundle, out / "interval_model.joblib")
        for key in ("index", "maximum", "lower_rank", "upper_rank"):
            interval[key] = int(interval[key])
        write_json(out / "interval_report.json", {
            "status": "complete", "data_sha256": fingerprint(draws), "last_date": str(draws.date.iloc[-1].date()),
            "next_date": str(date.date()), "next_interval": interval, "gate": gates[-1],
            "ranking": prediction["gated"], "note": "Experimental only. The main ranking is unchanged."})


if __name__ == "__main__":
    main()
