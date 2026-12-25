"""Reduced feature set and calibrated index forecasts on chronological data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from calibrated_interval import calibrated_interval_features
from direction_check import summarize
from gated_model import fit_gated
from gated_ranking import rank_scores
from hybrid_model import check_deadline, fingerprint, split_plan, write_json
from inversion_portfolio import compare_portfolios
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from rank_interval import rank_interval_features
from shared_data import FEATURES, build_features


REMOVED = ("frequency_residual", "previous_index", "previous_change")
COMPACT = tuple(k for k in FEATURES if k not in REMOVED)
METHODS = {
    "compact": COMPACT,
    "calibrated": COMPACT + ("calibrated_interval",),
    "empty": COMPACT + ("zero",),
    "raw": COMPACT + ("raw_interval",),
    "previous": FEATURES + ("raw_interval",),
}


def channels(draws, *, next_maximum=None):
    """Keep the original input order explicit across training and live reconstruction."""
    data, history = build_features(draws)
    if next_maximum is not None:
        data = np.concatenate((data, history.features(next_maximum)[None]))
    inputs = {k: data[:, :, i] for i, k in enumerate(FEATURES)}
    details = {}
    for key, transform in (("raw", rank_interval_features), ("calibrated", calibrated_interval_features)):
        signal, details[key] = transform(draws, next_maximum=next_maximum)
        inputs[key + "_interval"] = signal[:, :, 0]
    inputs["zero"] = np.zeros_like(inputs["exposure"])
    return inputs, details


def matrix(inputs, names, rows):
    return np.stack([inputs[k][rows] for k in names], axis=-1)


def fit_models(draws, inputs, args, deadline):
    maxima = draws.maximum.to_numpy(dtype=int)
    targets = np.asarray(list(draws.combination), dtype=int)
    return {key: fit_gated(matrix(inputs, names, slice(len(draws))), maxima, targets,
                           feature_names=names, warmup=args.warmup, threads=1,
                           seed=args.seed, deadline=deadline, fixed_steps=1)
            for key, names in METHODS.items()}


def predict(models, inputs, rows, maxima):
    scores, gates = {}, {}
    for key, model in models.items():
        features = matrix(inputs, model.feature_names, rows)
        predictions, gates[key], _ = model.predict(features, maxima)
        scores[key] = predictions["gated"]
    scores["uniform"] = np.zeros((len(maxima), 45))
    return scores, gates


def run_window(period, draws, start, args, deadline):
    with threadpool_limits(limits=1):
        inputs, details = channels(draws)
        models = fit_models(draws.iloc[:start], inputs, args, deadline)
        maxima = draws.maximum.to_numpy(dtype=int)[start:]
        scores, gates = predict(models, inputs, slice(start, None), maxima)
        results = compare_portfolios(draws, start, scores, args, deadline)
        results["period"] = period
        parts = []
        for key, history in details.items():
            part = history.iloc[start:].copy()
            part["period"] = period
            part["method"] = key
            part["date"] = draws.date.iloc[start:].dt.strftime("%Y-%m-%d").to_numpy()
            part["actual_rank"] = draws["rank"].iloc[start:].to_numpy()
            part["inside"] = part.actual_rank.between(part.lower_rank, part.upper_rank)
            part["gate"] = gates[key][:, -1]
            parts.append(part)
        return results, pd.concat(parts, ignore_index=True)


def choose(validation):
    """Only take two earlier periods. Test performance cannot change this choice."""
    if set(validation.period) != {"validation1", "validation2"}:
        raise ValueError("Both validation periods and no test rows are required.")
    metrics = validation.set_index(["period", "policy"])
    def wins(candidate, control):
        for period in ("validation1", "validation2"):
            a, b = metrics.loc[(period, candidate)], metrics.loc[(period, control)]
            if not (a.samples == b.samples and a.hit4 > b.hit4 and a.gain_vs_uniform > b.gain_vs_uniform):
                return False
        return True

    if all(wins("calibrated", key) for key in ("uniform", "compact", "empty", "raw")):
        return "calibrated"
    return "compact" if wins("compact", "uniform") else "uniform"


def summarize_intervals(details):
    rows = []
    for method, d in details.groupby("method"):
        groups = list(d.groupby("period", sort=False))
        groups.extend([("test45", d[(d.period == "test") & (d.maximum == 45)]), ("all", d)])
        for period, group in groups:
            if len(group):
                rows.append(dict(method=method, period=period, samples=len(group), hits=int(group.inside.sum()),
                                 coverage=group.inside.mean(), predicted_mass=group.predicted_mass.mean(),
                                 uniform_mass=group.uniform_mass.mean(),
                                 brier=((group.inside - group.predicted_mass) ** 2).mean()))
    return pd.DataFrame(rows)


def next_rankings(bundle, date):
    """Reconstruct the saved models' lists without fitting or taking a future answer."""
    draws = bundle["draws"]
    date = pd.Timestamp(date).normalize()
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the latest known result.")
    maximum = maximum_on_date(date, bundle["schedule"])
    inputs, details = channels(draws, next_maximum=maximum)
    scores, gates = predict(bundle["models"], inputs, slice(-1, None), np.array([maximum]))
    names = COMPACT + ("calibrated_interval", "raw_interval")
    tables, numbers, prediction = rank_scores(draws, date, maximum, bundle["ranking_args"],
                                              matrix(inputs, names, -1), names, scores, bundle["selected"])
    interval = details["calibrated"].iloc[-1].to_dict()
    for key in ("index", "maximum", "lower_rank", "upper_rank"):
        interval[key] = int(interval[key])
    return tables, numbers, prediction, interval, gates


def run(args):
    start = time.monotonic()
    deadline = start + args.max_total_seconds
    schedule = load_schedule(args.ranges)
    draws = load_draws(args.data, schedule=schedule)
    boundary, stop, windows = split_plan(draws, args)
    date = (pd.Timestamp(args.next_date).normalize() if args.next_date else
            draws.date.iloc[-1] + pd.Timedelta(days=7))
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the latest known result.")
    maximum_on_date(date, schedule)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "incomplete", "data_sha256": fingerprint(draws),
              "test_data_sha256": fingerprint(draws.iloc[boundary:stop]), "records": len(draws),
              "last_date": str(draws.date.iloc[-1].date()), "date": str(date.date()),
              "tickets": args.tickets, "proposal_count": args.proposal_count, "features": METHODS,
              "test_start": boundary, "stop_exclusive": stop, "validation_windows": windows,
              "settings": vars(args), "note": "The historical test has been inspected previously."}
    write_json(out / "report.json", report)
    periods = ("validation1", "validation2", "test")
    tasks = [(period, draws.iloc[:end], first, args, deadline)
             for period, (first, end) in zip(periods, [*windows, (boundary, stop)])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_window, *task) for task in tasks]
        first, second = [future.result() for future in futures[:2]]
        validation = summarize(pd.concat([first[0], second[0]], ignore_index=True))
        policy = choose(validation)
        report["selected"] = policy
        write_json(out / "report.json", report)
        print(f"Walidacja wybrała {policy}.", flush=True)
        test = futures[2].result()
    frame, daily = (pd.concat(items, ignore_index=True) for items in zip(first, second, test))
    summary = pd.concat([summarize(frame), summarize(frame.assign(period="all"))], ignore_index=True)
    intervals = summarize_intervals(daily)
    for name, data in (("comparison", frame), ("intervals", daily), ("summary", summary),
                       ("interval_scores", intervals)):
        data.to_csv(out / f"{name}.csv", index=False)
    with threadpool_limits(limits=1):
        inputs, _ = channels(draws)
        models = fit_models(draws, inputs, args, deadline)
        ranking_args = dict(tickets=args.tickets, proposal_count=args.proposal_count, seed=args.seed)
        bundle = {"models": models, "draws": draws, "schedule": schedule,
                  "ranking_args": ranking_args, "selected": policy}
        tables, numbers, prediction, interval, gates = next_rankings(bundle, date)
        report.update(next_interval=interval, next_prediction=prediction,
                      next_gates={key: dict(zip(models[key].feature_names, values[0]))
                                  for key, values in gates.items()})
        joblib.dump(bundle, out / "model.joblib")
        for key in {policy, "calibrated", "compact"}:
            tables[key].to_csv(out / f"{key}_ranking.csv", index=False)
        tables[policy].to_csv(out / f"ranking{args.tickets}.csv", index=False)
        numbers.to_csv(out / "number_scores.csv", index=False)
        from compact_export import save_compact_excel
        save_compact_excel(tables, report, summary, intervals, out / "ranking.xlsx")
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic() - start)
    write_json(out / "report.json", report)
    print(summary.pivot(index="policy", columns="period", values="hit4"))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_compact"))
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--test-start-date", default="2019-09-21")
    parser.add_argument("--test-end-date", default="2026-09-05")
    parser.add_argument("--next-date")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tickets", type=int, default=1000)
    parser.add_argument("--proposal-count", type=int, default=4096)
    parser.add_argument("--max-total-seconds", type=int, default=420)
    args = parser.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.seed < 0 or args.max_total_seconds < 1:
        parser.error("Check the number of tickets, proposals, seed and time budget.")
    return run(args)


if __name__ == "__main__":
    main()
