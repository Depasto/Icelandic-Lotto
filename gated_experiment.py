"""Fit, assess and save conditional feature gates without modifying existing rankings."""

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gated_export import save_gated_excel
from gated_model import CONTEXT, CONTROLS, fit_gated
from gated_ranking import next_rankings
from gated_summary import gate_trace, next_gate_table, summarize_gates
from hybrid_model import check_deadline, fingerprint, split_plan, write_json
from inversion_portfolio import compare_portfolios
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from shared_data import FEATURES, build_features
from shared_experiment import _summary
from shared_model import _measure
from shared_network import log_prob


def choose_policy(folds):
    """Only promote gating if validation indicates value over every control."""
    comparisons = {}
    for mode in CONTROLS:
        diffs = [fold["gated"] - fold[mode] for fold in folds]
        gains = np.concatenate(diffs)
        se = gains.std(ddof=1) / np.sqrt(len(gains))
        means = [float(g.mean()) for g in diffs]
        comparisons[mode] = {"fold_gains": means, "mean_gain": float(gains.mean()),
                             "standard_error": float(se),
                             "passed": bool(min(means) > 0 and gains.mean() > se)}
    return {"policy": "gated" if all(c["passed"] for c in comparisons.values()) else "uniform",
            "comparisons": comparisons,
            "rule": "Require positive mean log gain in both validation periods and pooled gain "
                    "above one empirical standard error versus each control. Exploratory screen only."}


def evaluate(draws, windows, boundary, stop, config):
    """For each period freeze the network, reference and both gate layers before scoring."""
    data = draws.iloc[:stop]
    x, _ = build_features(data)
    maxima = data.maximum.to_numpy(dtype=int)
    targets = np.asarray(list(data.combination), dtype=int)
    summaries, traces, periods, validation = [], [], {}, []
    for period, (start, end) in zip(("validation1", "validation2", "test"),
                                    [*windows, (boundary, stop)], strict=True):
        if period == "test":
            selected = choose_policy(validation)
        model = fit_gated(x[:start], maxima[:start], targets[:start], **config)
        rows = slice(start, end)
        scores, gates, norms = model.predict(x[rows], maxima[rows])
        indices = np.arange(start, end)
        summaries.append(summarize_gates(draws, indices, gates, norms, period))
        traces.append(gate_trace(draws, indices, gates, norms, period))
        logp = {k: log_prob(s, maxima[rows], targets[rows]) for k, s in scores.items()}
        periods[period] = {"start": start, "stop": end, "first_date": str(data.date.iloc[start].date()),
                           "last_date": str(data.date.iloc[end - 1].date()), "training": model.details,
                           "log_scores": {k: _measure(v, logp["uniform"]) for k, v in logp.items()}}
        if period != "test":
            validation.append(logp)
    metrics = {"selected": selected, "periods": periods}
    return metrics, model, scores, pd.concat(summaries, ignore_index=True), pd.concat(traces, ignore_index=True)


def summarize_rankings(table):
    portfolios = {}
    for name, group in table.groupby("policy"):
        portfolios[name] = {**_summary(group), "by_pool": {
            str(pool): _summary(rows) for pool, rows in group.groupby("maximum")}}
    hits = table.pivot(index="index", columns="policy", values="best_hits") >= 4
    paired = {k: {"both": int((hits.gated & hits[k]).sum()),
                  "gated_only": int((hits.gated & ~hits[k]).sum()),
                  "control_only": int((~hits.gated & hits[k]).sum()),
                  "neither": int((~hits.gated & ~hits[k]).sum())} for k in CONTROLS}
    return portfolios, paired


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
    config = dict(threads=args.threads, seed=args.seed, warmup=args.warmup, deadline=deadline)
    ranking_args = dict(tickets=args.tickets, proposal_count=args.proposal_count, seed=args.seed)
    report = {"records": len(draws), "last_date": str(draws.date.iloc[-1].date()),
              "test_data_sha256": fingerprint(draws.iloc[boundary:stop]), "data_sha256": fingerprint(draws),
              "status": "incomplete", "ranking_args": ranking_args, "threads": args.threads,
              "evaluation": "Repeatedly inspected historical period. No deployment change in set_shared."}
    write_json(out / "report.json", report)
    metrics, evaluation, scores, summary, trace = evaluate(draws, windows, boundary, stop, config)
    report.update(metrics)
    write_json(out / "report.json", report)
    trace.to_csv(out / "gate_trace.csv", index=False)
    summary.to_csv(out / "gate_summary.csv", index=False)
    policy = metrics["selected"]["policy"]
    print(f"Walidacja wybrała {policy}. Porównuję cztery listy na {stop - boundary} datach.", flush=True)
    frame = compare_portfolios(draws, boundary, scores, args, deadline)
    report["portfolios"], report["paired_4plus"] = summarize_rankings(frame)
    frame.to_csv(out / "comparison.csv", index=False)
    x, history = build_features(draws)
    model = fit_gated(x, draws.maximum.to_numpy(dtype=int), np.asarray(list(draws.combination)),
                      frozen_iterations=evaluation.details["base_iterations"], **config)
    bundle = {"model": model, "history": history, "draws": draws, "schedule": schedule,
              "ranking_args": ranking_args, "selected": metrics["selected"], "features": FEATURES}
    tables, numbers, prediction, gates, norms = next_rankings(bundle, date)
    report.update(next_prediction=prediction, final_training=model.details)
    upcoming = next_gate_table(gates, norms)
    upcoming.to_csv(out / "next_gates.csv", index=False)
    for name, variant in (("evaluation", evaluation), ("final", model)):
        weights = pd.DataFrame(variant.weights, index=FEATURES, columns=CONTEXT)
        weights["static_bias"] = variant.static_weights[:, 0]
        weights.to_csv(out / f"{name}_weights.csv", index_label="feature")
    joblib.dump(evaluation, out / "evaluation_model.joblib")
    joblib.dump(bundle, out / "model.joblib")
    numbers.to_csv(out / "number_scores.csv", index=False)
    for key, table in tables.items():
        table.to_csv(out / f"{key}_ranking.csv", index=False)
    save_gated_excel(tables, report, summary, upcoming, out / "next_ranking.xlsx")
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic() - start)
    write_json(out / "report.json", report)
    for key, row in report["portfolios"].items():
        print(f"{key} 4+ {row['at_least_4_count']}/{row['samples']}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_gated"))
    parser.add_argument("--test-start-date", default="2019-09-21")
    parser.add_argument("--test-end-date", default="2026-09-05")
    parser.add_argument("--next-date")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tickets", type=int, default=1000)
    parser.add_argument("--proposal-count", type=int, default=4096)
    parser.add_argument("--max-total-seconds", type=int, default=300)
    args = parser.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.seed < 0 or min(args.threads, args.max_total_seconds) < 1:
        parser.error("Invalid sizes, time budget or seed.")
    with threadpool_limits(limits=args.threads):
        return run(args)


if __name__ == "__main__":
    main()
