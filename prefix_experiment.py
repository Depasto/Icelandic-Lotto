"""Reproduce the two existing lists and improve coverage at short cutoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compact_experiment import COMPACT
from gated_model import fit_gated
from hybrid_model import check_deadline, fingerprint, split_plan, write_json
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from prefix_selection import rerank
from shared_data import FEATURES, build_features
from shared_experiment import _known, _portfolios


INPUTS = [FEATURES.index(name) for name in COMPACT]


def cutoffs(count):
    return tuple(sorted({k for k in (1, 10, 50, 100, count) if k <= min(count, 100)}))


def ranked_lists(known, index, maximum, previous, scores, args):
    candidates, ranks, selections = _portfolios(known, index, maximum, previous, scores, args)
    prefixes = cutoffs(args.tickets)
    lists = {}
    for key, name in (("uniform", "uniform"), ("network", "compact")):
        result = selections[key]
        selected = result["selected_indices"]
        tickets = candidates[selected]
        order, before, after = rerank(tickets, maximum, prefixes)
        for policy, positions, counts in ((name, np.arange(len(order)), before), (name + "_new", order, after)):
            coverage = dict(zip(prefixes, counts))
            if len(order) > 100:
                # The full set of tickets does not change, so its original
                # exact 4+ coverage still applies. Skip costly full 3+ counts.
                coverage[len(order)] = (np.nan, result["covered_outcomes"])
            lists[policy] = (tickets[positions], ranks[selected[positions]], positions + 1, coverage)
    return lists


def fit_compact(x, draws, args, deadline):
    return fit_gated(x[:len(draws)], draws.maximum.to_numpy(dtype=int),
                     np.asarray(list(draws.combination)), warmup=args.warmup, threads=1,
                     seed=args.seed, deadline=deadline, fixed_steps=1, feature_names=COMPACT)


def run_window(period, draws, start, args, deadline):
    with threadpool_limits(limits=1):
        x, _ = build_features(draws)
        x = x[:, :, INPUTS]
        model = fit_compact(x, draws.iloc[:start], args, deadline)
        scores = model.predict(x[start:], draws.maximum.iloc[start:].to_numpy(dtype=int))[0]["gated"]
        known = _known(draws.iloc[:start])
        rows = []
        for index, logits in enumerate(scores, start):
            check_deadline(deadline)
            maximum = int(draws.maximum.iloc[index])
            total = math.comb(maximum, 5)
            lists = ranked_lists(known, index, maximum, draws.iloc[index - 1], logits, args)
            # Only score after both orderings of both lists have been fixed.
            actual = draws.combination.iloc[index]
            for name, (tickets, ranks, positions, coverage) in lists.items():
                hits = np.isin(tickets, actual).sum(axis=1)
                best = np.maximum.accumulate(hits)
                for k, (cover3, cover4) in coverage.items():
                    rows.append(dict(period=period, index=index, date=str(draws.date.iloc[index].date()),
                                     maximum=maximum, policy=name, k=k, best_hits=int(best[k - 1]),
                                     best_position=int(hits[:k].argmax()) + 1, rank_one=int(ranks[0]),
                                     old_members=int((positions[:k] <= k).sum()),
                                     exact_3=int((hits[:k] == 3).sum()), exact_4=int((hits[:k] == 4).sum()),
                                     exact_5=int((hits[:k] == 5).sum()),
                                     covered3=cover3, covered4=int(cover4),
                                     expected3=cover3 / total, expected4=cover4 / total))
            known.append(actual)
        print(f"{period} gotowe, {len(scores)} losowań.", flush=True)
        return pd.DataFrame(rows)


def summarize(frame):
    parts = []
    for period, group in [*frame.groupby("period", sort=False),
                          ("test45", frame[frame.period.eq("test") & frame.maximum.eq(45)]),
                          ("all", frame)]:
        for (policy, k), sub in group.groupby(["policy", "k"]):
            row = dict(period=period, policy=policy, k=k, samples=len(sub),
                       expected3=sub.expected3.sum(min_count=1), expected4=sub.expected4.sum())
            for threshold in (3, 4, 5):
                row[f"hit{threshold}"] = int((sub.best_hits >= threshold).sum())
            parts.append(row)
    return pd.DataFrame(parts)


def next_rankings(bundle, date):
    date = pd.Timestamp(date).normalize()
    draws = bundle["draws"]
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the last draw.")
    maximum = maximum_on_date(date, bundle["schedule"])
    args = argparse.Namespace(**bundle["ranking_args"])
    x = bundle["history"].features(maximum)[:, INPUTS]
    logits = bundle["model"].predict(x[None], np.array([maximum]))[0]["gated"][0]
    lists = ranked_lists(_known(draws), len(draws), maximum, draws.iloc[-1], logits, args)
    tables, counts = {}, []
    for name, (tickets, ranks, old_positions, coverage) in lists.items():
        tables[name] = pd.DataFrame({
            "position": np.arange(1, args.tickets + 1), "old_position": old_positions,
            "combination": [",".join(map(str, ticket)) for ticket in tickets],
            "rank": ranks, "date": str(date.date()), "maximum": maximum})
        for k, (count3, count4) in coverage.items():
            total = math.comb(maximum, 5)
            counts.append(dict(policy=name, k=k, covered3=count3, covered4=count4,
                               probability3=count3 / total, probability4=count4 / total))
    return tables, pd.DataFrame(counts)


def save_lists(tables, directory):
    """Provide ready-to-use short lists and a reversible full ranking."""
    for key in ("uniform", "compact"):
        table = tables[key + "_new"]
        table.to_csv(directory / f"{key}_ranking.csv", index=False)
        for k in (10, 50, 100):
            if k <= len(table):
                table.iloc[:k].to_csv(directory / f"{key}_top{k}.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/set_prefix"))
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
        parser.error("Check ticket count, proposals, seed and time limit.")
    start = time.monotonic()
    deadline = start + args.max_total_seconds
    schedule = load_schedule(args.ranges)
    draws = load_draws(args.data, schedule=schedule)
    boundary, stop, windows = split_plan(draws, args)
    date = (pd.Timestamp(args.next_date).normalize() if args.next_date else
            draws.date.iloc[-1] + pd.Timedelta(days=7))
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        parser.error("Prediction date must follow the latest known result.")
    maximum_on_date(date, schedule)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "incomplete", "data_sha256": fingerprint(draws), "records": len(draws),
              "test_data_sha256": fingerprint(draws.iloc[boundary:stop]), "tickets": args.tickets,
              "date": str(date.date()), "last_date": str(draws.date.iloc[-1].date()), "settings": vars(args),
              "selected": "uniform_new", "compact_selected": "compact_new",
              "rule": "Keep the original ordering unless exact uniform coverage at every monitored "
                      "prefix is at least as high for both 3+ and 4+. No outcome-dependent selection."}
    write_json(out / "report.json", report)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_window, period, draws.iloc[:end], first, args, deadline)
                   for period, (first, end) in zip(("validation1", "validation2", "test"),
                                                   [*windows, (boundary, stop)])]
        frame = pd.concat([f.result() for f in futures], ignore_index=True)
    summary = summarize(frame)
    frame.to_csv(out / "comparisons.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    with threadpool_limits(limits=1):
        x, history = build_features(draws)
        model = fit_compact(x[:, :, INPUTS], draws, args, deadline)
        bundle = {"model": model, "draws": draws, "history": history, "schedule": schedule,
                  "ranking_args": dict(tickets=args.tickets, proposal_count=args.proposal_count, seed=args.seed)}
        tables, counts = next_rankings(bundle, date)
        counts.to_csv(out / "forecast_coverage.csv", index=False)
        joblib.dump(bundle, out / "model.joblib")
        save_lists(tables, out)
        from prefix_export import save_prefix_excel
        save_prefix_excel(tables, report, summary, out / "ranking.xlsx")
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic() - start)
    write_json(out / "report.json", report)
    print(summary[summary.period == "test"].to_string(index=False))
    return report


if __name__ == "__main__":
    main()
