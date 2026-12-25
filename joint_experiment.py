"""Chronological 4+ portfolio comparison with full-set neural scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from capacity_experiment import make_study, WARMUP
from capacity_model import FEATURES, context_before
from capacity_silence import MODES, train_modes
from hybrid_model import check_deadline, fingerprint, split_plan, uniform_proposals, write_json
from hybrid_selector import CoveragePool
from model import load_draws
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from prefix_coverage import _colex
from prefix_experiment import INPUTS, cutoffs, fit_compact, summarize
from prefix_selection import rerank
from shared_data import build_features
from shared_experiment import _known
from shared_network import log_partition
from weighted_selection import select_distribution, select_mass


@dataclass
class Ranking:
    tickets: np.ndarray
    ranks: np.ndarray
    coverage: dict


def fit_bundle(train, args, deadline=None):
    """Use only the completed training prefix, including for the 32-choice task."""
    x, history = build_features(train)
    compact = fit_compact(x[:, :, INPUTS], train, args, deadline)
    study = make_study(train, "real", args.choice_seed)
    modes = train_modes(study.context, study.features, study.labels, args.model_seed)
    return dict(compact=compact, modes=modes, history=history, known=_known(train),
                index=len(train), last_date=train.date.iloc[-1], tickets=args.tickets,
                proposal_count=args.proposal_count, seed=args.seed)


def _ranked(pool, ranks, selection):
    indices = selection["selected_indices"]
    tickets = pool.candidates[indices]
    thresholds = cutoffs(len(indices))
    order, _, counts = rerank(tickets, pool.maximum, thresholds)
    coverage = dict(zip(thresholds, counts))
    if len(indices) > 100:
        coverage[len(indices)] = (np.nan, selection["covered_outcomes"])
    return Ranking(tickets[order], ranks[indices[order]], coverage)


def forecast(bundle, maximum):
    """Lock four lists before observing any part of the outcome."""
    from joint_distribution import outcome_probabilities

    history, index = bundle["history"], bundle["index"]
    n = bundle["tickets"]
    proposals, ranks = uniform_proposals(maximum, bundle["known"], bundle["proposal_count"],
                                         bundle["seed"] + index + 2_000_003)
    pool = CoveragePool(proposals, maximum)
    features = history.features(maximum)[:, INPUTS]
    logits = bundle["compact"].predict(features[None], np.array([maximum]))[0]["gated"][0]
    z = log_partition(logits[None], maximum)[0]
    lists = {
        "uniform": _ranked(pool, ranks, select_mass(pool, ranks, np.zeros(45), math.log(pool.total_outcomes), n)),
        "compact": _ranked(pool, ranks, select_mass(pool, ranks, logits, z, n)),
    }
    context = context_before(history, index, maximum)
    gates = {key: value[0] for key, value in bundle["modes"].predict(context[None]).items()}
    masses = {}
    for name, weights in gates.items():
        if not weights.any():
            lists[name] = lists["uniform"]
            continue
        mass = outcome_probabilities(history, maximum, weights)
        masses[name] = mass
        lists[name] = _ranked(pool, ranks, select_distribution(pool, ranks, mass, n))
    return lists, gates, (logits, z, masses)


def score(lists, distributions, actual, maximum, period, index, date):
    total = math.comb(maximum, 5)
    members = np.sort(np.asarray(actual, dtype=int)) - 1
    colex = int(_colex(members))
    logits, z, masses = distributions
    gains = {"compact": float(logits[members].sum() - z + math.log(total))}
    for policy, mass in masses.items():
        gains[policy] = math.log(total * mass[colex])
    rows = []
    baseline = lists["uniform"].ranks
    for name, ranking in lists.items():
        hits = np.isin(ranking.tickets, actual).sum(axis=1)
        for k, (cover3, cover4) in ranking.coverage.items():
            pos = int(hits[:k].argmax())
            rows.append(dict(period=period, index=index, date=str(date.date()), maximum=maximum,
                             policy=name, k=k, best_hits=int(hits[pos]), best_position=pos+1,
                             rank_one=int(ranking.ranks[0]), log_gain=gains.get(name, 0.),
                             same_order=np.array_equal(ranking.ranks[:k], baseline[:k]),
                             common=int(np.isin(ranking.ranks[:k], baseline[:k]).sum()),
                             exact_3=int((hits[:k] == 3).sum()), exact_4=int((hits[:k] == 4).sum()),
                             exact_5=int((hits[:k] == 5).sum()), covered3=cover3, covered4=cover4,
                             expected3=cover3 / total, expected4=cover4 / total))
    return rows


def _modes(bundle, period):
    return [dict(period=period, feature=f, mode=MODES[m])
            for f, m in zip(FEATURES, bundle["modes"].modes)]


def run_window(period, draws, start, args, deadline):
    rows, weights = [], []
    with threadpool_limits(limits=1):
        bundle = fit_bundle(draws.iloc[:start], args, deadline)
        for i in range(start, len(draws)):
            check_deadline(deadline)
            maximum, date = int(draws.maximum.iloc[i]), draws.date.iloc[i]
            lists, gates, distributions = forecast(bundle, maximum)
            for name, values in gates.items():
                weights.append(dict(period=period, index=i, date=str(date.date()), policy=name,
                                    **dict(zip(FEATURES, values))))
            actual = draws.combination.iloc[i]
            rows.extend(score(lists, distributions, actual, maximum, period, i, date))
            bundle["known"].append(actual)
            bundle["history"].observe(actual, maximum)
            bundle["index"] += 1
            if (i - start + 1) % 100 == 0:
                print(f"{period} {i-start+1}/{len(draws)-start}", flush=True)
    return rows, weights, _modes(bundle, period)


def next_rankings(bundle, date):
    date = pd.Timestamp(date).normalize()
    if pd.isna(date) or date <= bundle["last_date"]:
        raise ValueError("Prediction date must follow history.")
    maximum = maximum_on_date(date, bundle["schedule"])
    lists, gates, _ = forecast(bundle, maximum)
    tables = {}
    for key, result in lists.items():
        tables[key] = pd.DataFrame(dict(position=np.arange(len(result.ranks)) + 1, rank=result.ranks,
            combination=[",".join(map(str, row)) for row in result.tickets],
            date=str(date.date()), maximum=maximum))
    return tables, gates


def paired(frame, k):
    selected = frame[frame.k == k]
    rows = []
    for period, group in [*selected.groupby("period", sort=False), ("all", selected),
                          ("test45", selected[(selected.period == "test") & (selected.maximum == 45)])]:
        if group.empty:
            continue
        hits = group.pivot(index="index", columns="policy", values="best_hits") >= 4
        for name in ("compact", "raw6", "filtered6"):
            data = group[group.policy == name]
            rows.append(dict(period=period, policy=name, k=k, samples=len(hits),
                             gained=int((hits[name] & ~hits.uniform).sum()),
                             lost=int((~hits[name] & hits.uniform).sum()),
                             same_order=int(data.same_order.sum()),
                             mean_common=data.common.mean(), mean_log_gain=data.log_gain.mean()))
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    p.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--output", type=Path, default=Path("artifacts/set_joint"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--tickets", type=int, default=1000)
    p.add_argument("--proposal-count", type=int, default=4096)
    p.add_argument("--test-start-date", default="2019-09-21")
    p.add_argument("--test-end-date", default="2026-09-05")
    p.add_argument("--next-date")
    p.add_argument("--max-total-seconds", type=int, default=600)
    p.set_defaults(warmup=WARMUP, seed=42, choice_seed=9400, model_seed=142)
    args = p.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.max_total_seconds <= 0:
        p.error("Check portfolio size, proposal count and time limit.")
    started = time.monotonic()
    deadline = started + args.max_total_seconds
    schedule = load_schedule(args.ranges)
    draws = load_draws(args.data, schedule=schedule)
    boundary, stop, windows = split_plan(draws, args)
    date = (pd.Timestamp(args.next_date).normalize() if args.next_date else
            draws.date.iloc[-1] + pd.Timedelta(days=7))
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        p.error("Prediction date must follow the latest known result.")
    maximum_on_date(date, schedule)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    report = dict(status="incomplete", last_date=str(draws.date.iloc[-1].date()), date=str(date.date()),
                  records=len(draws), data_sha256=fingerprint(draws), settings=vars(args), tickets=args.tickets,
                  proposal_count=args.proposal_count, primary="uniform", challenger="filtered6")
    write_json(out / "report.json", report)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_window, period, draws.iloc[:end], first, args, deadline)
                   for period, (first, end) in zip(("validation1", "validation2", "test"),
                                                   [*windows, (boundary, stop)])]
        runs = [f.result() for f in futures]
    frame, weights, modes = [pd.DataFrame([row for part in pieces for row in part]) for pieces in zip(*runs)]
    summary = summarize(frame)
    frame.to_csv(out / "comparisons.csv", index=False)
    weights.to_csv(out / "weights.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    paired(frame, args.tickets).to_csv(out / "paired.csv", index=False)
    with threadpool_limits(limits=1):
        bundle = fit_bundle(draws, args, deadline)
        bundle["schedule"] = schedule
        tables, gates = next_rankings(bundle, date)
    modes = pd.concat([modes, pd.DataFrame(_modes(bundle, "next"))], ignore_index=True)
    modes.to_csv(out / "modes.csv", index=False)
    for key, table in tables.items():
        table.to_csv(out / (key + "_ranking.csv"), index=False)
    joblib.dump(bundle, out / "model.joblib")
    report.update(next_weights={name: dict(zip(FEATURES, values)) for name, values in gates.items()})
    from joint_export import save_joint_excel
    save_joint_excel(tables, summary, modes, report, out / "ranking.xlsx")
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic()-started)
    write_json(out / "report.json", report)
    print(summary[(summary.period == "test") & (summary.k == args.tickets)].to_string(index=False))
    return report


if __name__ == "__main__":
    main()
