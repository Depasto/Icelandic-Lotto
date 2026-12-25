"""Fit the shared number model and compare two rankings on the same proposal pools."""

import argparse
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hybrid_model import KnownHistory, check_deadline, fingerprint, split_plan, uniform_proposals, write_json
from hybrid_selector import CoveragePool
from model import load_draws, rank_scale
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from overlap_scoring import uniform_hit_distribution
from portfolio import uniform_portfolio_probability
from shared_data import FEATURES
from shared_direction import direction_probs
from shared_export import save_excel
from shared_model import fit_and_evaluate, fit_final
from shared_network import inclusion_probabilities, log_partition
from weighted_selection import select_mass


def _known(draws):
    history = KnownHistory()
    for combination in draws.combination:
        history.append(combination)
    return history


def _portfolios(known, index, maximum, previous, scores, args):
    # The control seed matches the historical uniform-coverage benchmark.
    candidates, ranks = uniform_proposals(maximum, known, args.proposal_count,
                                          seed=args.seed + index + 2_000_003)
    coverage = CoveragePool(candidates, maximum)
    results = {}
    for name, logits in (("network", scores), ("uniform", np.zeros(45))):
        z = log_partition(logits[None], maximum)[0]
        result = select_mass(coverage, ranks, logits, z, args.tickets)
        result["direction"] = direction_probs(logits, maximum, int(previous["rank"]), int(previous.maximum))
        result["log_partition"] = float(z)
        results[name] = result
    return candidates, ranks, results


def _summary(frame):
    best = frame.best_hits
    return {"samples": len(frame), "at_least_3_count": int((best >= 3).sum()),
            "at_least_4_count": int((best >= 4).sum()), "exact5_count": int((best == 5).sum()),
            "uniform_expected_4": float(frame.uniform_future_coverage.sum()),
            "direction_correct": int(frame.direction_correct.sum()),
            "direction_accuracy": float(frame.direction_correct.mean()),
            "mean_negative_log_likelihood": float(-frame.target_log_probability.mean())}


def paired_results(frame):
    hits = frame.pivot(index="index", columns="policy", values="best_hits") >= 4
    network, uniform = hits.network, hits.uniform
    return {"both": int((network & uniform).sum()), "network_only": int((network & ~uniform).sum()),
            "uniform_only": int((~network & uniform).sum()), "neither": int((~network & ~uniform).sum())}


def backtest(draws, start, scores, args, deadline):
    known = _known(draws.iloc[:start])
    rows = []
    for offset, logits in enumerate(scores):
        if time.monotonic() >= deadline:
            raise TimeoutError("Portfolio comparison incomplete.")
        index = start + offset
        maximum = int(draws.maximum.iloc[index])
        previous = draws.iloc[index - 1]
        candidates, ranks, results = _portfolios(known, index, maximum, previous, logits, args)
        # Both lists are now fixed. Only now consult the actual combination.
        actual = draws.iloc[index]
        hit_counts = np.isin(candidates, actual.combination).sum(axis=1)
        direction = np.sign(int(actual["rank"]) * rank_scale(previous.maximum)
                            - int(previous["rank"]) * rank_scale(maximum))
        distribution = uniform_hit_distribution(maximum, actual.combination, excluded=known.seen)
        available = math.comb(maximum, 5) - len(known.excluded_ranks(maximum))
        chance = uniform_portfolio_probability(round(available * distribution[4:].sum()), available, args.tickets)
        for name, result in results.items():
            positions = result["selected_indices"]
            hits = hit_counts[positions]
            forecast = int(np.argmax(result["direction"])) - 1
            logp = -result["log_partition"]
            if name == "network":
                logp += logits[np.asarray(actual.combination) - 1].sum()
            rows.append({"index": index, "date": str(actual.date.date()), "maximum": maximum,
                         "policy": name, "best_hits": int(hits.max()),
                         "best_position": int(np.argmax(hits)) + 1, "rank_one_hits": int(hits[0]),
                         "rank_one_combination_index": int(ranks[positions[0]]),
                         "target_log_probability": float(logp),
                         "covered_outcomes": result["covered_outcomes"],
                         "uniform_future_coverage": result["uniform_future_coverage"],
                         "covered_probability": result["covered_probability"],
                         "random_at_least_4_probability": chance,
                         "direction": forecast, "actual_direction": direction,
                         "direction_correct": bool(forecast == direction),
                         **dict(zip(("down", "equal", "up"), result["direction"]))})
        known.append(actual.combination)
    frame = pd.DataFrame(rows)
    summaries = {}
    for name, group in frame.groupby("policy"):
        summaries[name] = {**_summary(group), "by_pool": {
            str(pool): _summary(subset) for pool, subset in group.groupby("maximum")}}
    return frame, summaries


def next_rankings(bundle, date):
    """Recreate both next-date rankings from a saved bundle, without refitting."""
    date = pd.Timestamp(date).normalize()
    draws = bundle["draws"]
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the latest known result.")
    maximum = maximum_on_date(date, bundle["schedule"])
    args = argparse.Namespace(**bundle["ranking_args"])
    features = bundle["history"].features(maximum)
    scores = bundle["network"].logits(features[None], maximum)[0]
    candidates, ranks, results = _portfolios(_known(draws), len(draws), maximum, draws.iloc[-1], scores, args)
    tables = {}
    prediction = {"date": str(date.date()), "maximum": maximum, "ticket_count": args.tickets,
                  "proposal_count": args.proposal_count, "policy": bundle["selected"]["policy"]}
    for name, result in results.items():
        indices = result["selected_indices"]
        tables[name] = pd.DataFrame({
            "position": np.arange(1, args.tickets + 1), "rank": ranks[indices],
            "combination": [",".join(map(str, row)) for row in candidates[indices]],
            "marginal_new_outcomes": result["marginal_new_outcomes"],
            "marginal_probability": result["marginal_probability"],
            "date": prediction["date"], "maximum": maximum})
        prediction[name] = {"rank_one": tables[name].combination.iloc[0],
                            "covered_probability": result["covered_probability"],
                            "uniform_future_coverage": result["uniform_future_coverage"],
                            "covered_outcomes": result["covered_outcomes"],
                            "direction": dict(zip(("down", "equal", "up"), result["direction"]))}
    marginal = inclusion_probabilities(scores[None], maximum)[0]
    numbers = pd.DataFrame(features[:maximum], columns=FEATURES)
    numbers.insert(0, "number", np.arange(1, maximum + 1))
    numbers["network_logit"] = scores[:maximum]
    numbers["network_inclusion_probability"] = marginal[:maximum]
    numbers["uniform_inclusion_probability"] = 5 / maximum
    return tables, numbers, prediction


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    p.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--output", type=Path, default=Path("artifacts/set_shared"))
    p.add_argument("--test-start-date", default="2019-09-21")
    p.add_argument("--test-end-date", default="2026-09-05")
    p.add_argument("--next-date")
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tickets", type=int, default=1000)
    p.add_argument("--proposal-count", type=int, default=4096)
    p.add_argument("--max-total-seconds", type=int, default=360)
    return p


def run(args):
    start = time.monotonic()
    schedule = load_schedule(args.ranges)
    draws = load_draws(args.data, schedule=schedule)
    boundary, stop, _ = split_plan(draws, args)
    date = (pd.Timestamp(args.next_date).normalize() if args.next_date else
            draws.date.iloc[-1] + pd.Timedelta(days=7))
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Prediction date must follow the data.")
    maximum_on_date(date, schedule)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ranking_args = dict(tickets=args.tickets, proposal_count=args.proposal_count, seed=args.seed)
    config = dict(threads=args.threads, seed=args.seed, warmup=args.warmup)
    plan = {"records": len(draws), "last_date": str(draws.date.iloc[-1].date()),
            "first_date": str(draws.date.iloc[0].date()), "features": FEATURES,
            "data_sha256": fingerprint(draws), "test_data_sha256": fingerprint(draws.iloc[boundary:stop]),
            "training": config, "ranking": ranking_args, "development_records": boundary,
            "test_dates": [str(draws.date.iloc[i].date()) for i in (boundary, stop - 1)],
            "test_size": stop - boundary, "forecast_date": str(date.date()),
            "evaluation": "Repeatedly inspected exploratory test. Freeze validation decision and weights before scoring later draws."}
    write_json(out / "preparation.json", plan)
    print(f"Historia {len(draws)}, test {stop - boundary}, prognoza {date.date()}.", flush=True)
    if not args.train:
        return plan
    write_json(out / "progress.json", {"status": "incomplete", "stage": "fitting"})
    deadline = start + args.max_total_seconds
    scores, evaluation_net, logits = fit_and_evaluate(draws, boundary, stop, deadline=deadline, **config)
    policy = scores["selected"]["policy"]
    print(f"Walidacja wybrała {policy}. Porównanie pakietów na {stop - boundary} datach.", flush=True)
    write_json(out / "progress.json", {"status": "incomplete", "stage": "portfolios", "selected": scores["selected"]})
    frame, summaries = backtest(draws, boundary, logits, args, deadline)
    selected_rows = frame[frame.policy == policy]
    report = {**plan, **scores, "portfolios": summaries, "paired_4plus": paired_results(frame),
              "uniform_random_expected_4": float(selected_rows.random_at_least_4_probability.sum())}
    net, history = fit_final(draws, scores["selected"], deadline=deadline, **config)
    common = {"schema": 1, "selected": scores["selected"], "ranking_args": ranking_args,
              "schedule": schedule, "features": FEATURES}
    bundle = {**common, "network": net, "history": history, "draws": draws}
    tables, numbers, report["next_prediction"] = next_rankings(bundle, date)
    report["final_optimizer"] = net.details()
    check_deadline(deadline)
    joblib.dump({**common, "network": evaluation_net, "train_records": boundary}, out / "evaluation_model.joblib")
    joblib.dump(bundle, out / "model.joblib")
    selected_rows.to_csv(out / "backtest.csv", index=False)
    frame.to_csv(out / "comparison.csv", index=False)
    tables[policy].to_csv(out / f"ranking{args.tickets}.csv", index=False)
    tables["network"].to_csv(out / "network_ranking.csv", index=False)
    numbers.to_csv(out / "number_scores.csv", index=False)
    save_excel(tables, report, out / "next_ranking.xlsx")
    check_deadline(deadline)
    report.update(status="complete", elapsed_seconds=time.monotonic() - start)
    write_json(out / "report.json", report)
    write_json(out / "progress.json", {"status": "complete"})
    print(f"Wyniki zapisane w {out}.", flush=True)
    return report


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 1 <= args.tickets <= args.proposal_count or args.seed < 0 or min(args.threads, args.max_total_seconds) < 1:
        p.error("Invalid sizes, time budget or seed.")
    with threadpool_limits(limits=args.threads):
        return run(args)


if __name__ == "__main__":
    main()
