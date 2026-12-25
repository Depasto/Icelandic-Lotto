"""Zbiorowy model neuronowy; domyślnie tylko przygotowanie, trening przez --train."""

import os

# Set before importing NumPy. threadpool_limits also covers imported callers.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import (decode_predictions, load_draws, rank_scale, regime_metrics,
                   unrank_combination)
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from overlap_scoring import DEFAULT_POINTS, hits_to_points, match_counts, overlap_summary
from scoring import point_scores, score_summary
from set_data import CandidateHistory, RecordFeaturizer, candidate_features, candidate_ranks


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(f"Nie można zapisać {type(value).__name__} w JSON.")


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    default=_json_default) + "\n", encoding="utf-8")


def data_fingerprint(draws):
    records = [(str(row.date.date()), tuple(row.combination), int(row.maximum))
               for row in draws.itertuples()]
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def split_plan(draws, warmup, test_start_date=None):
    """The holdout boundary ignores warm-up; an explicit date preserves old tests."""
    if test_start_date is None:
        boundary = int(len(draws) * 0.8)
    else:
        date = pd.Timestamp(test_start_date).normalize()
        if pd.isna(date):
            raise ValueError("Niepoprawna data początku testu.")
        boundary = int(np.searchsorted(draws.date.to_numpy(), date.to_datetime64(), side="left"))
    inner = (boundary // 2, 3 * boundary // 4, boundary)
    if warmup < 1 or inner[0] <= warmup or boundary >= len(draws):
        raise ValueError("Za mało danych dla dwóch walidacji; zmniejsz --warmup lub dodaj dane.")
    return boundary, [(inner[0], inner[1]), (inner[1], inner[2])]


def test_end_index(draws, boundary, test_end_date=None):
    """Exclusive end of an inclusive dated test window; later rows can refit."""
    if test_end_date is None:
        end = len(draws)
    else:
        date = pd.Timestamp(test_end_date).normalize()
        if pd.isna(date):
            raise ValueError("Niepoprawna data końca testu.")
        end = int(np.searchsorted(draws.date.to_numpy(), date.to_datetime64(), side="right"))
    if end <= boundary:
        raise ValueError("Koniec testu musi obejmować co najmniej jedno losowanie po granicy treningu.")
    return end


def repeated_targets(draws):
    seen, repeated = {}, []
    for i, row in enumerate(draws.itertuples()):
        key = tuple(row.combination)
        if key in seen:
            repeated.append({"index": i, "date": str(row.date.date()), "combination": key,
                             "first_date": seen[key]})
        else:
            seen[key] = str(row.date.date())
    return repeated


def prepare_examples(draws, indices, featurizer, candidate_count=128, seed=42,
                     direction_points=20.0, value_points=80.0, with_rewards=False,
                     objective="overlap", hit_points=DEFAULT_POINTS):
    """Candidate construction uses a prefix, a date and a pool, never its target."""
    if objective not in ("overlap", "rank_points"):
        raise ValueError("Nieznany cel uczenia.")
    if with_rewards and objective == "overlap":
        hits_to_points([0], hit_points)  # Validate the full point table before work.
        if max(hit_points) <= 0:
            raise ValueError("Co najmniej jedna nagroda za trafienia musi być dodatnia.")
    raw_indices = np.asarray(indices)
    if (raw_indices.ndim != 1 or not len(raw_indices) or raw_indices.dtype.kind not in "iuf"
            or not np.isfinite(raw_indices).all() or np.any(raw_indices != np.rint(raw_indices))
            or np.any(raw_indices < 1) or np.any(raw_indices >= len(draws))):
        raise ValueError("Indeksy celów muszą być całkowite i wskazywać rekordy z niepustą historią.")
    indices = raw_indices.astype(int)
    ranks, features, queries = ([None] * len(indices) for _ in range(3))
    rewards = [None] * len(indices) if with_rewards else None
    history = CandidateHistory()
    cursor = 0
    combinations, pools = list(draws.combination), draws.maximum.to_numpy()
    for position in np.argsort(indices, kind="stable"):
        index = int(indices[position])
        while cursor < index:
            history.append(combinations[cursor], int(pools[cursor]))
            cursor += 1
        row = draws.iloc[index]
        pool = int(row.maximum)
        proposals = history.candidates(pool, count=candidate_count, seed=seed + index)
        ranks[position] = proposals
        features[position] = candidate_features(proposals, pool)
        queries[position] = featurizer.query(row.date, pool, index)
        if with_rewards and objective == "overlap":
            # Centered membership is positive exactly for present numbers, for
            # all pools >5. At N=5 the only legal set contains all five numbers.
            if pool == 5:
                hits = np.full(len(proposals), 5, dtype=int)
            else:
                actual_columns = np.asarray(row.combination, dtype=int) - 1
                hits = np.count_nonzero(features[position][:, actual_columns] > 0, axis=1)
            rewards[position] = hits_to_points(hits, hit_points) / max(hit_points)
        elif with_rewards:
            scores = point_scores(np.full(len(proposals), int(row["rank"])), proposals,
                                  np.full(len(proposals), pool),
                                  np.full(len(proposals), float(draws.normalized_rank.iloc[index - 1])),
                                  direction_points, value_points)
            rewards[position] = scores["total_points"] / (direction_points + value_points)
    return {"records": featurizer.transform(draws.iloc[:int(indices.max())]),
            "prefixes": indices, "queries": np.asarray(queries),
            "candidates": np.asarray(features), "ranks": np.asarray(ranks),
            "rewards": np.asarray(rewards) if with_rewards else None}



def fit_model(draws, parameters, args):
    from set_network import SetNetwork

    featurizer = RecordFeaturizer().fit(draws)
    examples = prepare_examples(draws, np.arange(args.warmup, len(draws)), featurizer,
                                args.candidates, args.seed, args.direction_points,
                                args.value_points, with_rewards=True, objective=args.objective,
                                hit_points=args.hit_points)
    estimator = SetNetwork(**parameters, max_iter=args.max_iter,
                           max_seconds=args.max_seconds, seed=args.seed)
    estimator.fit(examples["records"], examples["prefixes"], examples["queries"],
                  examples["candidates"], examples["rewards"])
    return estimator, featurizer


def predict_indices(estimator, featurizer, draws, indices, args):
    examples = prepare_examples(draws, indices, featurizer, args.candidates, args.seed)
    scores = estimator.score(examples["records"], examples["prefixes"],
                             examples["queries"], examples["candidates"])
    positions = np.argmax(scores, axis=1)
    return examples["ranks"][np.arange(len(positions)), positions], examples


def evaluate(draws, indices, predictions, direction_points=20.0, value_points=80.0,
             hit_points=DEFAULT_POINTS):
    indices = np.asarray(indices, dtype=int)
    actual = draws.iloc[indices]
    scores = point_scores(actual["rank"].to_numpy(), predictions, actual.maximum.to_numpy(),
                          draws.normalized_rank.to_numpy()[indices - 1], direction_points, value_points)
    predicted_combinations = [unrank_combination(int(rank), int(pool))
                              for rank, pool in zip(predictions, actual.maximum)]
    hits = match_counts(list(actual.combination), predicted_combinations, actual.maximum.to_numpy())
    summary = {**score_summary(scores), **regime_metrics(draws, indices, predictions),
               **overlap_summary(hits, hit_points)}
    for pool in sorted(actual.maximum.unique()):
        mask = actual.maximum.to_numpy() == pool
        summary["by_range"][str(pool)].update(score_summary({name: values[mask] for name, values in scores.items()}))
        summary["by_range"][str(pool)].update(overlap_summary(hits[mask], hit_points))
    scores["hits"] = hits
    scores["overlap_points"] = hits_to_points(hits, hit_points)
    return summary, scores


def baseline_predictions(draws, indices):
    values = draws.normalized_rank.to_numpy()
    return {name: decode_predictions([function(values[:i]) for i in indices], draws, indices)
            for name, function in {"historical_mean": np.mean, "historical_median": np.median,
                                   "previous_value": lambda previous: previous[-1]}.items()}


def next_candidates(estimator, featurizer, draws, schedule, args):
    last_date = draws.date.iloc[-1]
    date = last_date + pd.Timedelta(days=7) if args.next_date is None else pd.Timestamp(args.next_date).normalize()
    if pd.isna(date) or date <= last_date:
        raise ValueError("Data prognozy musi być późniejsza niż ostatnia data danych.")
    pool = maximum_on_date(date, schedule)
    ranks = candidate_ranks(draws, pool, count=args.candidates, seed=args.seed + len(draws))
    scores = estimator.score(featurizer.transform(draws), np.asarray([len(draws)]),
                             np.asarray([featurizer.query(date, pool, len(draws))]),
                             candidate_features(ranks, pool)[None, :, :])[0]
    order = np.argsort(-scores, kind="stable")
    table = pd.DataFrame({"rank": ranks[order], "model_score": scores[order]})
    table["combination"] = [",".join(map(str, unrank_combination(int(rank), pool))) for rank in table["rank"]]
    table["normalized_rank"] = table["rank"] / rank_scale(pool)
    table["date"] = str(date.date())
    table["maximum"] = pool
    prediction = {"date": str(date.date()), "after_date": str(last_date.date()),
                  "date_assumed_weekly": args.next_date is None, "maximum": pool,
                  "rank": int(table["rank"].iloc[0]), "combination": table.combination.iloc[0],
                  "candidate_count": len(table),
                  "score_interpretation": "Uncalibrated ranking preference; not draw probability."}
    return prediction, table


def configuration_candidates():
    # Declared before validation; the held-out tail never selects architecture.
    return [{"latent": 8, "hidden": 16, "l2": 0.003, "entropy": 0.01},
            {"latent": 12, "hidden": 16, "l2": 0.01, "entropy": 0.01}]


def prepare(draws, schedule, args):
    boundary, folds = split_plan(draws, args.warmup, args.test_start_date)
    test_stop = test_end_index(draws, boundary, args.test_end_date)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    repeats = repeated_targets(draws)
    if np.any(draws.maximum.to_numpy() > 45):
        raise ValueError("Ta architektura obsługuje pule do 45 liczb.")
    if args.next_date is not None:
        date = pd.Timestamp(args.next_date).normalize()
        if pd.isna(date) or date <= draws.date.iloc[-1]:
            raise ValueError("Data prognozy musi być późniejsza niż ostatnia data danych.")
        if maximum_on_date(date, schedule) > 45:
            raise ValueError("Ta architektura obsługuje pule do 45 liczb.")
    manifest = {
        "status": "not_trained", "training_was_run": False,
        "objective": args.objective,
        "selection_metric": "mean_best_overlap_points" if args.objective == "overlap" else "mean_points",
        "hit_points": list(args.hit_points),
        "hit_points_note": "Initial transparent reward weights, not empirically established values; editable by --hit-points.",
        "score_units": {"mean_best_overlap_points": "Reward for the best ticket among the ranked portfolio for one draw.",
                        "mean_overlap_points": "Reward for 0..5 common numbers using hit_points.",
                        "mean_points": "Legacy direction plus normalized rank-distance diagnostic; not comparable to overlap points."},
        "model": "Learned Deep Sets encoder with mean and second moment pooling; conditional candidate scorer",
        "records": len(draws), "unique_combinations": int(draws.combination.nunique()),
        "first_date": str(draws.date.iloc[0].date()), "last_date": str(draws.date.iloc[-1].date()),
        "records_by_pool": {str(pool): int(count) for pool, count in draws.maximum.value_counts().sort_index().items()},
        "data_sha256": data_fingerprint(draws), "schedule": schedule,
        "historical_repeated_targets": repeats,
        "split": {"development_records": boundary, "test_records": test_stop - boundary,
                  "test_first_date": str(draws.date.iloc[boundary].date()),
                  "test_last_date": str(draws.date.iloc[test_stop - 1].date()),
                  "requested_test_start_date": args.test_start_date,
                  "requested_test_end_date": args.test_end_date,
                  "records_after_test": len(draws) - test_stop,
                  "warmup_targets_skipped": args.warmup,
                  "validation_folds": [{"train_end_exclusive": start, "validation_end_exclusive": end}
                                       for start, end in folds]},
        "planned_configs": configuration_candidates(),
        "planned_training": {"candidate_count": args.candidates, "max_iterations_per_fit": args.max_iter,
                             "max_seconds_per_fit": args.max_seconds, "cpu_threads": 1,
                             "aggregate_optimizer_budget_seconds": args.max_seconds * (2 * len(configuration_candidates()) + 2),
                             "budget_note": "Optimizer limit only; preprocessing and evaluation take additional time; a running objective evaluation finishes before stopping.",
                             "optimizer_fits": 2 * len(configuration_candidates()) + 2,
                             "seed": args.seed, "direction_points": args.direction_points,
                             "value_points": args.value_points, "objective": args.objective,
                             "ticket_count": args.tickets, "proposal_count": args.proposal_count,
                             "hit_points": list(args.hit_points)},
        "evaluation_note": "Chronological sequential backtest; frozen weights, actual past draws added to context. Previously inspected test period is exploratory.",
        "forecast_rule": "Five distinct numbers from the applicable pool; exclude all prior complete combinations.",
    }
    write_json(output / "preparation.json", manifest)
    return manifest


def train(draws, schedule, args, manifest):
    boundary, folds = split_plan(draws, args.warmup, args.test_start_date)
    test_stop = test_end_index(draws, boundary, args.test_end_date)
    output = Path(args.output)
    validation = []
    selection_metric = manifest["selection_metric"]
    print(f"Budżet optymalizatorów: {manifest['planned_training']['aggregate_optimizer_budget_seconds']:.1f} s łącznie, jeden wątek CPU; przygotowanie i ocena poza limitem.", flush=True)
    for parameters in configuration_candidates():
        fold_reports = []
        for start, end in folds:
            print(f"Walidacja: {parameters}, trening={start}, ocena={end - start}", flush=True)
            estimator, featurizer = fit_model(draws.iloc[:start], parameters, args)
            indices = np.arange(start, end)
            predictions, _ = predict_indices(estimator, featurizer, draws.iloc[:end], indices, args)
            summary, _ = evaluate(draws, indices, predictions, args.direction_points, args.value_points, args.hit_points)
            fold_report = {"train_records": start, "validation_records": end - start,
                           "scores": summary, "optimizer": estimator.details()}
            if args.objective == "overlap":
                from portfolio import evaluate_portfolios
                portfolio_result = evaluate_portfolios(
                    estimator, featurizer, draws.iloc[:end], indices,
                    ticket_count=args.tickets, proposal_count=args.proposal_count,
                    seed=args.seed, hit_points=args.hit_points)
                fold_report["portfolio"] = portfolio_result["summary"]
            fold_reports.append(fold_report)
        weighted_metrics = {
            metric: sum(f["scores"][metric] * f["validation_records"] for f in fold_reports)
                    / sum(f["validation_records"] for f in fold_reports)
            for metric in ("mean_points", "mean_overlap_points")}
        if args.objective == "overlap":
            weighted_metrics["mean_best_overlap_points"] = sum(
                f["portfolio"]["mean_best_overlap_points"] * f["validation_records"] for f in fold_reports
            ) / sum(f["validation_records"] for f in fold_reports)
        validation.append({"parameters": parameters, **weighted_metrics,
                           "selection_metric": selection_metric, "folds": fold_reports})
    selected = max(validation, key=lambda result: result[selection_metric])["parameters"]
    print(f"Test chronologiczny: {test_stop - boundary} prognoz, parametry={selected}", flush=True)
    estimator, featurizer = fit_model(draws.iloc[:boundary], selected, args)
    test_optimizer = estimator.details()
    indices = np.arange(boundary, test_stop)
    predictions, examples = predict_indices(estimator, featurizer, draws, indices, args)
    summary, scores = evaluate(draws, indices, predictions, args.direction_points, args.value_points, args.hit_points)
    portfolio_test = None
    if args.objective == "overlap":
        from portfolio import evaluate_portfolios
        portfolio_test = evaluate_portfolios(
            estimator, featurizer, draws, indices, ticket_count=args.tickets,
            proposal_count=args.proposal_count, seed=args.seed, hit_points=args.hit_points)
        portfolio_test["per_draw"].to_csv(output / "portfolio_backtest.csv", index=False)
    baselines, baseline_scores = {}, {}
    comparison = baseline_predictions(draws, indices)
    for name, predicted in comparison.items():
        baselines[name], baseline_scores[name] = evaluate(draws, indices, predicted, args.direction_points, args.value_points, args.hit_points)
    actual = draws.iloc[indices]
    backtest = pd.DataFrame({"index": indices, "date": actual.date.to_numpy(),
                             "maximum": actual.maximum.to_numpy(), "actual_rank": actual["rank"].to_numpy(),
                             "predicted_rank": predictions, "model_points": scores["total_points"],
                             "model_direction_correct": scores["direction_correct"],
                             "model_exact_match": scores["exact_match"],
                             "model_hits": scores["hits"], "model_overlap_points": scores["overlap_points"],
                             "actual_in_candidate_list": (examples["ranks"] == actual["rank"].to_numpy()[:, None]).any(axis=1)})
    backtest["predicted_combination"] = [",".join(map(str, unrank_combination(int(rank), int(pool))))
                                          for rank, pool in zip(predictions, actual.maximum)]
    for name, predicted in comparison.items():
        backtest[f"{name}_rank"] = predicted
        backtest[f"{name}_points"] = baseline_scores[name]["total_points"]
        backtest[f"{name}_direction_correct"] = baseline_scores[name]["direction_correct"]
        backtest[f"{name}_hits"] = baseline_scores[name]["hits"]
        backtest[f"{name}_overlap_points"] = baseline_scores[name]["overlap_points"]
    backtest.to_csv(output / "backtest.csv", index=False)
    joblib.dump({"model": estimator, "featurizer": featurizer, "train_records": boundary,
                 "data_sha256": manifest["data_sha256"], "parameters": selected,
                 "objective": args.objective, "hit_points": list(args.hit_points),
                 "selection_metric": selection_metric, "ticket_count": args.tickets,
                 "proposal_count": args.proposal_count}, output / "evaluation_model.joblib")
    print("Dopasowanie końcowe na całej historii (nie jest wynikiem testu).", flush=True)
    final_model, final_features = fit_model(draws, selected, args)
    if args.objective == "overlap":
        from portfolio import rank_portfolio
        last_date = draws.date.iloc[-1]
        date = last_date + pd.Timedelta(days=7) if args.next_date is None else pd.Timestamp(args.next_date).normalize()
        pool = maximum_on_date(date, schedule)
        table = rank_portfolio(final_model, final_features, draws, date, pool,
                               ticket_count=args.tickets, proposal_count=args.proposal_count,
                               seed=args.seed)
        ranking_name = f"ranking{args.tickets}.csv"
        table.to_csv(output / ranking_name, index=False)
        prediction = {"date": str(date.date()), "after_date": str(last_date.date()),
                      "date_assumed_weekly": args.next_date is None, "maximum": pool,
                      "rank": int(table["rank"].iloc[0]), "combination": table.combination.iloc[0],
                      "ticket_count": args.tickets, "proposal_count": args.proposal_count,
                      "ranking_file": ranking_name,
                      "score_interpretation": "Uncalibrated ranking preference; not draw probability."}
    else:
        prediction, table = next_candidates(final_model, final_features, draws, schedule, args)
    table.to_csv(output / "next_candidates.csv", index=False)
    bundle = {"model": final_model, "featurizer": final_features, "draws": draws,
              "schedule": schedule, "data_sha256": manifest["data_sha256"], "parameters": selected,
              "candidate_count": args.candidates, "seed": args.seed,
              "objective": args.objective, "hit_points": list(args.hit_points),
              "selection_metric": selection_metric, "ticket_count": args.tickets,
              "proposal_count": args.proposal_count}
    joblib.dump(bundle, output / "model.joblib")
    report = {**manifest, "status": "trained", "training_was_run": True,
              "selected_parameters": selected, "validation": validation,
              "test": summary, "test_optimizer": test_optimizer,
              "test_metric_note": "test is a single choice from the training-sized candidate shortlist; it is not rank 1 of the portfolio proposal pool. portfolio_test is the primary overlap evaluation.",
              "portfolio_test": None if portfolio_test is None else portfolio_test["summary"],
              "baselines": baselines,
              "point_improvement_over_median": summary["mean_points"] - baselines["historical_median"]["mean_points"],
              "overlap_point_improvement_over_median": summary["mean_overlap_points"] - baselines["historical_median"]["mean_overlap_points"],
              "test_impossible_exact_targets_due_to_history_exclusion": [r for r in manifest["historical_repeated_targets"] if boundary <= r["index"] < test_stop],
              "actual_targets_in_test_candidate_lists": int(backtest.actual_in_candidate_list.sum()),
              "final_optimizer": final_model.details(), "next_prediction": prediction,
              "caution": "A finite candidate shortlist is scored, not all combinations. Softmax preferences are not calibrated probabilities. No proof of absence of overfitting."}
    write_json(output / "report.json", report)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--train", action="store_true", help="Jawnie uruchom walidację, trening i test; bez tej flagi tylko przygotowanie.")
    result.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    result.add_argument("--output", type=Path, default=Path("artifacts/set_overlap"))
    result.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    result.add_argument("--candidates", type=int, default=128)
    result.add_argument("--tickets", type=int, default=1000,
                        help="Liczba różnych kombinacji w rankingu na jedno losowanie (cel overlap).")
    result.add_argument("--proposal-count", type=int, default=4096,
                        help="Liczba ocenianych propozycji, z których powstaje ranking (cel overlap).")
    result.add_argument("--warmup", type=int, default=64)
    result.add_argument("--max-iter", type=int, default=150)
    result.add_argument("--max-seconds", type=float, default=10.0)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--next-date")
    result.add_argument("--test-start-date", help="Pierwsza data testu RRRR-MM-DD; pominięcie daje końcowe 20%% danych.")
    result.add_argument("--test-end-date", help="Ostatnia data testu RRRR-MM-DD (włącznie); późniejsze rekordy służą tylko końcowemu dopasowaniu.")
    result.add_argument("--objective", choices=("overlap", "rank_points"), default="overlap",
                        help="Cel uczenia: wspólne liczby (domyślnie) lub dawna punktacja kierunku i indeksu.")
    result.add_argument("--hit-points", type=float, nargs=6, default=DEFAULT_POINTS,
                        metavar=("H0", "H1", "H2", "H3", "H4", "H5"),
                        help="Punkty za 0..5 trafionych liczb; wagi początkowe 0 1 3 20 60 100.")
    result.add_argument("--direction-points", type=float, default=20.0)
    result.add_argument("--value-points", type=float, default=80.0)
    return result


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.candidates < 2 or args.max_iter < 1 or not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        argument_parser.error("Wymagane: candidates>=2, max-iter>=1 i skończone max-seconds>0.")
    if args.tickets < 1 or args.proposal_count < args.tickets:
        argument_parser.error("Wymagane: tickets>=1 i proposal-count>=tickets.")
    if args.direction_points < 0 or args.value_points <= 0 or not np.isfinite([args.direction_points, args.value_points]).all():
        argument_parser.error("Niepoprawne wagi punktacji.")
    try:
        hits_to_points([0], args.hit_points)
        if max(args.hit_points) <= 0:
            raise ValueError("Co najmniej jedna nagroda za trafienia musi być dodatnia.")
    except (ValueError, TypeError) as error:
        argument_parser.error(str(error))
    with threadpool_limits(limits=1):
        schedule = load_schedule(args.ranges)
        draws = load_draws(args.data, schedule=schedule)
        manifest = prepare(draws, schedule, args)
        print(f"Dane: {len(draws)} losowań; test: {manifest['split']['test_records']} od {manifest['split']['test_first_date']}.", flush=True)
        if not args.train:
            print(f"Trening nie został uruchomiony. Plan: {args.output / 'preparation.json'}", flush=True)
            return manifest
        report = train(draws, schedule, args, manifest)
        if args.objective == "overlap":
            portfolio_summary = report["portfolio_test"]
            print(f"Test rankingów po {args.tickets} kombinacji: "
                  f"4+: {portfolio_summary['at_least_4_count']}/{portfolio_summary['samples']}, "
                  f"3+: {portfolio_summary['at_least_3_count']}/{portfolio_summary['samples']}, "
                  f"5: {portfolio_summary['exact5_count']}; średnie punkty najlepszego kuponu: "
                  f"{portfolio_summary['mean_best_overlap_points']:.3f}. "
                  f"Raport: {args.output / 'report.json'}", flush=True)
        else:
            print(f"Test: {report['test']['mean_points']:.3f} pkt kierunku i indeksu; "
                  f"wspólne liczby: {report['test']['mean_overlap_points']:.3f} pkt. "
                  f"Raport: {args.output / 'report.json'}", flush=True)
        return report


if __name__ == "__main__":
    main()
