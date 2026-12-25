"""Learn combinations directly, then rank a diverse portfolio; default: prepare only."""

import os

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import load_draws, rank_combination, rank_scale
from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from overlap_scoring import DEFAULT_POINTS, hits_to_points, uniform_hit_distribution
from portfolio import uniform_portfolio_probability
from set_data import RecordFeaturizer, unrank_many


_NEURAL_SHARE = 0.75
_COMBINATIONS = np.asarray([[math.comb(n, k) if k <= n else 0 for k in range(6)]
                            for n in range(46)], dtype=np.int64)


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, (Path, pd.Timestamp)):
            return str(item)
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert) + "\n", encoding="utf-8")


def fingerprint(draws):
    payload = [(str(row.date.date()), tuple(row.combination), int(row.maximum))
               for row in draws.itertuples()]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def ranks_from_combinations(candidates, maximum):
    """Vectorized canonical lexicographic ranks, matching model.rank_combination."""
    values = np.asarray(candidates)
    if (values.ndim != 2 or values.shape[1] != 5 or values.dtype.kind not in "iu"
            or not 5 <= maximum <= 45 or np.any(values < 1) or np.any(values > maximum)
            or np.any(np.diff(values, axis=1) <= 0)):
        raise ValueError("Candidates must be sorted legal sets of five distinct integers.")
    ranks = np.zeros(len(values), dtype=np.int64)
    previous = np.zeros(len(values), dtype=np.int64)
    for position in range(5):
        number = values[:, position]
        order = 5 - position
        ranks += _COMBINATIONS[maximum - previous, order] - _COMBINATIONS[maximum - number + 1, order]
        previous = number
    return ranks


class KnownHistory:
    """Combination identities plus incrementally cached exclusions per pool."""
    def __init__(self):
        self.seen = set()
        self.by_pool = {}

    def append(self, combination):
        combination = tuple(sorted(map(int, combination)))
        if combination in self.seen:
            return
        self.seen.add(combination)
        for maximum, ranks in self.by_pool.items():
            if combination[-1] <= maximum:
                ranks.add(rank_combination(combination, maximum))

    def excluded_ranks(self, maximum):
        if maximum not in self.by_pool:
            eligible = [c for c in self.seen if c[-1] <= maximum]
            self.by_pool[maximum] = (set(map(int, ranks_from_combinations(np.asarray(eligible), maximum)))
                                     if eligible else set())
        return self.by_pool[maximum]


def propose_candidates(estimator, records, prefix, query, maximum, known,
                       proposal_count=4096, seed=42):
    """Fixed mixture: up to 75% distinct NN draws, the rest uniform unseen sets.

    Rejected NN duplicates/history sets are filled uniformly. The target is
    absent from this interface and never inserted into the proposal pool.
    """
    if not isinstance(proposal_count, (int, np.integer)) or proposal_count < 1:
        raise ValueError("proposal_count must be a positive integer.")
    blocked = known.excluded_ranks(maximum)
    total = math.comb(maximum, 5)
    if proposal_count > total - len(blocked):
        raise ValueError("Not enough distinct historically unseen combinations for the proposal pool.")
    neural_count = int(proposal_count * _NEURAL_SHARE)
    if neural_count:
        neural = np.asarray(estimator.sample(records, int(prefix), query, int(maximum),
                                              count=neural_count, seed=int(seed)), dtype=np.int64)
        raw_ranks = ranks_from_combinations(neural, maximum)
    else:
        raw_ranks = np.asarray([], dtype=np.int64)
    selected, selected_set = [], set()
    for value in raw_ranks:
        rank = int(value)
        if rank not in blocked and rank not in selected_set:
            selected.append(rank)
            selected_set.add(rank)
    retained_neural = len(selected)
    rng = np.random.default_rng(int(seed) + 1_000_003)
    while len(selected) < proposal_count:
        needed = proposal_count - len(selected)
        if total - len(blocked) - len(selected_set) <= max(32, 2 * needed) and total < 100_000:
            available = np.asarray([rank for rank in range(total) if rank not in blocked and rank not in selected_set])
            selected.extend(map(int, rng.choice(available, size=needed, replace=False)))
            break
        for value in rng.integers(total, size=max(32, 2 * needed)):
            rank = int(value)
            if rank not in blocked and rank not in selected_set:
                selected.append(rank)
                selected_set.add(rank)
                if len(selected) == proposal_count:
                    break
    ranks = np.asarray(selected, dtype=np.int64)
    return unrank_many(ranks, maximum), ranks, {
        "neural_raw_draws": neural_count, "neural_unique_unseen": retained_neural,
        "uniform_fill": proposal_count - retained_neural,
    }


def uniform_proposals(maximum, known, proposal_count, seed):
    """Independent uniform proposal baseline, without invoking a learned sampler."""
    blocked = known.excluded_ranks(maximum)
    total = math.comb(maximum, 5)
    if proposal_count > total - len(blocked):
        raise ValueError("Not enough unseen combinations for uniform proposals.")
    selected, selected_set = [], set()
    rng = np.random.default_rng(seed)
    while len(selected) < proposal_count:
        needed = proposal_count - len(selected)
        if total < 100_000 and total - len(blocked) - len(selected_set) <= max(32, 2 * needed):
            available = np.asarray([rank for rank in range(total) if rank not in blocked and rank not in selected_set])
            selected.extend(map(int, rng.choice(available, size=needed, replace=False)))
            break
        for value in rng.integers(total, size=max(32, 2 * needed)):
            rank = int(value)
            if rank not in blocked and rank not in selected_set:
                selected.append(rank)
                selected_set.add(rank)
                if len(selected) == proposal_count:
                    break
    ranks = np.asarray(selected, dtype=np.int64)
    return unrank_many(ranks, maximum), ranks


def strategies(args):
    if not args.index_weights or 0.0 not in args.index_weights:
        raise ValueError("Include index weight zero for a genuine ablation.")
    if not np.isfinite(args.index_weights).all() or min(args.index_weights) < 0:
        raise ValueError("Index weights must be finite and nonnegative.")
    result = [{"name": "scores_only", "index_weight": 0.0, "coverage_weight": 0.0}]
    for weight in sorted(set(map(float, args.index_weights))):
        result.append({"name": "nn_coverage" if weight == 0 else f"hybrid_{weight:g}",
                       "index_weight": weight, "coverage_weight": float(args.coverage_weight)})
    return result


def split_plan(draws, args):
    dates = draws.date.to_numpy()
    start = pd.Timestamp(args.test_start_date).normalize()
    finish = pd.Timestamp(args.test_end_date).normalize()
    if pd.isna(start) or pd.isna(finish) or finish < start:
        raise ValueError("Invalid inclusive test date interval.")
    boundary = int(np.searchsorted(dates, start.to_datetime64(), side="left"))
    stop = int(np.searchsorted(dates, finish.to_datetime64(), side="right"))
    inner = (boundary // 2, 3 * boundary // 4, boundary)
    if args.warmup < 1 or inner[0] <= args.warmup or stop <= boundary:
        raise ValueError("Insufficient development or test data; check dates and --warmup.")
    return boundary, stop, [(inner[0], inner[1]), (inner[1], inner[2])]


def fit_model(draws, args, deadline=None):
    from autoregressive_network import AutoregressiveSetNetwork

    featurizer = RecordFeaturizer().fit(draws)
    prefixes = np.arange(args.warmup, len(draws))
    records = featurizer.transform(draws.iloc[:-1])
    targets = np.asarray(list(draws.combination.iloc[prefixes]), dtype=np.int64)
    maxima = draws.maximum.to_numpy()[prefixes]
    queries = np.asarray([featurizer.query(draws.date.iloc[index], int(maxima[position]), int(index))
                          for position, index in enumerate(prefixes)])
    check_deadline(deadline)
    fit_seconds = args.max_seconds if deadline is None else min(args.max_seconds, deadline - time.monotonic())
    if fit_seconds <= 0:
        raise TimeoutError("Total hybrid run time budget reached before fitting.")
    estimator = AutoregressiveSetNetwork(latent=args.latent, hidden=args.hidden, l2=args.l2,
                                        index_loss_weight=args.index_loss_weight,
                                        max_iter=args.max_iter, max_seconds=fit_seconds,
                                        threads=args.threads, seed=args.seed)
    estimator.fit(records, prefixes, queries, targets, maxima)
    return estimator, featurizer


def _sign(value):
    return 1 if value > 1e-12 else (-1 if value < -1e-12 else 0)


def summarize(rows, ticket_count, proposal_count):
    frame = pd.DataFrame(rows)
    best = frame.best_hits.to_numpy()
    result = {"samples": len(frame), "ticket_count": ticket_count, "proposal_count": proposal_count,
              "mean_best_hits": float(best.mean()),
              "mean_best_overlap_points": float(frame.best_overlap_points.mean()),
              "best_hit_histogram": {str(hits): int(np.count_nonzero(best == hits)) for hits in range(6)},
              "mean_rank_one_hits": float(frame.rank_one_hits.mean()),
              "index_direction_accuracy": float(frame.index_direction_correct.mean()),
              "index_direction_correct": int(frame.index_direction_correct.sum()),
              "index_normalized_mae": float(frame.index_absolute_error.mean()),
              "mean_target_negative_log_likelihood": float(-frame.target_log_probability.mean()),
              "mean_uniform_negative_log_likelihood": float(-frame.uniform_target_log_probability.mean()),
              "mean_nll_improvement_over_uniform": float((frame.target_log_probability - frame.uniform_target_log_probability).mean()),
              "nll_note": "Shared learned generator diagnostic in nats; positive improvement means lower loss than uniform 1/C(N,5). Evaluated after selections, including repeated actual outcomes.",
              "uniform_future_expected_at_least_4_count": float(frame.uniform_future_coverage.sum()),
              "uniform_future_reference": "Sum of exact >=4 coverage fractions for these actual selected portfolios under independent uniform future outcomes; different from selecting random tickets.",
              "uniform_random_expected_counts": {
                  label: float(frame[f"random_{label}_probability"].sum())
                  for label in ("at_least_3", "at_least_4", "exact5")}}
    for label, minimum in (("at_least_3", 3), ("at_least_4", 4), ("exact5", 5)):
        result[f"{label}_count"] = int(np.count_nonzero(best >= minimum))
        result[f"{label}_rate"] = float(np.mean(best >= minimum))
    result["by_range"] = {}
    for pool, group in frame.groupby("maximum"):
        values = group.best_hits.to_numpy()
        result["by_range"][str(int(pool))] = {"samples": len(group),
            "mean_best_overlap_points": float(group.best_overlap_points.mean()),
            "at_least_3_count": int(np.count_nonzero(values >= 3)),
            "at_least_4_count": int(np.count_nonzero(values >= 4)),
            "exact5_count": int(np.count_nonzero(values == 5))}
    return result


def evaluate_strategies(estimator, featurizer, draws, indices, variants, args, deadline=None,
                        include_uniform_coverage=False):
    """One fixed candidate pool per draw shared by every strategy and no refits."""
    from hybrid_selector import CoveragePool, select_portfolio

    raw = np.asarray(indices)
    if (raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iu" or
            np.any(raw < 1) or np.any(raw >= len(draws))):
        raise ValueError("Evaluation indices must be integers with prior observations.")
    indices = raw.astype(int)
    records = featurizer.transform(draws.iloc[:int(indices.max())])
    known, cursor = KnownHistory(), 0
    rows = {variant["name"]: [None] * len(indices) for variant in variants}
    if include_uniform_coverage:
        rows["uniform_coverage"] = [None] * len(indices)
    for position in np.argsort(indices, kind="stable"):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Hybrid evaluation deadline reached; no partial report is a complete test.")
        index = int(indices[position])
        while cursor < index:
            known.append(draws.combination.iloc[cursor])
            cursor += 1
        row = draws.iloc[index]
        maximum = int(row.maximum)
        query = featurizer.query(row.date, maximum, index)
        candidates, candidate_ranks, generation = propose_candidates(
            estimator, records, index, query, maximum, known,
            proposal_count=args.proposal_count, seed=args.seed + index)
        logp = np.asarray(estimator.log_prob(records, [index], query[None, :],
                                            candidates[None, :, :], [maximum]))[0]
        predicted_index = float(estimator.predict_index(records, [index], query[None, :])[0])
        previous = float(draws.normalized_rank.iloc[index - 1])
        # Every selector is fixed before consulting this draw's target.
        coverage = CoveragePool(candidates, maximum)
        selections = {variant["name"]: select_portfolio(
            candidates, logp, candidate_ranks / rank_scale(maximum), predicted_index,
            previous, args.tickets, variant["index_weight"], variant["coverage_weight"], maximum,
            coverage=coverage)
            for variant in variants}
        strategy_inputs = {variant["name"]: (candidates, candidate_ranks, generation, variant["index_weight"] > 0)
                           for variant in variants}
        if include_uniform_coverage:
            uniform_candidates, uniform_ranks = uniform_proposals(
                maximum, known, args.proposal_count, seed=args.seed + index + 2_000_003)
            uniform_graph = CoveragePool(uniform_candidates, maximum)
            selections["uniform_coverage"] = select_portfolio(
                uniform_candidates, np.full(len(uniform_candidates), -math.log(math.comb(maximum, 5))),
                uniform_ranks / rank_scale(maximum), 0.5, previous, args.tickets, 0.0, 1.0,
                maximum, coverage=uniform_graph)
            strategy_inputs["uniform_coverage"] = (uniform_candidates, uniform_ranks,
                {"neural_raw_draws": 0, "neural_unique_unseen": 0, "uniform_fill": args.proposal_count}, False)
        actual = np.asarray(row.combination, dtype=int)
        target_log_probability = float(estimator.log_prob(
            records, [index], query[None, :], actual[None, None, :], [maximum])[0, 0])
        uniform_target_log_probability = -math.log(math.comb(maximum, 5))
        actual_index = float(row.normalized_rank)
        blocked = {combination for combination in known.seen if combination[-1] <= maximum}
        probabilities = uniform_hit_distribution(maximum, tuple(actual), excluded=blocked)
        available = math.comb(maximum, 5) - len(blocked)
        chance = {label: uniform_portfolio_probability(
            int(round(float(probabilities[minimum:].sum()) * available)), available, args.tickets)
            for minimum, label in ((3, "at_least_3"), (4, "at_least_4"), (5, "exact5"))}
        learned_hits = np.isin(candidates, actual).sum(axis=1)
        for name, (strategy_candidates, strategy_ranks, strategy_generation, index_used) in strategy_inputs.items():
            all_hits = (learned_hits if name != "uniform_coverage"
                        else np.isin(strategy_candidates, actual).sum(axis=1))
            choice = np.asarray(selections[name]["selected_indices"], dtype=int)
            hits = all_hits[choice]
            best = int(hits.max())
            rows[name][position] = {
                "index": index, "date": str(row.date.date()), "maximum": maximum, "strategy": name,
                "best_hits": best, "rank_one_hits": int(hits[0]),
                "exact3_tickets": int(np.count_nonzero(hits == 3)),
                "exact4_tickets": int(np.count_nonzero(hits == 4)),
                "exact5_tickets": int(np.count_nonzero(hits == 5)),
                "best_overlap_points": float(hits_to_points([best], args.hit_points)[0]),
                "rank_one_combination_index": int(strategy_ranks[choice[0]]),
                "index_head_used_for_selection": index_used,
                "proposal_source": "uniform" if name == "uniform_coverage" else "neural_uniform_mixture",
                "candidate_pool_best_hits": int(all_hits.max()),
                "uniform_future_coverage": float(selections[name]["uniform_future_coverage"]),
                "covered_outcomes": int(selections[name]["covered_outcomes"]),
                "predicted_index": predicted_index, "actual_index": actual_index,
                "target_log_probability": target_log_probability,
                "uniform_target_log_probability": uniform_target_log_probability,
                "index_direction_correct": _sign(predicted_index - previous) == _sign(actual_index - previous),
                "index_absolute_error": abs(predicted_index - actual_index),
                **strategy_generation, **{f"random_{name}_probability": value for name, value in chance.items()},
            }
    return {name: {"summary": summarize(records, args.tickets, args.proposal_count),
                   "per_draw": pd.DataFrame(records)} for name, records in rows.items()}


def rank_next(estimator, featurizer, draws, schedule, selected, args, deadline=None):
    from hybrid_selector import CoveragePool, select_portfolio

    date = (draws.date.iloc[-1] + pd.Timedelta(days=7) if args.next_date is None
            else pd.Timestamp(args.next_date).normalize())
    if pd.isna(date) or date <= draws.date.iloc[-1]:
        raise ValueError("Next date must follow the latest known record.")
    maximum = maximum_on_date(date, schedule)
    known = KnownHistory()
    for combination in draws.combination:
        known.append(combination)
    records = featurizer.transform(draws)
    query = featurizer.query(date, maximum, len(draws))
    candidates, ranks, generation = propose_candidates(
        estimator, records, len(draws), query, maximum, known,
        proposal_count=args.proposal_count, seed=args.seed + len(draws))
    logp = np.asarray(estimator.log_prob(records, [len(draws)], query[None, :],
                                        candidates[None, :, :], [maximum]))[0]
    predicted_index = float(estimator.predict_index(records, [len(draws)], query[None, :])[0])
    check_deadline(deadline)
    coverage = CoveragePool(candidates, maximum)
    selection = select_portfolio(candidates, logp, ranks / rank_scale(maximum), predicted_index,
                                 float(draws.normalized_rank.iloc[-1]), args.tickets,
                                 selected["index_weight"], selected["coverage_weight"], maximum,
                                 coverage=coverage)
    chosen = np.asarray(selection["selected_indices"], dtype=int)
    table = pd.DataFrame({"position": np.arange(1, args.tickets + 1), "rank": ranks[chosen],
                          "combination": [",".join(map(str, combination)) for combination in candidates[chosen]],
                          "model_log_probability": logp[chosen],
                          "selection_score": selection["selection_scores"],
                          "model_preference": selection["model_preferences"],
                          "index_bonus": selection["index_bonuses"],
                          "marginal_new_outcomes": selection["marginal_new_outcomes"],
                          "normalized_rank": ranks[chosen] / rank_scale(maximum),
                          "predicted_index": predicted_index, "date": str(date.date()), "maximum": maximum})
    return table, {"date": str(date.date()), "after_date": str(draws.date.iloc[-1].date()),
                   "date_assumed_weekly": args.next_date is None, "maximum": maximum,
                   "ticket_count": args.tickets, "proposal_count": args.proposal_count,
                   "strategy": selected, "predicted_index": predicted_index,
                   "covered_outcomes": int(selection["covered_outcomes"]),
                   "uniform_future_coverage": float(selection["uniform_future_coverage"]),
                   "coverage_note": "Exact fraction of all uniform possible future five-sets with at least four matches to one selected ticket; not a learned real-world probability. Future outcomes may repeat history.",
                   "rank_one_combination": table.combination.iloc[0],
                   "probability_note": "Model conditional likelihood is not demonstrated calibration to real draws.",
                   **generation}


def prepare(draws, schedule, args, model_metadata=None):
    boundary, stop, folds = split_plan(draws, args)
    variants = strategies(args)
    if args.next_date is not None:
        date = pd.Timestamp(args.next_date).normalize()
        if pd.isna(date) or date <= draws.date.iloc[-1]:
            raise ValueError("Next date must follow the latest known record.")
        maximum_on_date(date, schedule)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 2, "status": "not_trained", "training_was_run": False,
        "model": "Autoregressive learned legal combination generator, shared set encoder and auxiliary scalar index head",
        "selection_metric": "mean_best_overlap_points", "records": len(draws),
        "unique_combinations": int(draws.combination.nunique()), "data_sha256": fingerprint(draws),
        "first_date": str(draws.date.iloc[0].date()), "last_date": str(draws.date.iloc[-1].date()),
        "test_data_sha256": fingerprint(draws.iloc[boundary:stop]),
        "schedule": schedule, "hit_points": list(args.hit_points),
        "hit_points_note": "Initial transparent reward weights, not empirically established values.",
        "split": {"development_records": boundary, "test_records": stop - boundary,
                  "test_first_date": str(draws.date.iloc[boundary].date()),
                  "test_last_date": str(draws.date.iloc[stop - 1].date()),
                  "records_after_test": len(draws) - stop,
                  "validation_folds": [{"train_end_exclusive": start, "validation_end_exclusive": end}
                                       for start, end in folds]},
        "strategies_fixed_before_validation": variants,
        "test_only_baseline": "uniform_coverage: independent equally sized uniform unseen proposals, constant model scores, pure coverage selection; never used to choose the deployed strategy.",
        "selector_rules": {
            "model_preference": "sigmoid(log_model_probability + log(C(N,5)))",
            "index_bonus": "0.5 * Gaussian rank proximity (width 0.2) + 0.5 * smooth direction compatibility (width 0.1)",
            "score": "model_preference + index_weight * index_bonus + coverage_weight * newly covered winning five-sets / (1 + 5*(N-5))",
            "coverage_scope": "At least four common numbers with any selected ticket; all legal future outcomes, including repeated historical outcomes.",
            "interpretation": "Heuristic selection score; geometric uniform coverage is not a calibrated probability of a real future draw."},
        "training": {"latent": args.latent, "hidden": args.hidden, "l2": args.l2,
                     "index_loss_weight": args.index_loss_weight, "threads": args.threads,
                     "max_iterations_per_fit": args.max_iter, "max_seconds_per_fit": args.max_seconds,
                     "optimizer_fits": 4, "aggregate_optimizer_budget_seconds": args.max_seconds * 4,
                     "evaluation_seconds_per_phase": args.evaluation_seconds,
                     "max_total_seconds": args.max_total_seconds,
                     "budget_note": "Cooperative checks between fits/draws and optimizer evaluations; an already running operation may overrun. Incomplete runs are labeled explicitly.",
                     "warmup": args.warmup, "seed": args.seed},
        "proposal_generation": {"proposal_count": args.proposal_count, "ticket_count": args.tickets,
                                "neural_raw_fraction": _NEURAL_SHARE,
                                "uniform_fraction_minimum": 1 - _NEURAL_SHARE,
                                "duplicates_or_history_hits": "Fill uniformly without replacement.",
                                "target_inserted": False},
        "evaluation_note": "Chronological frozen-weight evaluation; only past actual records enter each prediction. Previously inspected test period is exploratory. All strategy variants share candidate pools.",
        "forecast_rule": "Five distinct numbers in the active pool; every recommended whole combination is distinct and absent from actual history.",
    }
    if model_metadata is not None:
        manifest["model_metadata"] = dict(model_metadata)
        manifest["model"] = model_metadata.get("description", manifest["model"])
    write_json(output / "preparation.json", manifest)
    return manifest


def old_comparison(manifest):
    path = Path("artifacts/set_overlap/report.json")
    if not path.exists():
        return None
    old = json.loads(path.read_text(encoding="utf-8"))
    for key in ("test_first_date", "test_last_date", "test_records"):
        if old.get("split", {}).get(key) != manifest["split"][key]:
            return None
    if (not isinstance(old.get("portfolio_test"), dict)
            or old["portfolio_test"].get("ticket_count") != manifest["proposal_generation"]["ticket_count"]):
        return None
    return {"label": "Previous overlap ranker and deterministic/random proposal generator; different architecture",
            "source": str(path), "same_test_dates": True, "results": old["portfolio_test"]}


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Total hybrid run time budget reached; computation is incomplete.")


def phase_deadline(args, deadline):
    return min(time.monotonic() + args.evaluation_seconds, deadline) if deadline is not None else time.monotonic() + args.evaluation_seconds


def train(draws, schedule, args, manifest, deadline=None, fit_factory=None):
    fit_estimator = fit_model if fit_factory is None else fit_factory
    boundary, stop, folds = split_plan(draws, args)
    variants = manifest["strategies_fixed_before_validation"]
    validation, totals = [], {variant["name"]: 0.0 for variant in variants}
    output = Path(args.output)
    def progress(stage):
        write_json(output / "progress.json", {"status": "incomplete", "stage": stage,
                                             "completed_validation": validation})
    progress("starting_validation")
    sample_total = 0
    for start, end in folds:
        print(f"Walidacja: jeden model na {start} rekordach; {end - start} rankingów, {len(variants)} strategii.", flush=True)
        check_deadline(deadline)
        estimator, featurizer = fit_estimator(draws.iloc[:start], args, deadline)
        evaluated = evaluate_strategies(estimator, featurizer, draws.iloc[:end], np.arange(start, end),
                                        variants, args, deadline=phase_deadline(args, deadline))
        validation.append({"train_records": start, "validation_records": end - start,
                           "optimizer": estimator.details(),
                           "strategies": {name: result["summary"] for name, result in evaluated.items()}})
        progress("validation_fold_completed")
        sample_total += end - start
        for name, result in evaluated.items():
            totals[name] += result["summary"]["mean_best_overlap_points"] * (end - start)
    mean_validation = {name: total / sample_total for name, total in totals.items()}
    selected = max(variants, key=lambda variant: mean_validation[variant["name"]])
    print(f"Wybrana strategia przed testem: {selected['name']}. Test: {stop - boundary} rankingów.", flush=True)
    progress("starting_test_fit")
    check_deadline(deadline)
    estimator, featurizer = fit_estimator(draws.iloc[:boundary], args, deadline)
    evaluated = evaluate_strategies(estimator, featurizer, draws, np.arange(boundary, stop), variants,
                                    args, deadline=phase_deadline(args, deadline), include_uniform_coverage=True)
    output = Path(args.output)
    test_result = evaluated[selected["name"]]
    test_result["per_draw"].to_csv(output / "backtest.csv", index=False)
    pd.concat([result["per_draw"] for result in evaluated.values()], ignore_index=True).to_csv(output / "ablations.csv", index=False)
    evaluation_metadata = {"schema_version": 2, "model": estimator, "featurizer": featurizer,
                           "train_records": boundary, "data_sha256": manifest["data_sha256"],
                           "selected_strategy": selected, "proposal_generation": manifest["proposal_generation"],
                           "seed": args.seed, "hit_points": list(args.hit_points)}
    if "model_metadata" in manifest:
        evaluation_metadata["model_metadata"] = manifest["model_metadata"]
    joblib.dump(evaluation_metadata, output / "evaluation_model.joblib")
    test_optimizer = estimator.details()
    progress("test_completed_starting_final_fit")
    print(f"Końcowy model: wszystkie {len(draws)} rekordów; strategia pozostaje {selected['name']}.", flush=True)
    check_deadline(deadline)
    final_model, final_features = fit_estimator(draws, args, deadline)
    ranking, prediction = rank_next(final_model, final_features, draws, schedule, selected, args, deadline)
    ranking_file = f"ranking{args.tickets}.csv"
    ranking.to_csv(output / ranking_file, index=False)
    joblib.dump({**evaluation_metadata, "model": final_model, "featurizer": final_features,
                 "train_records": len(draws), "draws": draws, "schedule": schedule}, output / "model.joblib")
    report = {**manifest, "status": "trained", "training_was_run": True,
              "validation": validation, "validation_mean_best_overlap_points": mean_validation,
              "selected_strategy": selected, "test": test_result["summary"],
              "test_ablation_strategies": {variant["name"]: evaluated[variant["name"]]["summary"] for variant in variants},
              "test_baselines": {"uniform_coverage": evaluated["uniform_coverage"]["summary"]},
              "test_ablation_note": "All predefined variants are reported. The test did not select the deployed strategy.",
              "test_optimizer": test_optimizer, "final_optimizer": final_model.details(),
              "old_system_comparison": old_comparison(manifest),
              "next_prediction": {**prediction, "ranking_file": ranking_file},
              "caution": "A finite proposal pool and a heuristic coverage selector do not guarantee optimal coverage or calibrated probabilities. No proof of absence of overfitting."}
    from ranking_export import save_hybrid_excel
    report["next_prediction"]["ranking_excel_file"] = "next_ranking.xlsx"
    save_hybrid_excel(ranking, output / "next_ranking.xlsx", report)
    write_json(output / "report.json", report)
    write_json(output / "progress.json", {"status": "complete", "stage": "artifacts_saved"})
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--train", action="store_true", help="Uruchom trening; bez flagi tylko sprawdzenie danych i plan.")
    result.add_argument("--data", type=Path, default=Path("tylkoexcel"))
    result.add_argument("--output", type=Path, default=Path("artifacts/set_hybrid"))
    result.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE)
    result.add_argument("--test-start-date", default="2019-09-21")
    result.add_argument("--test-end-date", default="2026-09-05")
    result.add_argument("--next-date")
    result.add_argument("--warmup", type=int, default=64)
    result.add_argument("--tickets", type=int, default=1000)
    result.add_argument("--proposal-count", type=int, default=4096)
    result.add_argument("--latent", type=int, default=12)
    result.add_argument("--hidden", type=int, default=24)
    result.add_argument("--l2", type=float, default=0.003)
    result.add_argument("--index-loss-weight", type=float, default=0.1)
    result.add_argument("--index-weights", type=float, nargs="+", default=[0.0, 0.15, 0.35])
    result.add_argument("--coverage-weight", type=float, default=1.0)
    result.add_argument("--hit-points", type=float, nargs=6, default=DEFAULT_POINTS)
    result.add_argument("--max-iter", type=int, default=250)
    result.add_argument("--max-seconds", type=float, default=40.0)
    result.add_argument("--evaluation-seconds", type=float, default=180.0)
    result.add_argument("--max-total-seconds", type=float, default=600.0)
    result.add_argument("--threads", type=int, default=4)
    result.add_argument("--seed", type=int, default=42)
    return result


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if not (1 <= args.tickets <= args.proposal_count) or min(args.max_iter, args.threads, args.latent, args.hidden) < 1 or args.seed < 0:
        argument_parser.error("Wymagane dodatnie rozmiary, proposal-count>=tickets i seed>=0.")
    numeric = [args.max_seconds, args.evaluation_seconds, args.max_total_seconds,
               args.l2, args.index_loss_weight, args.coverage_weight]
    if not np.isfinite(numeric).all() or min(numeric[:3]) <= 0 or min(numeric[3:]) < 0:
        argument_parser.error("Niepoprawne limity czasu lub współczynniki regularyzacji.")
    try:
        hits_to_points([0], args.hit_points)
        if max(args.hit_points) <= 0:
            raise ValueError("Co najmniej jedna nagroda musi być dodatnia.")
        strategies(args)
    except (ValueError, TypeError) as error:
        argument_parser.error(str(error))
    deadline = time.monotonic() + args.max_total_seconds
    with threadpool_limits(limits=args.threads):
        schedule = load_schedule(args.ranges)
        draws = load_draws(args.data, schedule=schedule)
        manifest = prepare(draws, schedule, args)
        print(f"Dane: {len(draws)}; test: {manifest['split']['test_records']}; wątki CPU: {args.threads}.", flush=True)
        if not args.train:
            print(f"Trening nie został uruchomiony: {args.output / 'preparation.json'}", flush=True)
            return manifest
        try:
            report = train(draws, schedule, args, manifest, deadline)
        except TimeoutError as error:
            progress_file = args.output / "progress.json"
            progress = json.loads(progress_file.read_text()) if progress_file.exists() else None
            write_json(args.output / "report.json", {**manifest, "status": "incomplete",
                       "training_was_run": True, "error": str(error), "progress": progress})
            raise
        summary = report["test"]
        print(f"Ranking {args.tickets}: 4+ w {summary['at_least_4_count']}/{summary['samples']}, "
              f"3+ w {summary['at_least_3_count']}/{summary['samples']}, "
              f"5 w {summary['exact5_count']}/{summary['samples']}. Raport: {args.output / 'report.json'}", flush=True)
        return report


if __name__ == "__main__":
    main()
