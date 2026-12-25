"""Neuronowa funkcja całej historii: rośnie, spada, stała; odcinki sklejane przez całkowanie."""

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from number_ranges import DEFAULT_SCHEDULE, load_schedule, maximum_on_date
from spline_network import SplineNetwork
from scoring import point_scores, score_summary


def rank_combination(numbers, maximum=45):
    """Indeks leksykograficzny od zera, zgodny z itertools.combinations."""
    values = tuple(sorted(numbers))
    if len(values) != 5 or len(set(values)) != 5:
        raise ValueError("Kombinacja musi zawierać pięć różnych liczb.")
    if any(not isinstance(v, (int, np.integer)) or not 1 <= v <= maximum for v in values):
        raise ValueError(f"Liczby muszą być całkowite, z zakresu 1–{maximum}.")
    rank, previous = 0, 0
    for i, value in enumerate(values):
        for skipped in range(previous + 1, value):
            rank += math.comb(maximum - skipped, 4 - i)
        previous = value
    return rank


def unrank_combination(rank, maximum=45):
    if not isinstance(rank, (int, np.integer)) or not 0 <= rank < math.comb(maximum, 5):
        raise ValueError("Indeks kombinacji poza zakresem.")
    result, candidate = [], 1
    for remaining in range(4, -1, -1):
        while rank >= math.comb(maximum - candidate, remaining):
            rank -= math.comb(maximum - candidate, remaining)
            candidate += 1
        result.append(candidate)
        candidate += 1
    return result


def load_draws(folder, maximum=None, schedule=None, strict_unique=False):
    if maximum is not None and maximum < 5:
        raise ValueError("maximum musi wynosić co najmniej 5.")
    if schedule is None:
        schedule = load_schedule()
    paths = sorted(Path(folder).rglob("*.xlsx"))
    if not paths:
        raise ValueError(f"Brak plików XLSX w {folder}.")
    records = []
    for path in paths:
        frame = pd.read_excel(path)
        if frame.shape[1] < 2:
            raise ValueError(f"{path}: wymagane kolumny daty i kombinacji.")
        for row_number, row in enumerate(frame.itertuples(index=False, name=None), 2):
            try:
                raw_date = row[0]
                date = (pd.Timestamp(raw_date) if isinstance(raw_date, (pd.Timestamp, datetime))
                        else pd.to_datetime(str(raw_date), format="%d.%m.%Y"))
                if pd.isna(date):
                    raise ValueError("Brak daty.")
                tokens = str(row[1]).split(",")
                if not all(re.fullmatch(r"\s*\d+\s*", token) for token in tokens):
                    raise ValueError("Niepoprawny zapis kombinacji.")
                combination = tuple(sorted(int(token) for token in tokens))
                draw_maximum = maximum if maximum is not None else maximum_on_date(date, schedule)
                rank = rank_combination(combination, draw_maximum)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, wiersz {row_number}: {error}") from error
            records.append({"date": date.normalize(), "combination": combination, "rank": rank,
                            "maximum": draw_maximum,
                            "normalized_rank": rank / rank_scale(draw_maximum)})
    draws = pd.DataFrame(records).drop_duplicates(["date", "combination"])
    if draws["date"].duplicated().any():
        raise ValueError("Sprzeczne kombinacje dla tej samej daty.")
    if strict_unique and draws["combination"].duplicated().any():
        raise ValueError("Powtórzona kombinacja w różnych datach: naruszenie reguły bez powtórzeń.")
    return draws.sort_values("date").reset_index(drop=True)


def rank_scale(maximum):
    return max(1, math.comb(int(maximum), 5) - 1)


def make_model(parameters, seed):
    return SplineNetwork(seed=seed, **parameters)


def fit_model(estimator, x, y, combination_counts=None):
    estimator.fit(x, y, combination_counts=combination_counts)
    return [] if estimator.converged_ else [estimator.optimizer_message_]


def network_details(estimator):
    return estimator.details()


def rounded_ranks(predictions, maximum):
    return np.clip(np.rint(predictions), 0, math.comb(maximum, 5) - 1).astype(int)


def unused_rank(prediction, used, maximum=45):
    """Najbliższy niewykorzystany indeks; przy remisie wybieramy mniejszy."""
    count = math.comb(maximum, 5)
    if len(used) >= count:
        raise ValueError("Wszystkie kombinacje zostały już wykorzystane.")
    center = int(rounded_ranks([prediction], maximum)[0])
    for distance in range(len(used) + 1):
        for candidate in (center - distance, center + distance):
            if 0 <= candidate < count and candidate not in used:
                return candidate
    raise ValueError("Brak dostępnej kombinacji.")


def exclude_history(predictions, ranks, target_indices, maximum):
    return np.asarray([unused_rank(value, set(map(int, ranks[:i])), maximum)
                       for value, i in zip(predictions, target_indices)])


def metrics(actual, predicted, maximum):
    predicted = rounded_ranks(predicted, maximum)
    hits = [len(set(unrank_combination(int(a), maximum)) &
                set(unrank_combination(int(p), maximum))) for a, p in zip(actual, predicted)]
    return {"rank_mae": float(np.mean(np.abs(actual - predicted))),
            "mean_hits": float(np.mean(hits)),
            "exact_matches": int(np.sum(np.asarray(actual) == predicted)),
            "hit_histogram": {str(n): hits.count(n) for n in range(6)}}


def used_ranks(combinations, maximum):
    # Ten sam zestaw ma różne indeksy w różnych pulach. Przekodowujemy zestawy.
    return {rank_combination(c, maximum) for c in combinations if max(c) <= maximum}


def decode_predictions(predictions, draws, target_indices):
    predictions, target_indices = list(predictions), list(target_indices)
    if len(predictions) != len(target_indices):
        raise ValueError("Liczba prognoz musi odpowiadać indeksom celów.")
    cache = {int(draws.maximum.iloc[i]): set() for i in target_indices}
    result = np.empty(len(predictions), dtype=int)
    cursor = 0
    combinations = list(draws.combination)
    for position in sorted(range(len(target_indices)), key=lambda j: target_indices[j]):
        i = target_indices[position]
        while cursor < i:
            combination = combinations[cursor]
            for maximum, used in cache.items():
                if max(combination) <= maximum:
                    used.add(rank_combination(combination, maximum))
            cursor += 1
        maximum = int(draws.maximum.iloc[i])
        result[position] = unused_rank(float(predictions[position]) * rank_scale(maximum), cache[maximum], maximum)
    return result


def regime_metrics(draws, target_indices, predictions):
    actual = draws.iloc[target_indices]
    predicted_combinations = [unrank_combination(int(rank), int(maximum))
                              for rank, maximum in zip(predictions, actual.maximum)]
    hits = [len(set(a).intersection(p)) for a, p in zip(actual.combination, predicted_combinations)]
    errors = [abs(float(a) - int(p) / rank_scale(int(maximum)))
              for a, p, maximum in zip(actual.normalized_rank, predictions, actual.maximum)]
    by_range = {}
    for maximum in sorted(actual.maximum.unique()):
        mask = actual.maximum.to_numpy() == maximum
        by_range[str(maximum)] = {**metrics(actual[mask]["rank"].to_numpy(),
                                           np.asarray(predictions)[mask], int(maximum)),
                                 "samples": int(mask.sum()),
                                 "normalized_rank_mae": float(np.mean(np.asarray(errors)[mask]))}
    return {"normalized_rank_mae": float(np.mean(errors)),
            "mean_hits": float(np.mean(hits)),
            "exact_matches": hits.count(5),
            "hit_histogram": {str(n): hits.count(n) for n in range(6)}, "by_range": by_range}


def random_expectations(draws, target_indices):
    with_replacement_hits, with_replacement_exact = [], []
    unused_hits, unused_exact = [], []
    for i in target_indices:
        maximum = int(draws.maximum.iloc[i])
        count = math.comb(maximum, 5)
        actual = set(draws.combination.iloc[i])
        previous = {c for c in draws.combination.iloc[:i] if max(c) <= maximum}
        removed_hits = sum(len(actual.intersection(c)) for c in previous)
        with_replacement_hits.append(25 / maximum)
        with_replacement_exact.append(1 / count)
        unused_hits.append((5 * math.comb(maximum - 1, 4) - removed_hits) / (count - len(previous)))
        unused_exact.append(0.0 if draws.combination.iloc[i] in previous else 1 / (count - len(previous)))
    return {
        "uniform_random_expectation": {"mean_hits": float(np.mean(with_replacement_hits)),
                                       "mean_exact_match_probability": float(np.mean(with_replacement_exact))},
        "uniform_unused_expectation": {"mean_hits": float(np.mean(unused_hits)),
                                       "mean_exact_match_probability": float(np.mean(unused_exact))},
    }


def predict_next(bundle, next_date=None):
    last_date = pd.Timestamp(bundle["last_date"])
    date = last_date + pd.Timedelta(days=7) if next_date is None else pd.Timestamp(next_date).normalize()
    if pd.isna(date) or date <= last_date:
        raise ValueError("Data prognozy musi być późniejsza niż ostatnie losowanie.")
    maximum = bundle["fixed_maximum"]
    if maximum is None:
        maximum = maximum_on_date(date, bundle["schedule"])
    used = used_ranks(bundle["combinations"], maximum)
    raw = float(bundle["model"].predict([date.toordinal()])[0])
    rank = unused_rank(raw * rank_scale(maximum), used, maximum)
    return {"date": str(date.date()), "date_assumed_weekly": next_date is None,
            "after_date": str(last_date.date()), "maximum": maximum, "rank": rank,
            "normalized_rank": rank / rank_scale(maximum),
            "combination": unrank_combination(rank, maximum),
            "excluded_historical_combinations": len(used),
            "normalized_change_from_last": rank / rank_scale(maximum) - float(bundle["history"][-1])}


def save_function_artifacts(estimator, draws, next_prediction, output):
    from scipy.integrate import cumulative_trapezoid
    import matplotlib.pyplot as plt

    first = draws.date.iloc[0].toordinal()
    last = pd.Timestamp(next_prediction["date"]).toordinal()
    joins = np.arange(first, last + 1e-8, estimator.period_unit)
    grid = np.unique(np.concatenate([np.linspace(first, last, max(1000, 8 * len(draws))), joins]))
    dates = pd.Timestamp("1970-01-01") + pd.to_timedelta(grid - pd.Timestamp("1970-01-01").toordinal(), unit="D")
    prediction = estimator.predict(grid)
    parts = estimator.components(grid)
    curve = pd.DataFrame({"date": dates, "date_ordinal": grid, "function": prediction,
                          "first_derivative_per_day": estimator.derivative(grid, 1),
                          "second_derivative_per_day_squared": estimator.derivative(grid, 2),
                          "state": estimator.states(grid),
                          "integral_from_start": cumulative_trapezoid(prediction, grid, initial=0), **parts})
    curve.to_csv(output / "function.csv", index=False)
    boundaries = np.unique(np.concatenate([joins, [last]]))
    start_values = estimator.predict(boundaries[:-1])
    slopes = estimator.derivative(boundaries[:-1])
    state_names = {-1: "spada", 0: "stala", 1: "rosnie"}
    segments = pd.DataFrame({
        "start": [str(pd.Timestamp.fromordinal(int(v)).date()) for v in boundaries[:-1]],
        "end": [str(pd.Timestamp.fromordinal(int(v)).date()) for v in boundaries[1:]],
        "start_ordinal": boundaries[:-1], "end_ordinal": boundaries[1:],
        "start_value": start_values, "slope_per_day": slopes,
        "intercept_for_ordinal_date": start_values - slopes * boundaries[:-1],
        "state": [state_names[int(np.sign(v))] for v in slopes],
    })
    segments.to_csv(output / "segments.csv", index=False)
    (output / "function.json").write_text(json.dumps(estimator.function_spec(), indent=2, ensure_ascii=False), encoding="utf-8")
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    axes[0].scatter(draws.date, draws.normalized_rank, s=9, alpha=0.45, label="Dane")
    axes[0].plot(dates, parts["global"], label="Poziom i trend globalny", linestyle="--")
    axes[0].plot(dates, prediction, label="Cała funkcja neuronowa", linewidth=1)
    axes[0].set(title="Funkcja wyuczona na całej historii — wykres dopasowania, nie testu", ylabel="Wartość (skala 0–1)")
    for name, component in parts.items():
        if name != "global":
            axes[1].plot(dates, component, label=name, linewidth=1)
    axes[1].set(ylabel="Składowe lokalne / okresowe")
    axes[2].plot(dates, curve.first_derivative_per_day, label="Pierwsza pochodna", color="tab:blue")
    second = axes[2].twinx()
    second.step(dates, curve.state, where="post", color="tab:orange", alpha=0.35, label="Stan")
    axes[2].set(ylabel="Pierwsza pochodna / dzień")
    second.set_yticks([-1, 0, 1], labels=["spada", "stała", "rośnie"])
    second.set_ylabel("Stan odcinka")
    second.legend(loc="upper right")
    axes[3].plot(dates, curve.integral_from_start, label="Całka funkcji od początku historii")
    axes[3].set(xlabel="Data", ylabel="Wartość × dni")
    for axis in axes:
        axis.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "function.png", dpi=150)
    plt.close(fig)


def run(folder, output, maximum=None, seed=42,
        schedule_path=DEFAULT_SCHEDULE, next_date=None, direction_points=20.0, value_points=80.0):
    if direction_points < 0 or value_points <= 0 or not np.isfinite([direction_points, value_points]).all():
        raise ValueError("Niepoprawne wagi punktacji.")
    schedule = load_schedule(schedule_path)
    draws = load_draws(folder, maximum, schedule)
    if len(draws) < 80:
        raise ValueError("Potrzeba co najmniej 80 poprawnych losowań.")
    values = draws["normalized_rank"].to_numpy(dtype=float)
    maxima = draws["maximum"].to_numpy(dtype=int)
    counts = np.asarray([math.comb(int(n), 5) for n in maxima], dtype=float)
    x = np.asarray([date.toordinal() for date in draws.date], dtype=float)
    y = values
    split = int(len(y) * 0.8)
    candidates = []
    for smoothness in (1e-5, 1e-3):
        for periodic_count in (0, 3):
            parameters = {"knots": (4, 8, 16), "width": 4, "smoothness": smoothness,
                          "weight_decay": 1e-3, "periodic_count": periodic_count, "period_unit": 7.0,
                          "objective": "points", "direction_weight": direction_points / (direction_points + value_points),
                          "value_weight": value_points / (direction_points + value_points), "max_iter": 5000}
            errors, fit_warnings = [], []
            for train, validation in TimeSeriesSplit(n_splits=3).split(x[:split]):
                estimator = make_model(parameters, seed)
                fit_warnings.extend(fit_model(estimator, x[train], y[train], counts[train]))
                indices = validation
                predicted = decode_predictions(estimator.predict(x[validation]), draws, indices)
                scores = point_scores(draws["rank"].iloc[indices], predicted, maxima[indices],
                                      values[indices - 1], direction_points, value_points)
                errors.append(float(np.mean(scores["total_points"])))
            candidates.append({"parameters": parameters, "fold_points": errors,
                               "mean_points": float(np.mean(errors)), "fit_warnings": fit_warnings})
    best = max(candidates, key=lambda item: item["mean_points"])
    estimator = make_model(best["parameters"], seed)
    evaluation_warnings = fit_model(estimator, x[:split], y[:split], counts[:split])
    target_indices = np.arange(split, len(draws))
    raw_prediction = estimator.predict(x[split:])
    prediction = decode_predictions(raw_prediction, draws, target_indices)
    baseline_values = {
        "previous": values[target_indices - 1],
        "historical_mean": np.asarray([values[:i].mean() for i in target_indices]),
        "historical_median": np.asarray([np.median(values[:i]) for i in target_indices]),
    }
    baselines = {name: decode_predictions(predicted, draws, target_indices)
                 for name, predicted in baseline_values.items()}
    results = {"model": regime_metrics(draws, target_indices, prediction)}
    results["model"]["raw_function_mae"] = float(np.mean(np.abs(raw_prediction - y[split:])))
    results["model"]["predictions_outside_zero_one"] = int(np.sum((raw_prediction < 0) | (raw_prediction > 1)))
    results.update({name: regime_metrics(draws, target_indices, predicted)
                    for name, predicted in baselines.items()})
    results.update(random_expectations(draws, target_indices))
    point_results = {}
    for name, predicted in {"model": prediction, **baselines}.items():
        scores = point_scores(draws["rank"].iloc[target_indices], predicted, maxima[target_indices],
                              values[target_indices - 1], direction_points, value_points)
        point_results[name] = score_summary(scores)
    curve_changes = raw_prediction - estimator.predict(x[target_indices - 1])
    true_changes = values[target_indices] - values[target_indices - 1]
    curve_correct = np.sign(np.round(curve_changes, 12)) == np.sign(np.round(true_changes, 12))
    seen = set()
    repeated = []
    for row in draws.itertuples():
        if row.combination in seen:
            repeated.append({"date": str(row.date.date()), "combination": list(row.combination)})
        seen.add(row.combination)
    train_ranges = sorted(set(map(int, maxima[:split])))
    test_ranges = sorted(set(map(int, maxima[target_indices])))
    report = {
        "schema_version": 5,
        "seed": seed,
        "scoring": {"direction_points": direction_points, "value_points": value_points,
                    "maximum_points": direction_points + value_points,
                    "formula": "direction_points * correct_sign + value_points * (1 - abs(predicted_rank - actual_rank) / C(N,5))",
                    "direction_reference": "last actual normalized rank",
                    "training": "smooth approximation of direction reward and normalized absolute error; exact score used for validation and test"},
        "function_rules": {"local_equation": "F(t) = F(t_i) + slope_i * (t - t_i)",
                           "states": ["rising", "falling", "constant"],
                           "continuity": "values continuous; slopes may jump at segment boundaries",
                           "slope_units": "normalized combination rank per day",
                           "second_derivative": "zero inside each segment; undefined at slope jumps",
                           "historical_window": None},
        "model": network_details(estimator),
        "data": {"draws": len(draws), "first_date": str(draws.date.iloc[0].date()),
                 "last_date": str(draws.date.iloc[-1].date()), "fixed_maximum_override": maximum,
                 "schedule": schedule,
                 "draws_by_range": {str(n): int((maxima == n).sum()) for n in sorted(set(maxima))},
                 "repeated_historical_combinations": repeated,
                 "gap_days_max": int(draws.date.diff().dt.days.max())},
        "evaluation": {"protocol": "chronological extrapolation; f(date) fitted to first 80% and frozen over final 20%; exclusion and baselines use observed past",
                       "combination_rule": "five distinct numbers; historical combinations excluded by set identity across ranges",
                       "training_samples": split, "test_samples": len(y) - split,
                       "test_start": str(draws.date.iloc[split].date()),
                       "training_ranges": train_ranges, "test_ranges": test_ranges,
                       "unseen_test_ranges": sorted(set(test_ranges) - set(train_ranges)),
                       "selection_metric": "mean_points (maximize)", "candidates": candidates,
                       "selected_parameters": best["parameters"], "fit_warnings": evaluation_warnings,
                       "train_normalized_rank_mae_raw": float(np.mean(np.abs(y[:split] - estimator.predict(x[:split])))),
                       "test": results, "point_scores": point_results,
                       "curve_direction_accuracy": float(np.mean(curve_correct)),
                       "curve_correct_directions": int(np.sum(curve_correct))},
        "limitations": [
            "Normalizacja indeksu według liczby dostępnych kombinacji nie gwarantuje porównywalności dynamiki między zakresami.",
            "Odległość indeksów nie mierzy liczby wspólnych liczb; pochodna indeksu jest cechą kodowania.",
            "Wynik testu nie gwarantuje przewidywalności ani braku przeuczenia.",
            "Ten okres testowy wykorzystano już do oceny poprzednich modeli; potrzebne są nowe dane do niezależnego potwierdzenia wyników.",
            "Sieć uczy się jednej funkcji daty, bez okna poprzednich wyników. Poza treningiem jest to ekstrapolacja.",
            "Wykryte okresy są kandydatami na reguły, nie dowodem ich trwałości; wybiera je wyłącznie historia treningowa.",
            "Historia zawiera powtórzenia. Zgodnie z decyzją użytkownika pozostają w danych, lecz prognozy nadal je wykluczają.",
        ],
    }
    table = pd.DataFrame({"date": draws.date.iloc[target_indices].to_numpy(),
                          "maximum": maxima[target_indices],
                          "actual_rank": draws["rank"].iloc[target_indices].to_numpy(),
                          "actual_normalized_rank": y[split:], "raw_function_prediction": raw_prediction,
                          "predicted_rank": prediction})
    table["predicted_normalized_rank"] = [int(p) / rank_scale(int(n))
                                          for p, n in zip(prediction, table.maximum)]
    table["actual_combination"] = [",".join(map(str, c)) for c in draws.combination.iloc[target_indices]]
    table["predicted_combination"] = [",".join(map(str, unrank_combination(int(p), int(n))))
                                       for p, n in zip(prediction, table.maximum)]
    for name, column in point_scores(draws["rank"].iloc[target_indices], prediction, maxima[target_indices],
                                     values[target_indices - 1], direction_points, value_points).items():
        table[name] = column
    for name, predicted in baselines.items():
        table[name + "_rank"] = predicted
        table[name + "_normalized_rank"] = [int(p) / rank_scale(int(n))
                                              for p, n in zip(predicted, table.maximum)]

    # Dopiero po ocenie model produkcyjny uczy się z całej historii.
    final_warnings = fit_model(estimator, x, y, counts)
    report["final_model"] = {**network_details(estimator), "fit_warnings": final_warnings}
    bundle = {"schema_version": 5, "model": estimator,
              "fixed_maximum": maximum, "schedule": schedule,
              "history": values, "historical_maxima": maxima,
              "combinations": list(draws.combination), "last_date": str(draws.date.iloc[-1].date()),
              "seed": seed, "model_type": "three_state_integrated_spline_network",
              "exclude_historical_combinations": True}
    report["next_prediction"] = predict_next(bundle, next_date)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "backtest.csv", index=False)
    joblib.dump(bundle, output / "model.joblib")
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(12, 4))
    axis.plot(table.date, table.actual_normalized_rank, label="Rzeczywisty indeks / maksimum indeksu", alpha=0.65)
    axis.plot(table.date, table.predicted_normalized_rank, label="Ekstrapolacja funkcji neuronowej")
    axis.plot(table.date, table.historical_mean_normalized_rank, label="Średnia historyczna", linestyle="--")
    axis.set(xlabel="Data", ylabel="Indeks znormalizowany (0–1)", title="Test chronologiczny z historycznymi zakresami liczb")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "backtest.png", dpi=150)
    plt.close(fig)
    save_function_artifacts(estimator, draws, report["next_prediction"], output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "tylkoexcel")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--maximum", type=int, default=None,
                        help="Jawne nadpisanie historii: jeden stały zakres dla wszystkich dat.")
    parser.add_argument("--ranges", type=Path, default=DEFAULT_SCHEDULE,
                        help="Harmonogram historycznych zakresów JSON.")
    parser.add_argument("--next-date", default=None,
                        help="Data prognozy RRRR-MM-DD; domyślnie 7 dni po ostatniej obserwacji.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--direction-points", type=float, default=20.0)
    parser.add_argument("--value-points", type=float, default=80.0)
    args = parser.parse_args()
    try:
        report = run(args.data, args.output, args.maximum, args.seed,
                     args.ranges, args.next_date, args.direction_points, args.value_points)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"model": report["model"], "data": report["data"], "test": report["evaluation"]["test"],
                      "point_scores": report["evaluation"]["point_scores"],
                      "next_prediction": report["next_prediction"]}, indent=2, ensure_ascii=False))
    print(f"Raport, prognozy, model i wykres: {args.output}")


if __name__ == "__main__":
    main()
