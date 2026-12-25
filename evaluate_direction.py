"""Ocena kierunku istniejącego modelu na jego zapisanym okresie testowym."""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model import fit_model, load_draws, make_model


STATES = {-1: "spada", 0: "podobna", 1: "rosnie"}


def direction_labels(changes, threshold):
    values = np.asarray(changes, dtype=float)
    if not np.isfinite(threshold) or threshold < 0 or not np.isfinite(values).all():
        raise ValueError("Zmiany muszą być skończone, próg skończony i nieujemny.")
    return np.where(values > threshold + 1e-12, 1,
                    np.where(values < -threshold - 1e-12, -1, 0))


def direction_metrics(actual_changes, predicted_changes, threshold):
    truth = direction_labels(actual_changes, threshold)
    predicted = direction_labels(predicted_changes, threshold)
    if truth.ndim != 1 or truth.shape != predicted.shape or not len(truth):
        raise ValueError("Wymagane dwa niepuste wektory jednakowej długości.")
    confusion = [[int(np.sum((truth == a) & (predicted == p))) for p in STATES] for a in STATES]
    by_state, recalls = {}, []
    for code, name in STATES.items():
        actual_count = int(np.sum(truth == code))
        predicted_count = int(np.sum(predicted == code))
        correct = int(np.sum((truth == code) & (predicted == code)))
        recall = correct / actual_count if actual_count else None
        if recall is not None:
            recalls.append(recall)
        by_state[name] = {"actual_count": actual_count, "predicted_count": predicted_count,
                          "correct": correct, "recall": recall,
                          "precision": correct / predicted_count if predicted_count else None}
    return {"samples": len(truth), "correct": int(np.sum(truth == predicted)),
            "accuracy": float(np.mean(truth == predicted)),
            "balanced_accuracy_on_present_classes": float(np.mean(recalls)),
            "confusion_actual_rows_predicted_columns": confusion,
            "class_order": list(STATES.values()), "by_state": by_state}


def evaluate(data, artifacts, thresholds=(0, 0.02, 0.05, 0.1)):
    artifacts = Path(artifacts)
    report = json.loads((artifacts / "report.json").read_text(encoding="utf-8"))
    table = pd.read_csv(artifacts / "backtest.csv")
    draws = load_draws(data, report["data"]["fixed_maximum_override"], report["data"]["schedule"])
    indices = draws.index[draws.date.isin(pd.to_datetime(table.date))].to_numpy()
    if len(indices) != len(table) or not np.array_equal(indices, np.arange(indices[0], indices[0] + len(indices))):
        raise ValueError("Dane nie odpowiadają ciągłemu okresowi zapisanego testu.")
    np.testing.assert_array_equal(draws.date.iloc[indices].to_numpy(), pd.to_datetime(table.date).to_numpy())
    np.testing.assert_allclose(draws.normalized_rank.iloc[indices], table.actual_normalized_rank, atol=1e-12)
    # Z końcowego pakietu odczytujemy tylko seed. Jego sieć zna już test, więc jej
    # prognoz NIE wolno używać do oceny. Odtwarzamy sieć sprzed testu.
    seed = joblib.load(artifacts / "model.joblib")["seed"]
    x = np.asarray([date.toordinal() for date in draws.date], dtype=float)
    y = draws.normalized_rank.to_numpy()
    split = int(indices[0])
    model = make_model(report["evaluation"]["selected_parameters"], seed)
    counts = np.asarray([math.comb(int(n), 5) for n in draws.maximum], dtype=float)
    warnings = fit_model(model, x[:split], y[:split], counts[:split])
    raw = model.predict(x[indices])
    np.testing.assert_allclose(raw, table.raw_function_prediction, atol=1e-10)
    previous_actual = y[indices - 1]
    actual_change = y[indices] - previous_actual
    changes = {
        "final_prediction_vs_last_actual": table.predicted_normalized_rank.to_numpy() - previous_actual,
        "raw_prediction_vs_last_actual": raw - previous_actual,
        "curve_direction": raw - model.predict(x[indices - 1]),
        "historical_median_vs_last_actual": table.historical_median_normalized_rank.to_numpy() - previous_actual,
    }
    summary = {
        "test_start": str(table.date.iloc[0]), "test_end": str(table.date.iloc[-1]), "samples": len(table),
        "value_definition": "lexicographic combination rank normalized to 0..1 in the range valid on each draw date",
        "similarity_definition": "absolute change <= threshold of full normalized scale",
        "primary_method": "final_prediction_vs_last_actual" if report.get("schema_version", 0) >= 5 else "curve_direction",
        "primary_threshold": 0.0,
        "primary_success_rule": "correct sign of change; magnitude ignored; for the points model the forecast is compared to the last actual value; curve direction is reported separately",
        "curve_direction_definition": "F(test date) - F(previous actual draw date); frozen training-only model",
        "fit_warnings": warnings,
        "limitations": ["Ocena zapisanego modelu bez ponownego wyboru parametrów na teście.",
                        "Ten okres testowy był już oglądany. Wyniki są eksploracyjne.",
                        "Podobny indeks nie oznacza podobnych pięciu liczb.",
                        "Progi pokazano równolegle; nie wybrano najlepszego po wyniku testu."],
        "thresholds": {},
    }
    details = pd.DataFrame({"date": table.date, "maximum": table.maximum,
                            "previous_actual_value": previous_actual,
                            "actual_value": y[indices], "actual_change": actual_change})
    for name, delta in changes.items():
        details[name + "_change"] = delta
    for threshold in thresholds:
        key = f"{threshold:g}"
        summary["thresholds"][key] = {name: direction_metrics(actual_change, delta, threshold)
                                      for name, delta in changes.items()}
        details["actual_state_" + key] = [STATES[int(v)] for v in direction_labels(actual_change, threshold)]
        for name, delta in changes.items():
            details[name + "_state_" + key] = [STATES[int(v)] for v in direction_labels(delta, threshold)]
    (artifacts / "direction_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    details.to_csv(artifacts / "direction_backtest.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "tylkoexcel")
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0, 0.02, 0.05, 0.1])
    args = parser.parse_args()
    report = evaluate(args.data, args.artifacts, args.thresholds)
    for threshold, methods in report["thresholds"].items():
        print(f"Próg podobieństwa: {float(threshold):.0%}")
        for name, result in methods.items():
            print(f"  {name}: {result['correct']}/{result['samples']} = {result['accuracy']:.2%}")


if __name__ == "__main__":
    main()
