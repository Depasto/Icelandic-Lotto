"""Punkty za kierunek i odległość indeksu względem liczby kombinacji."""

import math

import numpy as np
from scipy.special import expit


def point_scores(actual_ranks, predicted_ranks, maxima, previous_values,
                 direction_points=20.0, value_points=80.0):
    actual = np.asarray(actual_ranks, dtype=float)
    predicted = np.asarray(predicted_ranks, dtype=float)
    maxima = np.asarray(maxima, dtype=int)
    previous = np.asarray(previous_values, dtype=float)
    if actual.ndim != 1 or not len(actual) or any(v.shape != actual.shape for v in [predicted, maxima, previous]):
        raise ValueError("Wymagane niepuste wektory jednakowej długości.")
    if not all(np.isfinite(v).all() for v in [actual, predicted, previous]):
        raise ValueError("Wartości muszą być skończone.")
    if direction_points < 0 or value_points <= 0 or not np.isfinite([direction_points, value_points]).all():
        raise ValueError("Niepoprawne wagi punktacji.")
    if np.any(maxima < 5):
        raise ValueError("Pula musi zawierać co najmniej 5 liczb.")
    counts = np.asarray([math.comb(int(n), 5) for n in maxima], dtype=float)
    if any(np.any((v < 0) | (v >= counts) | (v != np.rint(v))) for v in [actual, predicted]):
        raise ValueError("Indeksy muszą być całkowite i mieścić się w zakresie kombinacji.")
    scales = np.maximum(1, counts - 1)
    def signs(delta):
        return np.where(delta > 1e-12, 1, np.where(delta < -1e-12, -1, 0))
    correct = signs(actual / scales - previous) == signs(predicted / scales - previous)
    error = np.abs(predicted - actual) / counts
    direction = direction_points * correct
    value = value_points * (1 - error)
    return {"direction_correct": correct, "error_fraction_of_combinations": error,
            "direction_points": direction, "value_points": value,
            "total_points": direction + value, "exact_match": actual == predicted}


def score_summary(scores):
    return {"mean_points": float(np.mean(scores["total_points"])),
            "mean_direction_points": float(np.mean(scores["direction_points"])),
            "mean_value_points": float(np.mean(scores["value_points"])),
            "direction_accuracy": float(np.mean(scores["direction_correct"])),
            "correct_directions": int(np.sum(scores["direction_correct"])),
            "exact_matches": int(np.sum(scores["exact_match"])),
            "samples": len(scores["total_points"])}


def mixed_loss(prediction, targets, distance_weights, direction_weight=0.2,
               value_weight=0.8, temperature=0.05):
    """Gładkie przybliżenie utraty punktów; zwraca stratę i gradient po prognozie.

    Poprzedni rzeczywisty wynik jest znany podczas prognozowania kolejnego kroku.
    Pierwsza obserwacja nie ma etykiety kierunku. Nie przycinamy prognozy w stracie.
    """
    error = prediction - targets
    epsilon = 1e-4
    smooth_abs = np.sqrt(error ** 2 + epsilon ** 2)
    loss = value_weight * float(np.mean(distance_weights * (smooth_abs - epsilon)))
    gradient = value_weight * distance_weights * error / smooth_abs / len(error)
    delta = np.diff(targets)
    active = np.abs(delta) > 1e-12
    if direction_weight and np.any(active):
        indices = np.flatnonzero(active) + 1
        true_sign = np.sign(delta[active])
        margin = true_sign * (prediction[indices] - targets[indices - 1]) / temperature
        probability = expit(margin)
        loss += direction_weight * float(np.mean(1 - probability))
        gradient[indices] -= direction_weight * true_sign * probability * (1 - probability) / (temperature * len(indices))
    return loss, gradient
