"""Summaries of the gates actually applied to active feature effects."""

import numpy as np
import pandas as pd

from feature_context import MIN_NORM, _groups, _means
from feature_inversion import LABELS


def _gate_values(gates, norms, shape):
    gates, norms = np.asarray(gates, dtype=float), np.asarray(norms, dtype=float)
    if gates.shape != shape or norms.shape != shape:
        raise ValueError(f"Gates and effect norms must both have shape {shape}.")
    if not np.isfinite(gates).all() or not np.isfinite(norms).all() or np.any(norms < 0):
        raise ValueError("Gates must be finite and effect norms finite and nonnegative.")
    return gates, norms, norms > MIN_NORM


def _history(draws, indices):
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or np.any(indices < 2) or np.any(indices >= len(draws))
            or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("Require increasing indices with two observed predecessors.")
    indices = indices.astype(int)
    dates = pd.to_datetime(draws.date.iloc[indices])
    maxima = draws.maximum.iloc[indices].to_numpy(dtype=int)
    previous = draws.normalized_rank.iloc[indices - 1].to_numpy(dtype=float)
    earlier = draws.normalized_rank.iloc[indices - 2].to_numpy(dtype=float)
    if (not dates.is_monotonic_increasing or dates.duplicated().any() or dates.isna().any()
            or np.any((maxima < 5) | (maxima > 45)) or not np.isfinite([previous, earlier]).all()):
        raise ValueError("Invalid dates, pools or observed indices.")
    direction = np.where(previous > earlier, "up", np.where(previous < earlier, "down", "equal"))
    return indices, dates, maxima, previous, direction


def summarize_gates(draws, indices, gates, norms, period):
    """Count active effects by gate range and known conditions at forecast time."""
    indices, _, maxima, previous, direction = _history(draws, indices)
    gates, _, active = _gate_values(gates, norms, (len(indices), len(LABELS)))
    half = np.where(previous < 0.5, "lower", "upper")
    frames = []
    for context, value, mask in _groups(maxima, half, direction):
        used = mask[:, None] & active
        frames.append(pd.DataFrame({
            "feature": list(LABELS), "label": list(LABELS.values()), "period": period,
            "context": context, "value": value, "samples": int(mask.sum()),
            "active": used.sum(axis=0), "mean_gate": _means(gates, used),
            "reversed_count": (used & (gates < -0.1)).sum(axis=0),
            "muted_count": (used & (np.abs(gates) <= 0.1)).sum(axis=0),
            "attenuated_count": (used & (gates > 0.1) & (gates <= 1)).sum(axis=0),
            "amplified_count": (used & (gates > 1)).sum(axis=0),
        }))
    return pd.concat(frames, ignore_index=True)


def next_gate_table(gates, norms):
    """Show every gate, distinguishing zero feature effects from muted gates."""
    gates, norms, active = _gate_values(gates, norms, (len(LABELS),))
    return pd.DataFrame({"feature": list(LABELS), "label": list(LABELS.values()),
                         "active": active, "gate": gates, "effect_norm": norms})


def gate_trace(draws, indices, gates, norms, period):
    """One row per forecast date and feature with its pre-draw context."""
    indices, dates, maxima, previous, direction = _history(draws, indices)
    t, f = len(indices), len(LABELS)
    gates, norms, active = _gate_values(gates, norms, (t, f))
    return pd.DataFrame({
        "index": np.repeat(indices, f),
        "date": np.repeat(dates.dt.strftime("%Y-%m-%d").to_numpy(), f),
        "maximum": np.repeat(maxima, f), "previous_index": np.repeat(previous, f),
        "previous_direction": np.repeat(direction, f), "period": period,
        "feature": np.tile(list(LABELS), t), "label": np.tile(list(LABELS.values()), t),
        "active": active.ravel(), "gate": gates.ravel(), "effect_norm": norms.ravel(),
    })
