"""Separate pre-draw agreement of feature effects from their realized log gains."""

import numpy as np
import pandas as pd


MIN_NORM = 1e-10
GAIN_TOLERANCE = 1e-12


def _ratio(total, counts):
    return np.divide(total, counts, out=np.full(counts.shape, np.nan), where=counts > 0)


def _means(values, mask):
    return _ratio(np.where(mask, values, 0).sum(axis=0), mask.sum(axis=0))


def _groups(maxima, half, direction):
    yield "all", "all", np.ones(len(maxima), dtype=bool)
    for key, values in (("pool", maxima), ("previous_half", half),
                        ("previous_direction", direction)):
        for value in np.unique(values):
            yield key, str(value), values == value


def _pair_summary(ids, names, mask, valid, cosine, conflict, aligned, gains, signs, a, b):
    active = valid & mask[:, None]
    opposed = conflict & mask[:, None]
    counts = active.sum(axis=0)
    n_opposed = opposed.sum(axis=0)
    n_aligned = (aligned & mask[:, None]).sum(axis=0)
    sa, sb = signs[:, a], signs[:, b]
    return pd.DataFrame({
        "feature_a": ids[a], "label_a": names[a], "feature_b": ids[b], "label_b": names[b],
        "samples": int(mask.sum()), "active": counts,
        "conflicts": n_opposed, "conflict_rate": _ratio(n_opposed, counts),
        "aligned": n_aligned, "aligned_rate": _ratio(n_aligned, counts),
        "mixed": counts - n_opposed - n_aligned,
        "mean_cosine": _means(cosine, active),
        "opposite_rate": _means(sa * sb < 0, active),
        "mean_gain_a": _means(gains[:, a], active), "mean_gain_b": _means(gains[:, b], active),
        "conflict_mean_gain_a": _means(gains[:, a], opposed),
        "conflict_mean_gain_b": _means(gains[:, b], opposed),
        "a_helps_b_hurts": (opposed & (sa > 0) & (sb < 0)).sum(axis=0),
        "b_helps_a_hurts": (opposed & (sb > 0) & (sa < 0)).sum(axis=0),
        "both_help": (opposed & (sa > 0) & (sb > 0)).sum(axis=0),
        "neither_helps": (opposed & (sa < 0) & (sb < 0)).sum(axis=0),
        "conflict_ties": (opposed & ((sa == 0) | (sb == 0))).sum(axis=0),
    })


def compare_effects(effects):
    """Compare pre-draw changes in scores with ineligible numbers already masked."""
    norms = np.linalg.norm(effects, axis=2)
    active = norms > MIN_NORM
    unit = np.divide(effects, norms[:, :, None], out=np.zeros_like(effects),
                     where=active[:, :, None])
    cosine = np.clip(unit @ unit.transpose(0, 2, 1), -1.0, 1.0)
    diagonal = np.arange(effects.shape[1])
    cosine[:, diagonal, diagonal] = 0.0
    # Unit-vector scaling can move an exact half by a few floating-point ulps.
    threshold = 0.5 - 8 * np.finfo(float).eps
    return norms, active, cosine, cosine <= -threshold, cosine >= threshold


def analyze_context(draws, indices, effects, gains, flip_vs_off, labels):
    """Summarize supplied feature effects on a single chronological period.

    Effects are centered full-minus-neutral logits. Cosines compare only numbers
    available on each date. Gains and flip_vs_off are realized log probability
    changes from the neutral variant. Neither determines the context or conflict.
    Rates and means omit inactive rows and are undefined without observations.
    For a conflict, neither_helps counts strict losses for both features.
    conflict_ties counts cases with either realized gain within tolerance of zero.
    """
    ids, names = np.array(list(labels)), np.array(list(labels.values()))
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or np.any(indices < 2) or np.any(indices >= len(draws))
            or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("Provide increasing draw indices with two observed predecessors.")
    indices = indices.astype(int)
    t, f = len(indices), len(ids)
    effects, gains, flip_vs_off = (np.asarray(x, dtype=float) for x in (effects, gains, flip_vs_off))
    if (f < 2 or effects.shape != (t, f, 45) or gains.shape != (t, f)
            or flip_vs_off.shape != (t, f)):
        raise ValueError("Need effects[T,F,45] and two gain matrices[T,F] for the ordered labels.")
    maxima = draws.maximum.iloc[indices].to_numpy(dtype=int)
    dates = pd.to_datetime(draws.date.iloc[indices])
    previous = draws.normalized_rank.iloc[indices - 1].to_numpy(dtype=float)
    earlier = draws.normalized_rank.iloc[indices - 2].to_numpy(dtype=float)
    if (np.any((maxima < 5) | (maxima > 45)) or not dates.is_monotonic_increasing
            or dates.duplicated().any() or dates.isna().any()
            or not np.isfinite([previous, earlier]).all()):
        raise ValueError("Invalid pool, dates or historical ranks.")
    half = np.where(previous < 0.5, "lower", "upper")
    direction = np.where(previous > earlier, "up", np.where(previous < earlier, "down", "equal"))

    effects = np.where(np.arange(45) < maxima[:, None, None], effects, 0.0)
    if not np.isfinite(effects).all() or not np.isfinite([gains, flip_vs_off]).all():
        raise ValueError("Effects of eligible numbers and log gains must be finite.")
    _, active, cosine, conflict, aligned = compare_effects(effects)
    signs = np.where(np.abs(gains) <= GAIN_TOLERANCE, 0, np.sign(gains))
    a, b = np.triu_indices(f, k=1)
    valid = active[:, a] & active[:, b]
    contexts, pairs, pair_contexts = [], None, []
    for context, value, mask in _groups(maxima, half, direction):
        used = mask[:, None] & active
        n = used.sum(axis=0)
        helps = (used & (signs > 0)).sum(axis=0)
        contexts.append(pd.DataFrame({
            "feature": ids, "label": names, "context": context, "value": value,
            "samples": int(mask.sum()), "active": n, "helps": helps,
            "hurts": (used & (signs < 0)).sum(axis=0), "ties": (used & (signs == 0)).sum(axis=0),
            "help_rate": _ratio(helps, n), "mean_gain": _means(gains, used),
            "mean_flip_vs_off": _means(flip_vs_off, used),
        }))
        summary = _pair_summary(ids, names, mask, valid, cosine[:, a, b], conflict[:, a, b],
                                aligned[:, a, b], gains, signs, a, b)
        if context == "all":
            pairs = summary
        else:
            pair_contexts.append(summary.assign(context=context, value=value))

    outcomes = np.where(active, np.where(signs > 0, "help", np.where(signs < 0, "hurt", "tie")),
                        "inactive")
    conflict_ids, conflict_cosines = [], []
    for row, feature in np.ndindex(t, f):
        opposing = conflict[row, feature]
        conflict_ids.append(",".join(ids[opposing]))
        conflict_cosines.append(",".join(f"{v:.6f}" for v in cosine[row, feature, opposing]))
    by_date = pd.DataFrame({
        "index": np.repeat(indices, f), "date": np.repeat(dates.dt.strftime("%Y-%m-%d").to_numpy(), f),
        "maximum": np.repeat(maxima, f), "previous_index": np.repeat(previous, f),
        "previous_half": np.repeat(half, f), "previous_direction": np.repeat(direction, f),
        "feature": np.tile(ids, t), "label": np.tile(names, t), "active": active.ravel(),
        "gain": gains.ravel(), "flip_vs_off": flip_vs_off.ravel(), "outcome": outcomes.ravel(),
        "conflicts": conflict.sum(axis=2).ravel(), "aligned": aligned.sum(axis=2).ravel(),
        "conflict_features": conflict_ids, "conflict_cosines": conflict_cosines,
    })
    return {"contexts": pd.concat(contexts, ignore_index=True), "pairs": pairs,
            "by_date": by_date, "pair_contexts": pd.concat(pair_contexts, ignore_index=True)}
