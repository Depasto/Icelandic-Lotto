"""Out-of-fold training of conditional gates for the shared number scorer."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from feature_context import compare_effects
from feature_inversion import feature_effects, neutral_values
from hybrid_model import check_deadline
from shared_data import FEATURES
from shared_model import _fit, _validation
from shared_network import _distribution, _eligible, _targets, log_prob


CONTEXT = ("bias", "previous_index", "previous_half", "previous_change",
           "previous_direction", "pool", "mean_exposure", "conflict_share", "agreement_share")
CONTROLS = ("uniform", "network", "static")
PENALTY = 1.0  # Applied to the sum of prediction losses, not their mean.


def context_names(feature_names):
    """Keep only the context channels whose inputs are available."""
    required = {"previous_index": "previous_index", "previous_half": "previous_index",
                "previous_change": "previous_change", "previous_direction": "previous_direction",
                "mean_exposure": "exposure"}
    return tuple(name for name in CONTEXT if name not in required or required[name] in feature_names)


def build_context(x, maxima, effects, feature_names=FEATURES):
    """One bounded context vector per feature, computed entirely before the draw."""
    norms, active, _, conflict, agreement = compare_effects(effects)
    others = np.maximum(1, active.sum(axis=1, keepdims=True) - 1)
    names = context_names(feature_names)
    values = {"bias": np.ones(len(x)), "pool": (maxima - 40) / 8}
    for key in ("previous_index", "previous_change", "previous_direction"):
        if key in feature_names:
            values[key] = x[:, 0, feature_names.index(key)]
    if "previous_index" in values:
        values["previous_half"] = np.where(values["previous_index"] < 0, -1., 1.)
    if "exposure" in feature_names:
        exposure = x[:, :, feature_names.index("exposure")]
        valid = np.arange(45) < maxima[:, None]
        values["mean_exposure"] = 2 * np.where(valid, exposure, 0).sum(axis=1) / maxima - 1
    common = np.column_stack([values[name] for name in names[:-2]])
    context = np.empty((*active.shape, len(names)))
    context[:, :, :-2] = common[:, None, :]
    context[:, :, -2] = conflict.sum(axis=2) / others
    context[:, :, -1] = agreement.sum(axis=2) / others
    return context, norms


def multipliers(context, weights):
    return 2 * np.tanh(np.einsum("tfc,fc->tf", context, weights))


def apply_gates(original, effects, gates):
    """At all ones reproduce the network, at one zero reproduce that ablation."""
    return original + np.einsum("tf,tfn->tn", gates - 1, effects)


def _objective(theta, context, original, effects, valid, indices):
    weights = theta.reshape(context.shape[1:])
    gates = multipliers(context, weights)
    logits = apply_gates(original, effects, gates)
    log_z, residual = _distribution(logits, valid, marginals=True)
    nll = (log_z - np.take_along_axis(logits, indices, axis=1).sum(axis=1)).sum()
    residual[np.arange(len(logits))[:, None], indices] -= 1
    d_gate = np.einsum("tn,tfn->tf", residual, effects)
    d_input = d_gate * (2 - 0.5 * gates ** 2)
    gradient = np.einsum("tf,tfc->fc", d_input, context)
    return float(nll + 0.5 * PENALTY * (theta @ theta)), gradient.ravel() + PENALTY * theta


def _learn(context, original, effects, maxima, targets, deadline):
    valid = _eligible(maxima, len(context), 45)
    indices = _targets(targets, valid)

    def objective(theta):
        check_deadline(deadline)
        return _objective(theta, context, original, effects, valid, indices)

    # At zero the layer suppresses each individual effect. The shared residual
    # from interactions stays fixed, exactly as in the one-at-a-time diagnostic.
    result = minimize(objective, np.zeros(np.prod(context.shape[1:])), jac=True,
                      method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Gate training failed: {result.message}")
    return result.x.reshape(context.shape[1:]), int(result.nit)


@dataclass
class GatedModel:
    network: object
    reference: np.ndarray
    weights: np.ndarray
    static_weights: np.ndarray
    details: dict
    feature_names: tuple = FEATURES

    def predict(self, x, maxima):
        x = np.asarray(x, dtype=float)
        maxima = np.asarray(maxima)
        if x.shape != (len(x), 45, len(self.reference)) or maxima.shape != (len(x),):
            raise ValueError("Provide 45 rows with the training feature width and one pool size per date.")
        original, effects = feature_effects(self.network, x, maxima, self.reference)
        context, norms = build_context(x, maxima, effects, self.feature_names)
        gates = multipliers(context, self.weights)
        static = multipliers(context[:, :, :1], self.static_weights)
        scores = {"gated": apply_gates(original, effects, gates),
                  "network": original, "uniform": np.zeros_like(original),
                  "static": apply_gates(original, effects, static)}
        return scores, gates, norms


def base_iterations(x, maxima, targets, warmup, threads, seed, deadline):
    """Choose a longer fit only if the existing shared-model screen supports it."""
    if len(x) // 2 <= warmup:
        return 1
    uniform = log_prob(np.zeros((len(x), 45)), maxima, targets)
    selected, _ = _validation(x, maxima, targets, uniform, len(x), warmup, threads, seed, deadline)
    return max(1, selected["deployed_iteration"])


def fit_gated(x, maxima, targets, *, warmup=64, threads=1, seed=42, deadline=None,
              frozen_iterations=None, fixed_steps=None, feature_names=None):
    """Train gates on three later blocks scored by earlier versions of the base net."""
    end = len(x)
    if not 1 <= warmup <= end - 4 or len(maxima) != end or len(targets) != end:
        raise ValueError("Need aligned input and at least four training draws after warmup.")
    if fixed_steps is not None and (frozen_iterations is not None or fixed_steps < 1):
        raise ValueError("A fixed training budget must be positive and excludes frozen_iterations.")
    if feature_names is None:
        feature_names = FEATURES + tuple(f"extra_{i}" for i in range(x.shape[2] - len(FEATURES)))
    feature_names = tuple(feature_names)
    if len(feature_names) != x.shape[2] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Supply one distinct feature name per input column.")
    edges = np.linspace(warmup, end, 5, dtype=int)
    steps_for_prefix = []

    def base(stop):
        check_deadline(deadline)
        if fixed_steps is not None:
            iterations = fixed_steps
        elif stop == end and frozen_iterations is not None:
            iterations = frozen_iterations
        else:
            iterations = base_iterations(x[:stop], maxima[:stop], targets[:stop],
                                         warmup, threads, seed, deadline)
        steps_for_prefix.append(iterations)
        net = _fit(x, maxima, targets, warmup, stop, iterations, threads, seed, deadline)
        return net, neutral_values(x[warmup:stop], maxima[warmup:stop], feature_names)

    blocks = []
    for start, stop in zip(edges[1:-1], edges[2:]):
        net, ref = base(start)
        blocks.append(feature_effects(net, x[start:stop], maxima[start:stop], ref))
    original, effects = (np.concatenate(parts) for parts in zip(*blocks))
    later = slice(edges[1], end)
    context, _ = build_context(x[later], maxima[later], effects, feature_names)
    inputs = (original, effects, maxima[later], targets[later], deadline)
    weights, steps = _learn(context, *inputs)
    static_weights, static_steps = _learn(context[:, :, :1], *inputs)
    net, ref = base(end)
    details = {"training_stop": end, "warmup": warmup, "inner_boundaries": edges.tolist(),
               "gate_samples": len(context), "base_iterations": steps_for_prefix[-1],
               "inner_iterations": steps_for_prefix[:-1], "gate_iterations": steps,
               "static_iterations": static_steps, "penalty": PENALTY, "context": context_names(feature_names),
               "parameters": int(weights.size), "static_parameters": int(static_weights.size)}
    return GatedModel(net, ref, weights, static_weights, details, feature_names)
