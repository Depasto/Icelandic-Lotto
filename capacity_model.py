"""Neural gates for whole-ticket features in a conditional choice experiment."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from shared_data import History


FEATURES = ("adjacent_pair", "spaced_triple", "pair_history", "recent_numbers")
CONTEXT = ("previous_index", "previous_direction", "sin52", "cos52", "pool")
L, R = np.asarray(list(combinations(range(5), 2))).T
A, B, C = np.asarray(list(combinations(range(5), 3))).T


def context_before(history: History, t, maximum):
    angle = 2 * np.pi * t / 52
    q = 0.5 if history.index is None else history.index
    return np.array([2 * q - 1, np.sign(history.change), np.sin(angle), np.cos(angle),
                     (maximum - 40) / 5])


def ticket_features(history: History, tickets, maximum):
    """Features of each legal candidate using only completed draws.

    Cyclic pair/triple rules are invariant under rotations of number labels.
    All numbers therefore have equal marginal probability under either isolated
    cyclic rule, despite a non-uniform distribution over winning five-sets.
    """
    x = np.asarray(tickets)
    if (x.ndim != 2 or x.shape[1] != 5 or x.dtype.kind not in "iu" or not 5 <= maximum <= 45
            or np.any(x < 1) or np.any(x > maximum) or np.any(np.diff(np.sort(x), axis=1) == 0)):
        raise ValueError("Expected five distinct numbers from the active pool per ticket.")
    x = x.astype(int) - 1
    i, j = x[:, L], x[:, R]
    distance = np.abs(i - j)
    pair = ((distance == 1) | (distance == maximum - 1)).any(axis=1)
    a, b, c = x[:, A], x[:, B], x[:, C]
    # One of the three is a midpoint on the circle, in either orientation.
    triple = (((a + b - 2*c) % maximum == 0) | ((a + c - 2*b) % maximum == 0)
              | ((b + c - 2*a) % maximum == 0)).any(axis=1)
    memory = history.pairs[i, j] / np.sqrt(4 + history.pair_variance[i, j])
    recent = history.recent[x] / np.sqrt(4 + history.recent_variance[x])
    return np.column_stack((2 * pair - 1, 2 * triple - 1,
                            np.clip(memory.sum(axis=1) / np.sqrt(10), -3, 3),
                            np.clip(recent.sum(axis=1) / np.sqrt(5), -3, 3)))


def _unpack(theta, inputs, features, width):
    offset = width * inputs
    end = offset + width
    return (theta[:offset].reshape(inputs, width), theta[offset:end],
            theta[end:-features].reshape(width, features), theta[-features:])


def _forward(theta, ctx, features, width):
    w, b, out, bias = _unpack(theta, ctx.shape[1], features, width)
    h = np.tanh(ctx @ w + b)
    return h, h @ out + bias


def _objective(theta, ctx, x, target, width, penalty):
    h, gates = _forward(theta, ctx, x.shape[-1], width)
    logp = log_softmax(np.einsum("tkf,tf->tk", x, gates), axis=1)
    labels = (np.arange(len(target)), target)
    loss = -logp[labels].sum() + 0.5 * penalty * (theta @ theta)
    residual = np.exp(logp)
    residual[labels] -= 1
    dg = np.einsum("tk,tkf->tf", residual, x)
    out = _unpack(theta, ctx.shape[1], x.shape[-1], width)[2]
    dh = (dg @ out.T) * (1 - h*h)
    grad = np.r_[(ctx.T @ dh).ravel(), dh.sum(axis=0), (h.T @ dg).ravel(), dg.sum(axis=0)]
    return float(loss), grad + penalty * theta


@dataclass
class TicketGates:
    """Width zero is a static linear control on exactly the same features."""
    width: int
    seed: int = 42
    penalty: float = 6.0

    def fit(self, ctx, x, target):
        if (self.width < 0 or self.penalty <= 0 or x.ndim != 3 or not len(x)
                or ctx.ndim != 2 or len(ctx) != len(x) or target.shape != (len(x),)
                or target.dtype.kind not in "iu" or (target < 0).any() or (target >= x.shape[1]).any()
                or not np.isfinite(x).all() or not np.isfinite(ctx).all()):
            raise ValueError("Invalid training data or gate configuration.")
        rng = np.random.default_rng(self.seed)
        first = rng.normal(0, 1 / np.sqrt(ctx.shape[1]), self.width * ctx.shape[1])
        theta = np.r_[first, np.zeros(self.width + (self.width + 1) * x.shape[-1])]
        result = minimize(_objective, theta, args=(ctx, x, target, self.width, self.penalty),
                          jac=True, method="L-BFGS-B", options={"maxiter": 1800, "ftol": 1e-9})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"Gate fitting failed: {result.message}")
        self.iterations_ = result.nit
        self.converged_ = result.success
        self.theta_ = result.x
        self.features_ = x.shape[-1]
        self.inputs_ = ctx.shape[1]
        return self

    def gates(self, ctx):
        if ctx.ndim != 2 or ctx.shape[1] != self.inputs_:
            raise ValueError("Context width changed.")
        return _forward(self.theta_, ctx, self.features_, self.width)[1]

    def scores(self, ctx, x):
        return np.einsum("tkf,tf->tk", x, self.gates(ctx))
