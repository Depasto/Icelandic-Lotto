"""A shared scorer for numbers, conditioned on selecting exactly five of them.

Each subset has weight equal to the product of its five member weights.
The normalizer and inclusion marginals are exact, without enumerating sets
or sampling negative examples. Features are supplied separately for each
eligible number and only the history preceding a target may be used.
"""

from numbers import Integral
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _eligible(maxima, rows, width):
    pools = np.asarray(maxima)
    if pools.ndim == 0:
        pools = np.full(rows, pools.item())
    if (pools.shape != (rows,) or pools.dtype.kind not in "iu" or
            np.any(pools < 5) or np.any(pools > width)):
        raise ValueError("Provide one legal pool size per observation.")
    return np.arange(width)[None, :] < pools[:, None]


def _targets(targets, valid):
    values = np.asarray(targets)
    if (values.shape != (len(valid), 5) or values.dtype.kind not in "iu"
            or np.any(values < 1) or np.any(values > valid.sum(axis=1, keepdims=True))
            or np.any(np.diff(np.sort(values, axis=1), axis=1) == 0)):
        raise ValueError("Each observation requires five distinct numbers from its pool.")
    return values.astype(np.int64) - 1


def _scores(logits, maxima):
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2 or not (5 <= scores.shape[1] <= 45) or not len(scores):
        raise ValueError("Expected a nonempty matrix of logits with 5 to 45 columns.")
    valid = _eligible(maxima, *scores.shape)
    if not np.isfinite(scores[valid]).all():
        raise ValueError("Eligible logits must be finite.")
    return scores, valid


def _exclusive_sum(values):
    result = np.empty_like(values)
    result[:, 0] = 0.0
    np.cumsum(values[:, :-1], axis=1, out=result[:, 1:])
    return result


def _distribution(scores, valid, marginals):
    """e_k of a prefix sums all products with each possible last element."""
    masked = np.where(valid, scores, -np.inf)
    shift = masked.max(axis=1, keepdims=True)
    weights = np.exp(masked - shift)
    # left[k][t,i] = e_k of the weights strictly before i in row t.
    left = [1.0]
    for _ in range(4):
        left.append(_exclusive_sum(weights * left[-1]))
    z = (weights * left[4]).sum(axis=1)
    if np.any(z <= 0):
        raise FloatingPointError("The score range exceeds the precision of the subset normalizer.")
    log_z = np.log(z) + 5.0 * shift[:, 0]
    if not marginals:
        return log_z, None
    # Including i requires four other numbers split across its two sides.
    others = left[4].copy()
    right = 1.0
    for k in range(1, 5):
        right = _exclusive_sum((weights * right)[:, ::-1])[:, ::-1]
        others += left[4 - k] * right
    return log_z, weights * others / z[:, None]


def log_partition(logits, maxima):
    """Log normalizer for each row of eligible five-subset scores."""
    return _distribution(*_scores(logits, maxima), marginals=False)[0]


def inclusion_probabilities(logits, maxima):
    """Per-number inclusion probabilities. Each row sums to five."""
    return _distribution(*_scores(logits, maxima), marginals=True)[1]


def log_prob(logits, maxima, targets):
    """Joint log probability of one unordered, one-based five-set per row."""
    scores, valid = _scores(logits, maxima)
    indices = _targets(targets, valid)
    log_z, _ = _distribution(scores, valid, marginals=False)
    return np.take_along_axis(scores, indices, axis=1).sum(axis=1) - log_z


class _TimeLimit(Exception):
    pass


class SharedNumberNetwork:
    """One small tanh network for all numbers, with no number-specific weights."""

    def __init__(self, hidden=6, l2=0.01, seed=42, threads=1):
        self.hidden = _integer(hidden, "hidden")
        self.seed = _integer(seed, "seed", minimum=0)
        self.threads = _integer(threads, "threads")
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative.")
        self.l2 = float(l2)

    @staticmethod
    def _features(X, maxima):
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 3 or x.shape[1] != 45 or not x.shape[0] or not x.shape[2]:
            raise ValueError("Expected features shaped [observations, 45, features].")
        valid = _eligible(maxima, len(x), 45)
        x = np.where(valid[:, :, None], x, 0.0)
        if not np.isfinite(x).all():
            raise ValueError("Eligible features must be finite.")
        return x, valid

    def _initialize(self, width):
        self.feature_count_ = width
        rng = np.random.default_rng(self.seed)
        weights = rng.normal(0.0, 1.0 / np.sqrt(width), (width, self.hidden))
        # A zero output layer starts at exactly uniform probabilities.
        self.theta_ = np.concatenate((weights.ravel(), np.zeros(2 * self.hidden)))

    def _forward(self, theta, x, valid):
        weights, bias, output = np.split(theta, [-2 * self.hidden, -self.hidden])
        hidden = np.tanh(x @ weights.reshape(-1, self.hidden) + bias)
        bounded = np.tanh((hidden @ output) / 2.0)
        mean = (bounded * valid).sum(axis=1) / valid.sum(axis=1)
        scores = 2.0 * (bounded - mean[:, None]) * valid
        return scores, hidden, bounded

    def logits(self, X, maxima, theta=None):
        x, valid = self._features(X, maxima)
        if not hasattr(self, "theta_") or x.shape[-1] != self.feature_count_:
            raise ValueError("Fit the network with the same feature width before prediction.")
        parameters = self.theta_ if theta is None else np.asarray(theta, dtype=np.float64)
        if parameters.shape != self.theta_.shape or not np.isfinite(parameters).all():
            raise ValueError("Invalid parameter checkpoint.")
        with threadpool_limits(limits=self.threads):
            return self._forward(parameters, x, valid)[0]

    def _objective(self, theta, x, valid, indices):
        scores, hidden, bounded = self._forward(theta, x, valid)
        log_z, inclusion = _distribution(scores, valid, marginals=True)
        nll = np.mean(log_z - np.take_along_axis(scores, indices, axis=1).sum(axis=1))
        loss = nll + 0.5 * self.l2 * (theta @ theta)
        # d log Z / d score_i = Pr(i is included). The residuals sum to
        # zero in each pool, so centering the scores leaves them unchanged.
        inclusion[np.arange(len(x))[:, None], indices] -= 1.0
        draw = inclusion * (1.0 - bounded ** 2) / len(x)
        doutput = np.einsum("tn,tnh->h", draw, hidden)
        dhidden = draw[:, :, None] * theta[-self.hidden:] * (1.0 - hidden ** 2)
        dbias = dhidden.sum(axis=(0, 1))
        dweights = x.reshape(-1, self.feature_count_).T @ dhidden.reshape(-1, self.hidden)
        gradient = np.concatenate((dweights.ravel(), dbias, doutput)) + self.l2 * theta
        return float(loss), gradient

    def fit(self, X, maxima, targets, max_iter=40, checkpoints=(1, 3, 8, 20, 40),
            max_seconds=20):
        """Store accepted iterates. Checkpoint selection belongs to validation."""
        self.max_iter_ = _integer(max_iter, "max_iter", minimum=0)
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive.")
        requested = {_integer(k, "checkpoint", minimum=0) for k in checkpoints}
        requested = {k for k in requested if k <= self.max_iter_} | {0, self.max_iter_}
        x, valid = self._features(X, maxima)
        indices = _targets(targets, valid)
        self._initialize(x.shape[-1])
        self.snapshots_ = {0: self.theta_.copy()}
        self.iterations_, self.evaluations_ = 0, 0
        self.converged_, self.timed_out_ = False, False
        self.optimizer_message_ = "Uniform initialization only."
        self.training_samples_ = len(x)
        start = time.monotonic()

        def objective(theta):
            if self.evaluations_ and time.monotonic() - start >= max_seconds:
                raise _TimeLimit
            loss, gradient = self._objective(theta, x, valid, indices)
            self.evaluations_ += 1
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError("Non-finite training loss or gradient.")
            return loss, gradient

        def accepted(theta):
            self.iterations_ += 1
            self.theta_ = theta.copy()
            if self.iterations_ in requested:
                self.snapshots_[self.iterations_] = self.theta_.copy()

        if self.max_iter_:
            with threadpool_limits(limits=self.threads):
                try:
                    result = minimize(objective, self.theta_, method="L-BFGS-B", jac=True,
                                      callback=accepted, options={"maxiter": self.max_iter_,
                                                                  "ftol": 1e-10, "gtol": 1e-7})
                    self.optimizer_message_ = str(result.message)
                    self.converged_ = bool(result.success)
                    if self.converged_:
                        for k in requested:
                            if k > self.iterations_:
                                self.snapshots_[k] = self.theta_.copy()
                    elif self.iterations_ < self.max_iter_:
                        raise RuntimeError(f"Training stopped early: {result.message}")
                except _TimeLimit:
                    self.timed_out_ = True
                    self.optimizer_message_ = "Time limit reached. Retained last accepted iterate."
        self.snapshots_[self.iterations_] = self.theta_.copy()
        self.elapsed_seconds_ = time.monotonic() - start
        return self

    def details(self):
        return {
            "architecture": "Shared tanh scorer for each eligible number, conditioned on set size 5",
            "feature_count": self.feature_count_, "hidden": self.hidden,
            "parameters": int(self.theta_.size), "l2_sum_squared": self.l2,
            "training_samples": self.training_samples_, "iterations": self.iterations_,
            "max_iterations": self.max_iter_, "evaluations": self.evaluations_,
            "converged": self.converged_, "timed_out": self.timed_out_,
            "optimizer_message": self.optimizer_message_, "elapsed_seconds": self.elapsed_seconds_,
            "checkpoints": sorted(self.snapshots_), "threads": self.threads, "seed": self.seed,
        }
