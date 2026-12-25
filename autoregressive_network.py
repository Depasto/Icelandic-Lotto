"""Learn a normalized distribution over canonical five-number combinations.

A shared Deep Sets encoder pools all earlier records at several time scales.
The decoder predicts sorted numbers successively, with masks enforcing legality.
Its combinatorial baseline is uniform over complete sets when residual logits
are zero. A jointly trained index head is a separate numerical indicator.
"""

import math
import time
from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from model import rank_combination, rank_scale


class _TimeBudgetReached(Exception):
    pass


class _NonFiniteEvaluation(Exception):
    pass


def _integer(value, name, minimum=1, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f"Invalid integer {name}.")
    return int(value)


@lru_cache(maxsize=1)
def _combination_log_counts():
    """Log number of legal completions after choosing each number at each step."""
    result = np.full((46, 5, 45), -np.inf)
    for maximum in range(5, 46):
        for step in range(5):
            remaining = 4 - step
            for value in range(1, maximum - remaining + 1):
                result[maximum, step, value - 1] = math.log(math.comb(maximum - value, remaining))
    result.setflags(write=False)
    return result


class AutoregressiveSetNetwork:
    def __init__(self, latent=12, hidden=24, l2=0.003, index_loss_weight=0.1,
                 max_iter=250, max_seconds=40.0, threads=4, seed=42):
        self.latent = _integer(latent, "latent")
        self.hidden = _integer(hidden, "hidden")
        self.max_iter = _integer(max_iter, "max_iter")
        self.threads = _integer(threads, "threads")
        self.seed = _integer(seed, "seed", minimum=0)
        if (not np.isfinite([l2, index_loss_weight, max_seconds]).all()
                or l2 < 0 or index_loss_weight < 0 or max_seconds <= 0):
            raise ValueError("Regularization and index weight must be nonnegative; time budget must be positive.")
        self.l2 = float(l2)
        self.index_loss_weight = float(index_loss_weight)
        self.max_seconds = float(max_seconds)

    def _initialize(self, record_width, query_width=3):
        self.record_width_ = _integer(record_width, "record_width")
        self.query_width_ = _integer(query_width, "query_width")
        if self.query_width_ != 3:
            raise ValueError("Queries require three features.")
        self.context_width_ = 4 * self.latent + self.query_width_
        # A fixed reference cannot disclose any later record's date. It cancels
        # in weighted means unless the fixed numerical guard is reached.
        self.date_reference_ = 1.0
        self.date_exponent_clip_ = 60.0
        self.date_scales_ = (4.0, 16.0)
        self.shapes_ = {
            "encoder_weight": (self.record_width_, self.latent),
            "encoder_bias": (self.latent,),
            "context_weight": (self.context_width_, self.hidden),
            "prefix_weight": (45, self.hidden),
            "step_weight": (5, self.hidden),
            "decoder_bias": (self.hidden,),
            "output_weight": (self.hidden, 45),
            "output_bias": (45,),
            "index_weight": (self.context_width_,),
            "index_bias": (1,),
        }
        self.slices_ = {}
        rng = np.random.default_rng(self.seed)
        arrays, offset = [], 0
        for name, shape in self.shapes_.items():
            size = math.prod(shape)
            self.slices_[name] = slice(offset, offset + size)
            offset += size
            if name.endswith("bias"):
                values = np.zeros(size)
            else:
                scale = (0.05 if name in ("output_weight", "index_weight") else 1.0) / math.sqrt(shape[0])
                values = rng.normal(0.0, scale, size)
            arrays.append(values)
        self.theta_ = np.concatenate(arrays)

    def _unpack(self, theta):
        return {name: theta[self.slices_[name]].reshape(shape)
                for name, shape in self.shapes_.items()}

    @staticmethod
    def _validate_context(records, prefixes, queries):
        x = np.asarray(records, dtype=np.float64)
        p = np.asarray(prefixes)
        q = np.asarray(queries, dtype=np.float64)
        if (x.ndim != 2 or not x.size or p.ndim != 1 or not len(p)
                or p.dtype.kind not in "iu" or q.shape != (len(p), 3)):
            raise ValueError("Expected records[N,D], integer prefixes[T], and queries[T,3].")
        if np.any(p < 1) or np.any(p > len(x)):
            raise ValueError("Each prefix must be in 1..len(records).")
        p = p.astype(np.int64, copy=False)
        # No computation, normalization or validation statistic uses future rows.
        x = x[:int(p.max())]
        if not np.isfinite(x).all() or not np.isfinite(q).all():
            raise ValueError("Observed records and queries must be finite.")
        return x, p, q

    @staticmethod
    def _maxima(maxima, count):
        if isinstance(maxima, Integral) and not isinstance(maxima, (bool, np.bool_)):
            return np.full(count, _integer(maxima, "maximum", 5, 45), dtype=np.int64)
        values = np.asarray(maxima)
        if (values.shape != (count,) or values.dtype.kind not in "iu"
                or np.any(values < 5) or np.any(values > 45)):
            raise ValueError("maxima must contain one integer pool size 5..45 per prefix.")
        return values.astype(np.int64, copy=False)

    @staticmethod
    def _combinations(values, maxima, candidate_axis=False):
        combinations = np.asarray(values)
        expected_ndim = 3 if candidate_axis else 2
        if (combinations.ndim != expected_ndim or len(combinations) != len(maxima)
                or combinations.shape[-1] != 5 or combinations.dtype.kind not in "iu"
                or (candidate_axis and combinations.shape[1] < 1)):
            raise ValueError("Expected canonical integer combinations with five numbers per row.")
        upper = maxima[:, None, None] if candidate_axis else maxima[:, None]
        if (np.any(combinations < 1) or np.any(combinations > upper)
                or np.any(combinations[..., 1:] <= combinations[..., :-1])):
            raise ValueError("Combinations must be strictly increasing and legal in their pool.")
        return combinations.astype(np.int64, copy=False)

    def _check_widths(self, x, queries):
        if not hasattr(self, "theta_"):
            raise ValueError("Fit the network before predicting.")
        if (x.shape[1], queries.shape[1]) != (self.record_width_, self.query_width_):
            raise ValueError("Feature widths differ from the fitted network.")

    def _context(self, weights, x, prefixes, queries):
        phi = np.tanh(x @ weights["encoder_weight"] + weights["encoder_bias"])
        dates = x[:, -1]
        # Clip before multiplying to avoid overflow for extreme input dates.
        offsets = np.clip(dates - self.date_reference_, -self.date_exponent_clip_, self.date_exponent_clip_)
        exponents = np.clip(offsets[:, None] * np.asarray(self.date_scales_),
                            -self.date_exponent_clip_, self.date_exponent_clip_)
        date_weights = np.exp(exponents)
        sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(phi, axis=0)])
        square_sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(phi * phi, axis=0)])
        weighted_sums = np.concatenate([np.zeros((1, 2, self.latent)),
                                        np.cumsum(phi[:, None, :] * date_weights[:, :, None], axis=0)], axis=0)
        weight_sums = np.vstack([np.zeros((1, 2)), np.cumsum(date_weights, axis=0)])
        denominators = weight_sums[prefixes]
        weighted_means = weighted_sums[prefixes] / denominators[:, :, None]
        context = np.concatenate([
            sums[prefixes] / prefixes[:, None],
            square_sums[prefixes] / prefixes[:, None],
            weighted_means[:, 0], weighted_means[:, 1], queries,
        ], axis=1)
        return context, (phi, date_weights, denominators)

    def _teacher_forward(self, weights, context, targets, maxima):
        selected = weights["prefix_weight"][targets - 1]
        prefix_effect = np.concatenate([np.zeros((len(targets), 1, self.hidden)),
                                        np.cumsum(selected[:, :-1], axis=1)], axis=1)
        hidden = np.tanh((context @ weights["context_weight"] + weights["decoder_bias"])[:, None, :]
                         + prefix_effect + weights["step_weight"][None, :, :])
        logits = hidden @ weights["output_weight"] + weights["output_bias"]
        logits += _combination_log_counts()[maxima]
        previous = np.concatenate([np.zeros((len(targets), 1), dtype=np.int64), targets[:, :-1]], axis=1)
        logits = np.where(np.arange(1, 46)[None, None, :] > previous[:, :, None], logits, -np.inf)
        log_probabilities = logits - logsumexp(logits, axis=2, keepdims=True)
        return hidden, log_probabilities

    @staticmethod
    def _index_targets(targets, maxima):
        return np.asarray([rank_combination(row, int(maximum)) / rank_scale(int(maximum))
                           for row, maximum in zip(targets, maxima)], dtype=np.float64)

    def _objective(self, theta, x, prefixes, queries, targets, maxima, index_targets=None):
        weights = self._unpack(theta)
        context, (phi, date_weights, denominators) = self._context(weights, x, prefixes, queries)
        hidden, logp = self._teacher_forward(weights, context, targets, maxima)
        selected_logp = np.take_along_axis(logp, (targets - 1)[:, :, None], axis=2)[:, :, 0]
        if index_targets is None:
            index_targets = self._index_targets(targets, maxima)
        index_prediction = expit(context @ weights["index_weight"] + weights["index_bias"][0])
        error = index_prediction - index_targets
        loss = (-float(np.mean(selected_logp.sum(axis=1)))
                + self.index_loss_weight * float(np.mean(error * error))
                + 0.5 * self.l2 * float(np.mean(theta * theta)))

        dlogits = np.exp(logp)
        dlogits[np.arange(len(targets))[:, None], np.arange(5)[None, :], targets - 1] -= 1.0
        dlogits /= len(targets)
        dhidden = (dlogits @ weights["output_weight"].T) * (1 - hidden * hidden)
        hidden_sum = dhidden.sum(axis=1)
        dindex = (2 * self.index_loss_weight / len(targets)) * error * index_prediction * (1 - index_prediction)
        gradient = {
            "output_weight": hidden.reshape(-1, self.hidden).T @ dlogits.reshape(-1, 45),
            "output_bias": dlogits.sum(axis=(0, 1)),
            "context_weight": context.T @ hidden_sum,
            "decoder_bias": hidden_sum.sum(axis=0),
            "step_weight": dhidden.sum(axis=0),
            "prefix_weight": np.zeros_like(weights["prefix_weight"]),
            "index_weight": context.T @ dindex,
            "index_bias": np.asarray([dindex.sum()]),
        }
        # Selected number j contributes to every subsequent decoding step.
        future_hidden = np.cumsum(dhidden[:, ::-1], axis=1)[:, ::-1]
        for step in range(4):
            np.add.at(gradient["prefix_weight"], targets[:, step] - 1, future_hidden[:, step + 1])
        dcontext = hidden_sum @ weights["context_weight"].T
        dcontext += dindex[:, None] * weights["index_weight"][None, :]

        blocks = dcontext[:, :4 * self.latent].reshape(len(prefixes), 4, self.latent)
        divisors = np.column_stack([prefixes, prefixes, denominators])
        adjoints = np.zeros((len(x) + 1, 4, self.latent))
        np.add.at(adjoints, prefixes, blocks / divisors[:, :, None])
        suffix = np.cumsum(adjoints[::-1], axis=0)[::-1][1:]
        dphi = suffix[:, 0] + 2 * phi * suffix[:, 1]
        dphi += np.sum(date_weights[:, :, None] * suffix[:, 2:], axis=1)
        dencoder = dphi * (1 - phi * phi)
        gradient["encoder_weight"] = x.T @ dencoder
        gradient["encoder_bias"] = dencoder.sum(axis=0)
        packed = np.concatenate([gradient[name].ravel() for name in self.shapes_])
        packed += self.l2 * theta / len(theta)
        return loss, packed

    def fit(self, records, prefixes, queries, targets, maxima):
        x, p, q = self._validate_context(records, prefixes, queries)
        pools = self._maxima(maxima, len(p))
        targets = self._combinations(targets, pools)
        self._initialize(x.shape[1], q.shape[1])
        index_targets = self._index_targets(targets, pools)
        best_theta, best_loss = self.theta_.copy(), np.inf
        self.evaluations_, self.iterations_ = 0, 0
        start = time.monotonic()

        def objective(theta):
            nonlocal best_theta, best_loss
            if self.evaluations_ and time.monotonic() - start >= self.max_seconds:
                raise _TimeBudgetReached
            loss, gradient = self._objective(theta, x, p, q, targets, pools, index_targets)
            self.evaluations_ += 1
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise _NonFiniteEvaluation
            if loss < best_loss:
                best_loss, best_theta = loss, theta.copy()
            return loss, gradient

        def iteration(_):
            self.iterations_ += 1

        with threadpool_limits(limits=self.threads):
            try:
                result = minimize(objective, self.theta_, method="L-BFGS-B", jac=True,
                                  callback=iteration,
                                  options={"maxiter": self.max_iter, "ftol": 1e-9,
                                           "gtol": 1e-6, "maxls": 20})
                self.converged_ = bool(result.success)
                self.optimizer_message_ = str(result.message)
            except _TimeBudgetReached:
                self.converged_ = False
                self.optimizer_message_ = "Time budget reached; retained best finite evaluated parameters."
            except _NonFiniteEvaluation as error:
                if not np.isfinite(best_loss):
                    raise FloatingPointError("The initial training objective or gradient was non-finite.") from error
                self.converged_ = False
                self.optimizer_message_ = "Non-finite optimizer evaluation; retained best finite evaluated parameters."
        self.theta_, self.loss_ = best_theta, float(best_loss)
        self.elapsed_seconds_ = time.monotonic() - start
        self.training_samples_, self.training_records_ = len(p), len(x)
        with threadpool_limits(limits=self.threads):
            weights = self._unpack(self.theta_)
            context, _ = self._context(weights, x, p, q)
            _, logp = self._teacher_forward(weights, context, targets, pools)
            self.training_nll_ = float(-np.mean(np.take_along_axis(
                logp, (targets - 1)[:, :, None], axis=2).sum(axis=1)))
            index_prediction = expit(context @ weights["index_weight"] + weights["index_bias"][0])
            self.training_index_mse_ = float(np.mean((index_prediction - index_targets) ** 2))
        return self

    def log_prob(self, records, prefixes, queries, candidates, maxima):
        """Return exact joint log probabilities for canonical candidates[T,K,5]."""
        x, p, q = self._validate_context(records, prefixes, queries)
        self._check_widths(x, q)
        pools = self._maxima(maxima, len(p))
        candidates = self._combinations(candidates, pools, candidate_axis=True)
        with threadpool_limits(limits=self.threads):
            weights = self._unpack(self.theta_)
            context, _ = self._context(weights, x, p, q)
            base = context @ weights["context_weight"] + weights["decoder_bias"]
            prefix_effect = np.zeros((*candidates.shape[:2], self.hidden))
            previous = np.zeros(candidates.shape[:2], dtype=np.int64)
            result = np.zeros(candidates.shape[:2])
            for step in range(5):
                hidden = np.tanh(base[:, None, :] + prefix_effect + weights["step_weight"][step])
                logits = hidden @ weights["output_weight"] + weights["output_bias"]
                logits += _combination_log_counts()[pools, step][:, None, :]
                logits = np.where(np.arange(1, 46)[None, None, :] > previous[:, :, None], logits, -np.inf)
                chosen = candidates[:, :, step]
                result += (np.take_along_axis(logits, (chosen - 1)[:, :, None], axis=2)[:, :, 0]
                           - logsumexp(logits, axis=2))
                prefix_effect += weights["prefix_weight"][chosen - 1]
                previous = chosen
            return result

    def predict_index(self, records, prefixes, queries):
        """Return the separate sigmoid prediction of normalized own-pool rank."""
        x, p, q = self._validate_context(records, prefixes, queries)
        self._check_widths(x, q)
        with threadpool_limits(limits=self.threads):
            weights = self._unpack(self.theta_)
            context, _ = self._context(weights, x, p, q)
            return expit(context @ weights["index_weight"] + weights["index_bias"][0])

    def sample(self, records, prefix, query, maximum, count, seed=42):
        """Draw canonical legal combinations; repeated complete sets may occur."""
        prefix = _integer(prefix, "prefix")
        maximum = _integer(maximum, "maximum", 5, 45)
        count = _integer(count, "count", minimum=0)
        seed = _integer(seed, "seed", minimum=0)
        x, p, q = self._validate_context(records, [prefix], np.asarray(query)[None, :])
        self._check_widths(x, q)
        result = np.empty((count, 5), dtype=np.int64)
        if count == 0:
            return result
        rng = np.random.default_rng(seed)
        with threadpool_limits(limits=self.threads):
            weights = self._unpack(self.theta_)
            context, _ = self._context(weights, x, p, q)
            base = context @ weights["context_weight"] + weights["decoder_bias"]
            prefix_effect = np.zeros((count, self.hidden))
            previous = np.zeros(count, dtype=np.int64)
            for step in range(5):
                hidden = np.tanh(base + prefix_effect + weights["step_weight"][step])
                logits = hidden @ weights["output_weight"] + weights["output_bias"]
                logits += _combination_log_counts()[maximum, step]
                logits = np.where(np.arange(1, 46)[None, :] > previous[:, None], logits, -np.inf)
                probabilities = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
                cumulative = np.cumsum(probabilities, axis=1)
                cumulative /= cumulative[:, -1:]
                chosen = np.sum(cumulative <= rng.random((count, 1)), axis=1) + 1
                result[:, step] = chosen
                prefix_effect += weights["prefix_weight"][chosen - 1]
                previous = chosen
        return result

    def details(self):
        if not hasattr(self, "loss_"):
            raise ValueError("Fit the network before requesting training details.")
        return {
            "architecture": "Deep Sets multiscale history encoder with canonical autoregressive five-number decoder",
            "latent": self.latent, "hidden": self.hidden,
            "parameters": int(len(self.theta_)), "record_features": self.record_width_,
            "query_features": self.query_width_, "context_features": self.context_width_,
            "history_pooling": ["mean", "second moment", "date-weighted mean scale 4", "date-weighted mean scale 16"],
            "date_reference": self.date_reference_, "date_exponent_clip": self.date_exponent_clip_,
            "objective": "canonical combination negative log likelihood plus normalized-index MSE and L2",
            "l2_mean_squared_parameters": self.l2, "index_loss_weight": self.index_loss_weight,
            "uniform_baseline": "log C(pool - chosen number, remaining slots)",
            "likelihood_is_normalized": True,
            "calibration_note": "Normalized model probabilities are not evidence of predictive calibration or an advantage.",
            "samples_may_repeat": True, "cpu_threads": self.threads,
            "training_records": self.training_records_, "training_targets": self.training_samples_,
            "converged": self.converged_, "optimizer_message": self.optimizer_message_,
            "loss": self.loss_, "training_nll": self.training_nll_,
            "training_index_mse": self.training_index_mse_,
            "iterations": self.iterations_, "evaluations": self.evaluations_,
            "elapsed_seconds": self.elapsed_seconds_, "max_seconds": self.max_seconds,
            "budget_note": "Checked between objective evaluations; one evaluation may overrun the deadline.",
        }
