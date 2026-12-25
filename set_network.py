"""Trainable Deep Sets policy: all past records -> scores of legal candidates.

No dedicated previous-draw input and no window cutoff. Softmax weights are
preferences optimized for points, not calibrated outcome probabilities.
"""

import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


class _TimeBudgetReached(Exception):
    pass


class SetNetwork:
    def __init__(self, latent=12, hidden=16, l2=0.003, entropy=0.01,
                 max_iter=150, max_seconds=10.0, seed=42):
        if latent < 1 or hidden < 1 or max_iter < 1:
            raise ValueError("Layer sizes and iteration limit must be positive.")
        if not np.isfinite([l2, entropy, max_seconds]).all() or min(l2, entropy) < 0 or max_seconds <= 0:
            raise ValueError("Invalid regularization or time budget.")
        self.latent, self.hidden = int(latent), int(hidden)
        self.l2, self.entropy = float(l2), float(entropy)
        self.max_iter, self.max_seconds, self.seed = int(max_iter), float(max_seconds), int(seed)

    def _initialize(self, record_width, query_width, candidate_width):
        self.record_width_, self.query_width_, self.candidate_width_ = record_width, query_width, candidate_width
        self.shapes_ = {
            "encoder_weight": (record_width, self.latent),
            "encoder_bias": (self.latent,),
            "context_weight": (2 * self.latent + query_width, self.hidden),
            "candidate_weight": (candidate_width, self.hidden),
            "joint_bias": (self.hidden,),
            "output_weight": (self.hidden,),
        }
        rng = np.random.default_rng(self.seed)
        arrays = []
        self.slices_ = {}
        offset = 0
        for name, shape in self.shapes_.items():
            size = int(np.prod(shape))
            self.slices_[name] = slice(offset, offset + size)
            offset += size
            arrays.append(np.zeros(size) if "bias" in name else
                          rng.normal(0, 1 / np.sqrt(shape[0]), size))
        self.theta_ = np.concatenate(arrays)

    def _unpack(self, theta):
        return {name: theta[self.slices_[name]].reshape(shape)
                for name, shape in self.shapes_.items()}

    @staticmethod
    def _validate(records, prefixes, queries, candidates, rewards=None):
        x, q, c = [np.asarray(a, dtype=float) for a in (records, queries, candidates)]
        raw_prefixes = np.asarray(prefixes)
        if (x.ndim != 2 or not x.size or q.ndim != 2 or c.ndim != 3 or
                raw_prefixes.ndim != 1 or not len(raw_prefixes) or
                len(q) != len(raw_prefixes) or len(c) != len(raw_prefixes) or not c.size or not q.size):
            raise ValueError("Invalid record, prefix, query or candidate dimensions.")
        if not all(np.isfinite(a).all() for a in (x, q, c, raw_prefixes)):
            raise ValueError("Inputs must be finite.")
        if np.any(raw_prefixes != np.rint(raw_prefixes)) or np.any((raw_prefixes < 1) | (raw_prefixes > len(x))):
            raise ValueError("Each prefix must be an integer in 1..len(records).")
        p = raw_prefixes.astype(int)
        if rewards is None:
            return x, p, q, c
        r = np.asarray(rewards, dtype=float)
        if r.shape != c.shape[:2] or not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
            raise ValueError("Rewards must match candidates and lie in [0, 1].")
        return x, p, q, c, r

    def _forward(self, theta, x, prefixes, queries, candidates):
        w = self._unpack(theta)
        phi = np.tanh(x @ w["encoder_weight"] + w["encoder_bias"])
        sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(phi, axis=0)])
        square_sums = np.vstack([np.zeros((1, self.latent)), np.cumsum(phi * phi, axis=0)])
        context = np.concatenate([sums[prefixes] / prefixes[:, None],
                                  square_sums[prefixes] / prefixes[:, None], queries], axis=1)
        joint = np.tanh(candidates @ w["candidate_weight"] +
                        (context @ w["context_weight"])[:, None, :] + w["joint_bias"])
        scores = joint @ w["output_weight"]
        return scores, (w, phi, context, joint)

    def _objective(self, theta, x, prefixes, queries, candidates, rewards):
        scores, (w, phi, context, joint) = self._forward(theta, x, prefixes, queries, candidates)
        logp = scores - logsumexp(scores, axis=1, keepdims=True)
        probabilities = np.exp(logp)
        expected = np.sum(probabilities * rewards, axis=1, keepdims=True)
        mean_logp = np.sum(probabilities * logp, axis=1, keepdims=True)
        # A small KL-to-uniform penalty discourages premature concentration.
        loss = (-float(np.mean(expected)) +
                self.entropy * float(np.mean(mean_logp + np.log(scores.shape[1]))) +
                0.5 * self.l2 * float(np.mean(theta * theta)))
        ds = probabilities * (-(rewards - expected) + self.entropy * (logp - mean_logp)) / len(prefixes)
        dj = ds[:, :, None] * w["output_weight"] * (1 - joint * joint)
        dj_sum = np.sum(dj, axis=1)
        gradient = {
            "output_weight": np.einsum("tk,tkh->h", ds, joint),
            "joint_bias": np.sum(dj_sum, axis=0),
            "candidate_weight": candidates.reshape(-1, candidates.shape[-1]).T @ dj.reshape(-1, self.hidden),
            "context_weight": context.T @ dj_sum,
        }
        dc = dj_sum @ w["context_weight"].T
        mean_adjoints = np.zeros((len(x) + 1, self.latent))
        square_adjoints = np.zeros_like(mean_adjoints)
        np.add.at(mean_adjoints, prefixes, dc[:, :self.latent] / prefixes[:, None])
        np.add.at(square_adjoints, prefixes, dc[:, self.latent:2 * self.latent] / prefixes[:, None])
        # Row i belongs exactly to contexts whose prefix length is > i.
        dphi = np.cumsum(mean_adjoints[::-1], axis=0)[::-1][1:]
        dphi += 2 * phi * np.cumsum(square_adjoints[::-1], axis=0)[::-1][1:]
        de = dphi * (1 - phi * phi)
        gradient["encoder_weight"] = x.T @ de
        gradient["encoder_bias"] = np.sum(de, axis=0)
        packed = np.concatenate([gradient[name].ravel() for name in self.shapes_])
        packed += self.l2 * theta / len(theta)
        return loss, packed

    def fit(self, records, prefixes, queries, candidates, rewards):
        args = self._validate(records, prefixes, queries, candidates, rewards)
        x, p, q, c, r = args
        self._initialize(x.shape[1], q.shape[1], c.shape[2])
        best_theta = self.theta_.copy()
        best_loss = np.inf
        self.evaluations_, self.iterations_ = 0, 0
        start = time.monotonic()

        def objective(theta):
            nonlocal best_theta, best_loss
            if self.evaluations_ and time.monotonic() - start >= self.max_seconds:
                raise _TimeBudgetReached
            loss, gradient = self._objective(theta, *args)
            self.evaluations_ += 1
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError("Non-finite training objective or gradient.")
            if loss < best_loss:
                best_loss, best_theta = loss, theta.copy()
            return loss, gradient

        def iteration(_):
            self.iterations_ += 1

        with threadpool_limits(limits=1):
            try:
                result = minimize(objective, self.theta_, method="L-BFGS-B", jac=True,
                                  callback=iteration,
                                  options={"maxiter": self.max_iter, "ftol": 1e-9, "gtol": 1e-6, "maxls": 20})
                self.converged_ = bool(result.success)
                self.optimizer_message_ = str(result.message)
            except _TimeBudgetReached:
                self.converged_ = False
                self.optimizer_message_ = "Time budget reached; retained best evaluated parameters."
        self.theta_, self.loss_ = best_theta, float(best_loss)
        self.elapsed_seconds_ = time.monotonic() - start
        self.training_samples_ = len(p)
        self.training_records_ = len(x)
        return self

    def score(self, records, prefixes, queries, candidates):
        if not hasattr(self, "theta_"):
            raise ValueError("Fit the network before scoring.")
        x, p, q, c = self._validate(records, prefixes, queries, candidates)
        if (x.shape[1], q.shape[1], c.shape[2]) != (self.record_width_, self.query_width_, self.candidate_width_):
            raise ValueError("Feature widths differ from the fitted network.")
        with threadpool_limits(limits=1):
            return self._forward(self.theta_, x, p, q, c)[0]

    def details(self):
        return {
            "architecture": "Deep Sets: learned tanh encoder, mean and second moment, joint candidate scorer",
            "latent": self.latent, "hidden": self.hidden,
            "parameters": int(len(self.theta_)), "record_features": self.record_width_,
            "candidate_features": self.candidate_width_, "query_features": self.query_width_,
            "l2_mean_squared_parameters": self.l2, "entropy_kl_weight": self.entropy,
            "objective": "negative expected normalized points plus KL-to-uniform and L2",
            "scores_are_probabilities": False, "cpu_threads": 1,
            "training_records": self.training_records_, "training_targets": self.training_samples_,
            "converged": self.converged_, "optimizer_message": self.optimizer_message_,
            "loss": self.loss_, "iterations": self.iterations_, "evaluations": self.evaluations_,
            "elapsed_seconds": self.elapsed_seconds_, "max_seconds": self.max_seconds,
            "budget_note": "Checked between objective evaluations; one evaluation may overrun the deadline.",
        }
