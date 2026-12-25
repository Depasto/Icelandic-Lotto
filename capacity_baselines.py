"""Frozen additive scorers for conditional comparisons among candidate sets."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from prefix_experiment import INPUTS, fit_compact
from shared_data import build_features
from shared_network import SharedNumberNetwork


WARMUP = 64


def score_baselines(draws, candidates, boundary, seed=42):
    """Return one raw logit per test candidate for each shared-number model.

    All models fit the same observed training prefix. Their scores on a date
    depend only on earlier results and that date's pool. The normalizer over
    all possible five-sets cancels in a conditional softmax over candidates.
    """
    if not isinstance(boundary, (int, np.integer)) or not WARMUP + 4 <= boundary < len(draws):
        raise ValueError("Need four training rows after warmup and a nonempty test.")
    options = np.asarray(candidates)
    if (options.ndim != 3 or options.shape[0] != len(draws) or options.shape[1] < 1
            or options.shape[2] != 5 or options.dtype.kind not in "iu"):
        raise ValueError("Expected integer candidates shaped [dates, choices, 5].")
    maxima = draws.maximum.to_numpy(dtype=int)
    if (np.any(options < 1) or np.any(options > maxima[:, None, None])
            or np.any(np.diff(np.sort(options, axis=-1), axis=-1) == 0)):
        raise ValueError("Each candidate must have five distinct numbers from the active pool.")

    features, _ = build_features(draws)
    x = features[:, :, INPUTS]
    train = slice(WARMUP, boundary)
    test = slice(boundary, None)
    targets = np.asarray(list(draws.combination.iloc[train]))
    rows = np.arange(len(draws) - boundary)[:, None, None]
    members = options[test].astype(np.intp, copy=False) - 1

    with threadpool_limits(limits=1):
        args = SimpleNamespace(warmup=WARMUP, seed=seed)
        compact = fit_compact(x[:boundary], draws.iloc[:boundary], args, deadline=None)
        scores = compact.predict(x[test], maxima[test])[0]["gated"]
        result = {"compact": scores[rows, members].sum(axis=-1)}
        for width in (6, 21):
            net = SharedNumberNetwork(hidden=width, seed=seed, threads=1, l2=0.003)
            net.fit(x[train], maxima[train], targets, max_iter=12)
            if net.timed_out_:
                raise TimeoutError("Shared-number scorer did not finish its training budget.")
            scores = net.logits(x[test], maxima[test])
            result[f"number{width}"] = scores[rows, members].sum(axis=-1)
    return result
