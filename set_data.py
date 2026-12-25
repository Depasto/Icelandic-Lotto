"""Prefix-only features and a bounded candidate pool for set-based prediction.

Ranks are always recomputed from combinations in their own historical pool.
Candidate exclusion instead re-encodes the combination in the prediction pool.
Neither helper accepts a future target or fits statistics on transformed data.
"""

import math
from bisect import insort
from functools import lru_cache

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale, unused_rank


MAXIMUM = 45
RECORD_FEATURES = 98
CANDIDATE_FEATURES = 53


def _integer(value, name, minimum, maximum=None):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum or (maximum is not None and value > maximum)):
        limit = f" through {maximum}" if maximum is not None else " or greater"
        raise ValueError(f"{name} must be an integer {minimum}{limit}.")
    return int(value)


def _maximum(value):
    return _integer(value, "maximum", 5, MAXIMUM)


def _frame(draws):
    return draws if isinstance(draws, pd.DataFrame) else pd.DataFrame(draws)


def _record(combination, maximum):
    maximum = _maximum(maximum)
    try:
        values = tuple(combination)
    except TypeError as error:
        raise ValueError("A combination must contain five distinct integers.") from error
    if any(isinstance(v, (bool, np.bool_))
           or not isinstance(v, (int, np.integer)) for v in values):
        raise ValueError("A combination must contain five distinct integers.")
    rank = rank_combination(values, maximum)
    return tuple(sorted(map(int, values))), maximum, rank


def _records(draws):
    """Return validated (sorted combination, pool size, own-pool rank) rows."""
    if len(draws) == 0:
        return []
    if not {"combination", "maximum"}.issubset(draws.columns):
        raise ValueError("Draws require combination and maximum columns.")
    return [_record(combination, maximum)
            for combination, maximum in draws[["combination", "maximum"]].itertuples(
                index=False, name=None)]


def _ordinal(date):
    try:
        date = pd.Timestamp(date)
        if pd.isna(date):
            raise ValueError("Date must not be missing.")
        return date.toordinal()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("A valid draw date is required.") from error


def _dates(draws):
    if "date" not in draws.columns:
        raise ValueError("Draws require a date column.")
    return np.asarray([_ordinal(date) for date in draws["date"]], dtype=np.float64)


def _number_features(result, row, combination, maximum, sorted_start):
    result[row, :maximum] = -5.0 / maximum
    result[row, np.asarray(combination, dtype=int) - 1] += 1.0
    result[row, sorted_start:sorted_start + 5] = np.asarray(combination) / maximum


class RecordFeaturizer:
    """Encode dated records using normalization fitted only on training draws.

    Columns: centered number indicators [0:45], availability [45:90],
    sorted numbers divided by their pool size [90:95], own normalized rank
    [95], pool size / 45 [96], and training-relative date [97]. Future dates
    may exceed one; transform/query never update or clip the fitted scale.
    """

    def fit(self, draws):
        draws = _frame(draws)
        if len(draws) == 0:
            raise ValueError("Training draws must not be empty.")
        _records(draws)
        dates = _dates(draws)
        self.date_origin_ = float(dates.min())
        self.date_scale_ = float(max(1, dates.max() - dates.min()))
        self.training_count_ = len(draws)
        return self

    def _require_fit(self):
        if not hasattr(self, "training_count_"):
            raise ValueError("Call fit on training draws before transform or query.")

    def transform(self, draws):
        self._require_fit()
        draws = _frame(draws)
        records = _records(draws)
        result = np.zeros((len(records), RECORD_FEATURES), dtype=np.float32)
        if not records:
            return result
        dates = _dates(draws)
        for row, (combination, maximum, rank) in enumerate(records):
            _number_features(result, row, combination, maximum, 90)
            result[row, 45:45 + maximum] = 1.0
            result[row, 95] = rank / rank_scale(maximum)
            result[row, 96] = maximum / MAXIMUM
        result[:, 97] = (dates - self.date_origin_) / self.date_scale_
        return result

    def query(self, date, maximum, history_count):
        """Return pool size, training-relative date, and scaled history count."""
        self._require_fit()
        maximum = _maximum(maximum)
        history_count = _integer(history_count, "history_count", 0)
        return np.asarray([
            maximum / MAXIMUM,
            (_ordinal(date) - self.date_origin_) / self.date_scale_,
            math.log1p(history_count) / math.log1p(self.training_count_),
        ], dtype=np.float32)


def _rank_array(ranks, maximum):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1:
        raise ValueError("ranks must be a one-dimensional sequence.")
    if not len(ranks):
        return np.empty(0, dtype=np.int64)
    total = math.comb(maximum, 5)
    if ranks.dtype.kind == "O":
        return np.asarray([_integer(rank, "rank", 0, total - 1) for rank in ranks], dtype=np.int64)
    if ranks.dtype.kind not in "iu" or np.any(ranks < 0) or np.any(ranks >= total):
        raise ValueError("ranks must contain legal integer combination indices.")
    return ranks.astype(np.int64, copy=False)


@lru_cache(maxsize=41)
def _unrank_boundaries(maximum):
    tables = []
    for remaining in range(5, 0, -1):
        total = math.comb(maximum, remaining)
        cumulative = np.asarray([total - math.comb(maximum - value, remaining)
                                 for value in range(maximum - remaining + 2)], dtype=np.int64)
        cumulative.setflags(write=False)
        tables.append(cumulative)
    return tuple(tables)


def _unrank_validated(ranks, maximum):
    result = np.empty((len(ranks), 5), dtype=np.int64)
    residual = ranks.copy()
    previous = np.zeros(len(ranks), dtype=np.int64)
    for column, cumulative in enumerate(_unrank_boundaries(maximum)):
        offsets = cumulative[previous]
        values = np.searchsorted(cumulative, residual + offsets, side="right")
        residual -= cumulative[values - 1] - offsets
        result[:, column] = values
        previous = values
    return result


def unrank_many(ranks, maximum):
    """Decode a vector of lexicographic ranks into a (K, 5) integer array.

    Five vectorized searches replace per-candidate Python decoding. Small
    combinatorial boundary tables are cached per pool; ranks remain validated.
    """
    maximum = _maximum(maximum)
    return _unrank_validated(_rank_array(ranks, maximum), maximum)


def candidate_features(ranks, maximum):
    """Encode legal ranks into 53 float columns without fitting statistics.

    Columns: centered indicators [0:45], sorted numbers / N [45:50],
    normalized rank [50], squared normalized rank [51], and N / 45 [52].
    """
    maximum = _maximum(maximum)
    ranks = _rank_array(ranks, maximum)
    combinations = _unrank_validated(ranks, maximum)
    result = np.zeros((len(ranks), CANDIDATE_FEATURES), dtype=np.float32)
    result[:, :maximum] = -5.0 / maximum
    result[np.arange(len(ranks))[:, None], combinations - 1] += 1.0
    result[:, 45:50] = combinations / maximum
    normalized = ranks / rank_scale(maximum)
    result[:, 50] = normalized
    result[:, 51] = normalized ** 2
    result[:, 52] = maximum / MAXIMUM
    return result


class CandidateHistory:
    """Incremental validated history for preparing many chronological prefixes.

    Each draw is validated and ranked once in its own pool. Exclusion ranks
    are cached lazily per prediction pool and updated on append. Repeated
    historical records remain in the sorted anchor statistics, while each
    combination occupies at most one exclusion rank per pool.
    """

    def __init__(self, history=None):
        self._records = []
        self._normalized = []
        self._blocked_by_pool = {}
        if history is not None:
            for record in _records(_frame(history)):
                self._append_record(record)

    def _append_record(self, record):
        combination, maximum, rank = record
        self._records.append(record)
        insort(self._normalized, rank / rank_scale(maximum))
        for pool, blocked in self._blocked_by_pool.items():
            if combination[-1] <= pool:
                blocked.add(rank if pool == maximum else rank_combination(combination, pool))

    def append(self, combination, maximum):
        """Validate and append one observed draw, without reading any dates."""
        self._append_record(_record(combination, maximum))
        return self

    def candidates(self, maximum, count=128, seed=42):
        """Return exactly ``count`` sorted unseen ranks without mutating history."""
        maximum = _maximum(maximum)
        count = _integer(count, "count", 1)
        seed = _integer(seed, "seed", 0)
        total = math.comb(maximum, 5)
        if maximum not in self._blocked_by_pool:
            self._blocked_by_pool[maximum] = {
                rank if pool == maximum else rank_combination(combination, maximum)
                for combination, pool, rank in self._records if combination[-1] <= maximum}
        # Candidate collisions must not become exclusions in later prefixes.
        blocked = self._blocked_by_pool[maximum].copy()
        available = total - len(blocked)
        if count > available:
            raise ValueError(f"Requested {count} candidates, but only {available} unseen combinations remain.")
        selected = []

        def add(proposal):
            center = max(0, min(total - 1, int(round(float(proposal)))))
            candidate = center if center not in blocked else unused_rank(center, blocked, maximum)
            selected.append(candidate)
            blocked.add(candidate)

        if self._normalized:
            normalized = self._normalized
            middle = len(normalized) // 2
            median = (normalized[middle] if len(normalized) % 2
                      else (normalized[middle - 1] + normalized[middle]) / 2)
            # Sorted fsum preserves exact row-order invariant anchor behavior.
            anchors = (median, math.fsum(normalized) / len(normalized))
            for anchor in anchors[:count]:
                add(anchor * rank_scale(maximum))
        grid_count = (count - len(selected) + 1) // 2
        for proposal in np.linspace(0, total - 1, grid_count):
            add(proposal)
        rng = np.random.default_rng(seed)
        while len(selected) < count:
            add(int(rng.integers(total)))
        return np.asarray(sorted(selected), dtype=np.int64)


def candidate_ranks(history, maximum, count=128, seed=42):
    """Return exactly ``count`` sorted unseen legal ranks, using history only.

    Start with the historical median and mean normalized ranks (in that
    order, when slots permit), then cover the rank interval with a grid and
    seeded uniform proposals. Resolve collisions by choosing the nearest
    unused rank, preferring the lower rank on ties. Historical repeats remain
    in the anchor statistics but exclude their combination only once.

    Row order and supplied rank columns do not influence the result. If the
    requested number of unseen combinations does not exist, raise ValueError
    rather than silently changing the candidate count or repeating a set.
    Use CandidateHistory when preparing multiple prefixes incrementally.
    """
    return CandidateHistory(history).candidates(maximum, count=count, seed=seed)
