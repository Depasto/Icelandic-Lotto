"""Chronological draw features with observed index dynamics before attention.

Each row describes an already observed draw. Its change and direction compare
its own-pool normalized index with the preceding observed draw's own-pool
normalized index. Prediction target rows must never enter a history prefix.
"""

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale
from set_data import RecordFeaturizer


RECORD_FEATURES = 101
INDEX_COLUMN = 95
POOL_COLUMN = 96
INDEX_CHANGE_COLUMN = 97
INDEX_DIRECTION_COLUMN = 98
HAS_PREVIOUS_COLUMN = 99
DATE_COLUMN = 100


def _chronological(draws):
    frame = draws if isinstance(draws, pd.DataFrame) else pd.DataFrame(draws)
    if "date" not in frame.columns:
        raise ValueError("Chronological draw records require dates.")
    dates = pd.to_datetime(frame.date, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Draw dates must be distinct and strictly increasing.")
    return frame


class RelationalFeaturizer(RecordFeaturizer):
    """Keep the old 97 non-date features; append delta, sign, validity, date.

    Columns 0:97 match RecordFeaturizer. Columns 97, 98 and 99 are the observed
    index difference, its sign (-1/0/+1), and whether a previous draw exists.
    Date remains the final column, now 100. The first draw has zero dynamics
    and validity zero, distinguishing an unknown change from an actual tie.

    Transform expects the chronological history from its beginning. Compute
    features before selecting prediction prefixes, not independently per row.
    Neither fitting nor transforming learns from subsequent draw values.
    """

    def fit(self, draws):
        return super().fit(_chronological(draws))

    def transform(self, draws):
        frame = _chronological(draws)
        base = super().transform(frame)
        result = np.zeros((len(frame), RECORD_FEATURES), dtype=np.float64)
        result[:, :97] = base[:, :97]
        result[:, DATE_COLUMN] = base[:, -1]
        if not len(frame):
            return result
        # Recompute in double precision; rounded feature values must not turn a
        # small real index change into a tie, especially across historical pools.
        normalized = np.asarray([
            rank_combination(combination, int(maximum)) / rank_scale(int(maximum))
            for combination, maximum in frame[["combination", "maximum"]].itertuples(index=False, name=None)
        ], dtype=np.float64)
        result[:, INDEX_COLUMN] = normalized
        result[1:, INDEX_CHANGE_COLUMN] = np.diff(normalized)
        result[1:, INDEX_DIRECTION_COLUMN] = np.sign(np.diff(normalized))
        result[1:, HAS_PREVIOUS_COLUMN] = 1.0
        return result

    @staticmethod
    def feature_metadata():
        return {
            "record_features": RECORD_FEATURES,
            "normalized_index_column": INDEX_COLUMN,
            "pool_fraction_column": POOL_COLUMN,
            "observed_index_change_column": INDEX_CHANGE_COLUMN,
            "observed_index_direction_column": INDEX_DIRECTION_COLUMN,
            "has_previous_observation_column": HAS_PREVIOUS_COLUMN,
            "date_column": DATE_COLUMN,
            "direction_labels": {"-1": "down", "0": "equal", "1": "up"},
            "normalization": "Each observed combination uses C(its historical pool,5)-1, with minimum denominator 1.",
            "chronology": "Features require ascending complete history; forecast inputs stop strictly before the target draw.",
        }
