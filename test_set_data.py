import inspect
import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale, unrank_combination, unused_rank
from set_data import (CandidateHistory, RecordFeaturizer, candidate_features,
                      candidate_ranks, unrank_many)


def draws(combinations, maxima, dates=None):
    if dates is None:
        dates = pd.date_range("2020-01-01", periods=len(combinations), freq="7D")
    return pd.DataFrame({"date": dates, "combination": combinations, "maximum": maxima})


class SetDataTests(unittest.TestCase):
    def setUp(self):
        self.history = draws([(1, 2, 3, 4, 38), (2, 8, 17, 26, 40), (3, 9, 20, 33, 42)],
                             [38, 40, 42])

    def test_record_features_are_pool_aware_and_preserve_rows(self):
        feature = RecordFeaturizer().fit(self.history)
        result = feature.transform(self.history)
        self.assertEqual(result.shape, (3, 98))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[0, :38].sum(), 0, atol=1e-6)
        np.testing.assert_array_equal(result[0, 38:45], 0)
        np.testing.assert_allclose(result[0, [0, 1, 2, 3, 37]], 1 - 5 / 38)
        np.testing.assert_array_equal(result[0, 45:83], 1)
        np.testing.assert_array_equal(result[0, 83:90], 0)
        np.testing.assert_allclose(result[0, 90:95], np.asarray([1, 2, 3, 4, 38]) / 38)
        self.assertAlmostEqual(float(result[0, 95]), 33 / rank_scale(38))
        np.testing.assert_allclose(result[:, 96], np.asarray([38, 40, 42]) / 45)
        np.testing.assert_allclose(result[:, 97], [0, 0.5, 1])
        shuffled = self.history.iloc[[2, 0, 1]]
        np.testing.assert_array_equal(feature.transform(shuffled), result[[2, 0, 1]])
        np.testing.assert_array_equal(RecordFeaturizer().fit(shuffled).transform(self.history), result)

    def test_normalization_is_train_only_and_allows_future_dates(self):
        feature = RecordFeaturizer().fit(self.history.iloc[:2])
        before = feature.transform(self.history.iloc[:2]).copy()
        self.assertEqual(float(feature.transform(self.history.iloc[2:])[0, 97]), 2)
        query = feature.query("2020-01-22", 45, 3)
        np.testing.assert_allclose(query, [1, 3, math.log1p(3) / math.log1p(2)])
        np.testing.assert_array_equal(feature.transform(self.history.iloc[:2]), before)
        self.assertEqual(feature.training_count_, 2)
        self.assertEqual(feature.date_scale_, 7)

    def test_single_training_record_and_empty_transform(self):
        feature = RecordFeaturizer().fit(self.history.iloc[:1])
        self.assertEqual(feature.transform(self.history.iloc[:0]).shape, (0, 98))
        np.testing.assert_allclose(feature.query("2020-01-02", 38, 0), [38 / 45, 1, 0])
        with self.assertRaises(ValueError):
            RecordFeaturizer().fit(self.history.iloc[:0])
        with self.assertRaises(ValueError):
            RecordFeaturizer().transform(self.history)

    def test_candidate_features_match_record_encoding(self):
        ranks = [0, 12345, rank_scale(45)]
        candidate = candidate_features(ranks, 45)
        frame = draws([tuple(unrank_combination(rank, 45)) for rank in ranks], [45] * 3)
        record = RecordFeaturizer().fit(frame).transform(frame)
        self.assertEqual(candidate.shape, (3, 53))
        np.testing.assert_array_equal(candidate[:, :45], record[:, :45])
        np.testing.assert_array_equal(candidate[:, 45:50], record[:, 90:95])
        np.testing.assert_array_equal(candidate[:, 50], record[:, 95])
        np.testing.assert_allclose(candidate[:, 51], candidate[:, 50] ** 2)
        np.testing.assert_array_equal(candidate[:, 52], 1)
        self.assertEqual(candidate_features([], 45).shape, (0, 53))

    def test_batch_unranking_matches_exhaustive_small_pools(self):
        for maximum in range(5, 11):
            expected = np.asarray(list(itertools.combinations(range(1, maximum + 1), 5)))
            ranks = np.arange(len(expected), dtype=np.int64)
            with self.subTest(maximum=maximum):
                np.testing.assert_array_equal(unrank_many(ranks, maximum), expected)
        self.assertEqual(unrank_many([], 45).shape, (0, 5))

    def test_batch_unranking_and_features_match_historical_pool_samples(self):
        rng = np.random.default_rng(42)
        for maximum in [38, 40, 42, 45]:
            ranks = np.r_[0, rank_scale(maximum), rng.integers(math.comb(maximum, 5), size=256)]
            expected = np.asarray([unrank_combination(int(rank), maximum) for rank in ranks])
            with self.subTest(maximum=maximum):
                np.testing.assert_array_equal(unrank_many(ranks, maximum), expected)
                frame = draws([tuple(combination) for combination in expected], [maximum] * len(ranks))
                records = RecordFeaturizer().fit(frame).transform(frame)
                features = candidate_features(ranks, maximum)
                np.testing.assert_array_equal(features[:, :45], records[:, :45])
                np.testing.assert_array_equal(features[:, 45:50], records[:, 90:95])
                np.testing.assert_array_equal(features[:, 50], records[:, 95])
                np.testing.assert_allclose(features[:, 51], features[:, 50] ** 2, rtol=2e-7)
                self.assertEqual(features.dtype, np.float32)
                np.testing.assert_array_equal(features[:, 52], np.float32(maximum / 45))

    def test_batch_unranking_rejects_invalid_indices(self):
        for ranks in [[-1], [math.comb(45, 5)], [1.0], [True], [[0]], np.asarray([2 ** 64 - 1], dtype=np.uint64)]:
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                unrank_many(ranks, 45)

    def test_candidates_are_deterministic_order_invariant_and_seeded(self):
        expected = candidate_ranks(self.history, 45, count=20, seed=7)
        np.testing.assert_array_equal(expected, candidate_ranks(self.history, 45, 20, 7))
        np.testing.assert_array_equal(expected, candidate_ranks(self.history.iloc[::-1], 45, 20, 7))
        self.assertFalse(np.array_equal(expected, candidate_ranks(self.history, 45, 20, 8)))
        self.assertEqual(len(expected), len(set(expected)))
        self.assertEqual(len(expected), 20)
        self.assertTrue(np.all(np.diff(expected) > 0))

    def test_incremental_history_matches_every_prefix_across_pool_changes(self):
        history = draws([(1, 2, 3, 4, 38), (2, 8, 17, 26, 40), (3, 9, 20, 33, 42),
                         (1, 2, 3, 4, 38), (5, 11, 22, 34, 45)], [38, 40, 42, 45, 45])
        state = CandidateHistory()
        for index in range(len(history) + 1):
            for maximum in [38, 40, 42, 45]:
                for count in [1, 2, 7]:
                    with self.subTest(prefix=index, maximum=maximum, count=count):
                        expected = candidate_ranks(history.iloc[:index], maximum, count, seed=17)
                        np.testing.assert_array_equal(state.candidates(maximum, count, seed=17), expected)
            if index < len(history):
                row = history.iloc[index]
                state.append(row.combination, int(row.maximum))
        for maximum in [38, 45]:
            np.testing.assert_array_equal(state.candidates(maximum, count=16),
                                          CandidateHistory(history.iloc[::-1]).candidates(maximum, count=16))

    def test_candidate_history_reuses_pool_cache_and_keeps_proposals_out_of_history(self):
        state = CandidateHistory(self.history)
        expected = state.candidates(45, count=12)
        with patch("set_data.rank_combination", wraps=rank_combination) as rank:
            np.testing.assert_array_equal(state.candidates(45, count=12), expected)
            self.assertEqual(rank.call_count, 0)
            state.append((5, 11, 22, 34, 45), 45)
            self.assertEqual(rank.call_count, 1)
            state.candidates(45, count=12)
            self.assertEqual(rank.call_count, 1)

    def test_invalid_append_leaves_history_unchanged(self):
        state = CandidateHistory(self.history)
        expected = state.candidates(45, count=12)
        for combination, maximum in [((1, 1, 2, 3, 4), 45), ((1, 2, 3, 4, 45), 42),
                                     ((1, 2, 3, 4, 5), 46), ((1, 2, 3, 4, 5), True),
                                     ((1.0, 2, 3, 4, 5), 45), (None, 45)]:
            with self.subTest(combination=combination, maximum=maximum), self.assertRaises(ValueError):
                state.append(combination, maximum)
            np.testing.assert_array_equal(state.candidates(45, count=12), expected)

    def test_seen_exclusion_uses_combination_identity_across_pools(self):
        repeated = (2, 3, 4, 5, 6)
        history = draws([repeated, repeated, (1, 2, 3, 4, 7)], [6, 7, 7])
        result = candidate_ranks(history, 7, count=math.comb(7, 5) - 2)
        decoded = {tuple(unrank_combination(int(rank), 7)) for rank in result}
        self.assertEqual(len(decoded), math.comb(7, 5) - 2)
        self.assertNotIn(repeated, decoded)
        self.assertNotIn((1, 2, 3, 4, 7), decoded)
        self.assertTrue(all(len(set(c)) == 5 and min(c) >= 1 and max(c) <= 7 for c in decoded))
        # A combination containing 7 cannot block any candidate in the smaller pool.
        smaller = candidate_ranks(history, 6, count=5)
        self.assertEqual(set(smaller), set(range(6)) - {rank_combination(repeated, 6)})

    def test_historical_repeats_are_retained_in_record_features(self):
        history = draws([(1, 2, 3, 4, 5)] * 2, [38, 40])
        record = RecordFeaturizer().fit(history).transform(history)
        self.assertEqual(record.shape, (2, 98))
        self.assertNotEqual(float(record[0, 96]), float(record[1, 96]))
        self.assertNotEqual(float(record[0, 0]), float(record[1, 0]))

    def test_candidate_anchors_use_only_recomputed_history_ranks(self):
        expected_used = {rank_combination(c, 45) for c in self.history.combination}
        normalized = [rank_combination(c, pool) / rank_scale(pool)
                      for c, pool in zip(self.history.combination, self.history.maximum)]
        median = unused_rank(float(np.median(normalized)) * rank_scale(45), expected_used, 45)
        mean = unused_rank(math.fsum(normalized) / len(normalized) * rank_scale(45),
                           expected_used | {median}, 45)
        expected = candidate_ranks(self.history, 45, count=16)
        self.assertIn(median, expected)
        self.assertIn(mean, expected)
        corrupted = self.history.assign(rank=-99, normalized_rank=999)
        np.testing.assert_array_equal(expected, candidate_ranks(corrupted, 45, count=16))
        np.testing.assert_array_equal(RecordFeaturizer().fit(self.history).transform(self.history),
                                      RecordFeaturizer().fit(corrupted).transform(corrupted))
        self.assertEqual(list(inspect.signature(candidate_ranks).parameters),
                         ["history", "maximum", "count", "seed"])

    def test_candidate_generation_does_not_inspect_or_mutate_future_rows(self):
        before = self.history.copy(deep=True)
        first = candidate_ranks(self.history.iloc[:2], 45, count=12)
        changed_future = self.history.copy(deep=True)
        changed_future.at[2, "combination"] = (41, 42, 43, 44, 45)
        changed_future.at[2, "maximum"] = 45
        np.testing.assert_array_equal(first, candidate_ranks(changed_future.iloc[:2], 45, count=12))
        pd.testing.assert_frame_equal(before, self.history)

    def test_exhaustion_and_tiny_pools(self):
        np.testing.assert_array_equal(candidate_ranks(pd.DataFrame(), 5, count=1), [0])
        exhausted = draws([(1, 2, 3, 4, 5)], [5])
        with self.assertRaisesRegex(ValueError, "only 0 unseen"):
            candidate_ranks(exhausted, 5, count=1)
        nearly = draws(list(itertools.combinations(range(1, 7), 5))[:5], [6] * 5)
        np.testing.assert_array_equal(candidate_ranks(nearly, 6, count=1), [5])
        with self.assertRaisesRegex(ValueError, "only 1 unseen"):
            candidate_ranks(nearly, 6, count=2)

    def test_invalid_pools_ranks_counts_and_draws_are_rejected(self):
        for maximum in [4, 46, 45.0, True]:
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                candidate_features([0], maximum)
        for ranks in [[-1], [math.comb(45, 5)], [1.5], [True], [[0]]]:
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                candidate_features(ranks, 45)
        for count in [0, -1, 1.5, True]:
            with self.subTest(count=count), self.assertRaises(ValueError):
                candidate_ranks(self.history, 45, count=count)
        for combination in [(1, 1, 2, 3, 4), (0, 2, 3, 4, 5), (1, 2, 3, 4, 39),
                            (1, 2, 3, 4), (True, 2, 3, 4, 5), (1.0, 2, 3, 4, 5)]:
            invalid = draws([combination], [38])
            with self.subTest(combination=combination), self.assertRaises(ValueError):
                RecordFeaturizer().fit(invalid)
        with self.assertRaises(ValueError):
            RecordFeaturizer().fit(self.history.assign(date=pd.NaT))


if __name__ == "__main__":
    unittest.main()
