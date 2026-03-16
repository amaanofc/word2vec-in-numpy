"""
Tests for the negative sampling and training-pair generation modules.

Verifies:
  - Unigram table distribution matches count^{3/4}
  - Training pair generation produces valid pairs
  - Batch creation produces correct shapes
  - Subsampling reduces frequent word counts
"""

import numpy as np
import pytest

from word2vec.core.sampler import (
    build_unigram_table,
    sample_negatives,
    generate_training_pairs,
    create_batches,
)


class TestUnigramTable:
    """Test the unigram noise distribution table."""

    def test_shape(self):
        counts = np.array([1000, 500, 100, 50, 10])
        table = build_unigram_table(counts, table_size=10000)
        assert table.shape == (10000,)

    def test_distribution_follows_power_law(self):
        """Table entries should follow count^{3/4} distribution."""
        counts = np.array([10000, 1000, 100, 10], dtype=np.int64)
        table = build_unigram_table(counts, table_size=100000)

        # Count occurrences of each word in the table
        unique, table_counts = np.unique(table, return_counts=True)

        # Expected: proportional to count^{3/4}
        expected = counts.astype(np.float64) ** 0.75
        expected /= expected.sum()

        observed = np.zeros(len(counts))
        for u, c in zip(unique, table_counts):
            observed[u] = c
        observed /= observed.sum()

        # Should be approximately equal (within 5% tolerance)
        assert np.allclose(observed, expected, atol=0.05), (
            f"Distribution mismatch: observed={observed}, expected={expected}"
        )

    def test_all_words_present(self):
        """Every word with count > 0 should appear in the table."""
        counts = np.array([1000, 500, 100, 50, 10])
        table = build_unigram_table(counts, table_size=10000)
        unique = np.unique(table)
        assert len(unique) == 5

    def test_single_word(self):
        """Table with one word should be all that word's index."""
        counts = np.array([1000])
        table = build_unigram_table(counts, table_size=100)
        assert np.all(table == 0)


class TestNegativeSampling:
    """Test negative sample generation."""

    def test_shape(self):
        counts = np.array([1000, 500, 100])
        table = build_unigram_table(counts, table_size=1000)
        negs = sample_negatives(table, batch_size=32, num_negatives=5)
        assert negs.shape == (32, 5)

    def test_valid_indices(self):
        counts = np.array([1000, 500, 100])
        table = build_unigram_table(counts, table_size=1000)
        negs = sample_negatives(table, batch_size=100, num_negatives=10)
        assert np.all(negs >= 0)
        assert np.all(negs < 3)


class TestTrainingPairs:
    """Test training pair generation."""

    def test_basic_generation(self):
        """Should produce (center, context) pairs."""
        token_ids = np.array([0, 1, 2, 3, 4, 1, 2, 0, 3, 4])
        subsample_probs = np.ones(5)  # keep all tokens
        pairs = generate_training_pairs(
            token_ids, subsample_probs, max_window=2,
            rng=np.random.default_rng(42)
        )
        assert len(pairs) > 0
        for center, context in pairs:
            assert 0 <= center < 5
            assert 0 <= context < 5

    def test_subsampling_reduces_pairs(self):
        """With heavy subsampling, fewer pairs should be generated."""
        token_ids = np.arange(100) % 10  # 10 word types
        keep_all = np.ones(10)
        keep_few = np.full(10, 0.1)

        pairs_all = generate_training_pairs(
            token_ids, keep_all, max_window=3, rng=np.random.default_rng(0)
        )
        pairs_few = generate_training_pairs(
            token_ids, keep_few, max_window=3, rng=np.random.default_rng(0)
        )
        assert len(pairs_few) < len(pairs_all)

    def test_empty_corpus(self):
        """Should handle empty input gracefully."""
        pairs = generate_training_pairs(
            np.array([], dtype=np.int32),
            np.array([]),
            max_window=5,
        )
        assert len(pairs) == 0


class TestBatching:
    """Test batch creation from training pairs."""

    def test_batch_shapes(self):
        """Batches should have correct shapes."""
        pairs = [(0, 1), (1, 2), (2, 3), (3, 4)] * 100
        counts = np.array([1000, 500, 100, 50, 10])
        table = build_unigram_table(counts, table_size=1000)

        batches = create_batches(
            pairs, table,
            batch_size=32, num_negatives=5,
            rng=np.random.default_rng(42),
        )

        assert len(batches) > 0
        for batch in batches:
            B = batch.batch_size
            assert batch.center_ids.shape == (B,)
            assert batch.context_ids.shape == (B,)
            assert batch.neg_ids.shape == (B, 5)

    def test_shared_negatives(self):
        """Shared negatives should be identical across batch."""
        pairs = [(0, 1), (1, 2)] * 50
        counts = np.array([1000, 500, 100])
        table = build_unigram_table(counts, table_size=1000)

        batches = create_batches(
            pairs, table,
            batch_size=16, num_negatives=5,
            shared_negatives=True,
            rng=np.random.default_rng(42),
        )

        for batch in batches:
            # All rows of neg_ids should be the same
            for k in range(batch.neg_ids.shape[1]):
                assert np.all(batch.neg_ids[:, k] == batch.neg_ids[0, k])
