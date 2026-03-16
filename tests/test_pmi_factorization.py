"""
Tests for PMI factorization analysis.

Verifies PMI computation on toy data where the expected values
can be computed by hand.
"""

import numpy as np
import pytest

from word2vec.analysis.pmi_factorization import (
    build_cooccurrence_matrix,
    compute_pmi_matrix,
    compute_reconstruction_error,
)


class TestCooccurrence:
    """Test co-occurrence matrix construction."""

    def test_simple_corpus(self):
        """Test on a tiny corpus where counts can be verified by hand."""
        # Corpus: "0 1 0 1 0" with window=1
        token_ids = np.array([0, 1, 0, 1, 0])
        cooc = build_cooccurrence_matrix(token_ids, vocab_size=2, window_size=1, subset_size=2)

        # Word 0 appears at positions 0, 2, 4
        # Word 1 appears at positions 1, 3
        # Co-occurrences with window=1:
        #   pos 0 (word 0): right neighbor is word 1 → (0,1)
        #   pos 1 (word 1): left=word 0, right=word 0 → (1,0) × 2
        #   pos 2 (word 0): left=word 1, right=word 1 → (0,1) × 2
        #   pos 3 (word 1): left=word 0, right=word 0 → (1,0) × 2
        #   pos 4 (word 0): left=word 1 → (0,1)
        assert cooc[0, 1] > 0
        assert cooc[1, 0] > 0
        assert cooc[0, 0] == 0  # no self-context (words at distance > 1)
        assert cooc[1, 1] == 0

    def test_symmetric(self):
        """Co-occurrence should be symmetric."""
        token_ids = np.random.randint(0, 5, size=100)
        cooc = build_cooccurrence_matrix(token_ids, vocab_size=5, window_size=3, subset_size=5)
        assert np.allclose(cooc, cooc.T)


class TestPMI:
    """Test PMI computation."""

    def test_pmi_properties(self):
        """PMI should be centered around 0 for random co-occurrence."""
        # Uniform co-occurrence
        cooc = np.ones((10, 10)) * 100
        np.fill_diagonal(cooc, 0)
        pmi, spmi = compute_pmi_matrix(cooc, num_negatives=5, smooth=1.0)

        # With uniform co-occurrence, PMI should be near 0
        off_diag = pmi[~np.eye(10, dtype=bool)]
        assert abs(np.mean(off_diag)) < 0.5

    def test_spmi_shift(self):
        """SPMI should be PMI - log(k)."""
        cooc = np.random.rand(5, 5) * 100 + 1
        k = 5
        pmi, spmi = compute_pmi_matrix(cooc, num_negatives=k, smooth=1.0)
        expected_spmi = pmi - np.log(k)
        assert np.allclose(spmi, expected_spmi)


class TestReconstruction:
    """Test reconstruction error computation."""

    def test_perfect_factorization(self):
        """If W_in @ W_out^T exactly equals SPMI, error should be ~0."""
        S, d = 10, 5
        W_in = np.random.randn(S, d)
        spmi = W_in @ W_in.T  # W_out = W_in for perfect reconstruction

        result = compute_reconstruction_error(W_in, W_in, spmi, subset_size=S)
        assert result["frobenius_norm"] < 1e-10
        assert result["mean_abs_error"] < 1e-10

    def test_error_increases_with_noise(self):
        """Adding noise to SPMI should increase reconstruction error."""
        S, d = 10, 5
        W_in = np.random.randn(S, d)
        W_out = np.random.randn(S, d)
        reconstruction = W_in @ W_out.T

        result_perfect = compute_reconstruction_error(W_in, W_out, reconstruction, S)
        result_noisy = compute_reconstruction_error(
            W_in, W_out, reconstruction + np.random.randn(S, S) * 5, S
        )

        assert result_noisy["frobenius_norm"] > result_perfect["frobenius_norm"]
