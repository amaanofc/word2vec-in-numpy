"""
Negative sampling and training-pair generation for SGNS.

Implements the three key sampling strategies from Mikolov et al. (2013):
  1. Subsampling of frequent words (stochastic discard)
  2. Dynamic context windows (uniform random radius)
  3. Noise distribution for negative sampling (unigram^{3/4})

References:
    - Mikolov et al. (2013), arXiv:1310.4546 §§2.3, 4
    - Optimized negative sampling: aegis4048.github.io
    - Parallelized SGNS strategies: acl.inf.ethz.ch/publications/hipc21-wordembed.pdf
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


# ── Negative-sample table ──────────────────────────────────────────────

def build_unigram_table(counts: np.ndarray, table_size: int = 10_000_000) -> np.ndarray:
    """Build a unigram noise distribution table for O(1) negative sampling.

    The sampling distribution is:

        P_neg(w) ∝ count(w)^{3/4}

    This power-law distortion gives rarer words a higher chance of being
    selected as negatives, which improves training signal (Mikolov et al. 2013).

    We pre-build a large table of word indices where each word appears
    proportionally to its distorted frequency, enabling O(1) sampling via
    uniform random index lookup.

    Args:
        counts:     Word counts array of shape (vocab_size,).
        table_size: Size of the alias table (default 10M, as in original C code).

    Returns:
        table: Array of shape (table_size,) with word indices.
    """
    # Distorted frequencies: count^{3/4}
    power = np.float64(0.75)
    distorted = counts.astype(np.float64) ** power
    distorted_sum = distorted.sum()

    # Normalize to get sampling probabilities
    probs = distorted / distorted_sum

    # Fill the table: each word gets floor(prob * table_size) entries
    table = np.zeros(table_size, dtype=np.int32)
    idx = 0
    cumulative = 0.0

    for word_id in range(len(counts)):
        cumulative += probs[word_id] * table_size
        while idx < table_size and idx < int(cumulative):
            table[idx] = word_id
            idx += 1

    # Fill any remaining slots (due to rounding)
    if idx < table_size:
        table[idx:] = table[idx - 1]

    return table


def sample_negatives(
    unigram_table: np.ndarray,
    batch_size: int,
    num_negatives: int,
    exclude_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Draw negative samples from the unigram noise distribution.

    Args:
        unigram_table: Pre-built table of shape (table_size,).
        batch_size:    Number of (center, context) pairs in the batch.
        num_negatives: Number of negatives K per pair.
        exclude_ids:   Optional array of shape (batch_size,) — context word IDs
                       to avoid re-drawing as negatives. If a collision occurs,
                       we accept it (following the original implementation, which
                       does not explicitly exclude positives from negatives).

    Returns:
        neg_ids: Array of shape (batch_size, num_negatives) with word indices.
    """
    # Random indices into the unigram table
    table_indices = np.random.randint(
        0, len(unigram_table), size=(batch_size, num_negatives)
    )
    return unigram_table[table_indices]


def sample_negatives_shared(
    unigram_table: np.ndarray,
    num_negatives: int,
) -> np.ndarray:
    """Draw a shared set of negatives for an entire batch.

    Sharing negatives reduces sampling overhead and can improve
    vectorization efficiency, as explored in parallel SGNS training
    (Khobare & Bischof, HiPC 2021).

    Args:
        unigram_table: Pre-built table of shape (table_size,).
        num_negatives: Number of shared negatives K.

    Returns:
        neg_ids: Array of shape (num_negatives,) with word indices.
    """
    table_indices = np.random.randint(0, len(unigram_table), size=num_negatives)
    return unigram_table[table_indices]


# ── Training pair generation ───────────────────────────────────────────

@dataclass
class TrainingBatch:
    """A batch of SGNS training pairs with negatives.

    Attributes:
        center_ids:  Shape (B,) — center word indices.
        context_ids: Shape (B,) — positive context word indices.
        neg_ids:     Shape (B, K) — negative word indices.
    """
    center_ids: np.ndarray
    context_ids: np.ndarray
    neg_ids: np.ndarray

    @property
    def batch_size(self) -> int:
        return len(self.center_ids)


def generate_training_pairs(
    token_ids: np.ndarray,
    subsample_probs: np.ndarray,
    max_window: int = 5,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int]]:
    """Generate (center, context) training pairs from a token-ID sequence.

    For each center position, we:
      1. Apply subsampling — randomly discard frequent tokens.
      2. Sample a dynamic window radius R ~ Uniform(1, max_window).
      3. Emit (center, context) for each context word within distance R.

    This follows §4 of Mikolov et al. (2013): dynamic windows effectively
    weight closer context words more heavily (a word at distance 1 always
    appears in the window; a word at distance W appears with probability 1/W).

    Args:
        token_ids:       1-D array of integer token IDs.
        subsample_probs: Keep probabilities per word ID, shape (vocab_size,).
        max_window:      Maximum context window half-size W.
        rng:             NumPy random generator (for reproducibility).

    Returns:
        List of (center_id, context_id) pairs.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(token_ids)

    # Pre-compute subsampling mask (vectorized)
    keep_probs = subsample_probs[token_ids]
    keep_mask = rng.random(n) < keep_probs

    # Indices of kept tokens
    kept_positions = np.where(keep_mask)[0]
    kept_ids = token_ids[kept_positions]

    pairs: list[tuple[int, int]] = []

    # For each kept center position, sample a dynamic window
    window_radii = rng.integers(1, max_window + 1, size=len(kept_positions))

    for i, (pos, center_id, radius) in enumerate(zip(kept_positions, kept_ids, window_radii)):
        # Context window: [pos - radius, pos + radius], excluding pos itself
        start = max(0, pos - radius)
        end = min(n, pos + radius + 1)

        for ctx_pos in range(start, end):
            if ctx_pos == pos:
                continue
            ctx_id = token_ids[ctx_pos]
            # Also subsample context words
            if keep_mask[ctx_pos]:
                pairs.append((center_id, ctx_id))

    return pairs


def create_batches(
    pairs: list[tuple[int, int]],
    unigram_table: np.ndarray,
    batch_size: int = 512,
    num_negatives: int = 5,
    shared_negatives: bool = False,
    rng: np.random.Generator | None = None,
) -> list[TrainingBatch]:
    """Convert (center, context) pairs into batches with negative samples.

    Args:
        pairs:             List of (center_id, context_id) tuples.
        unigram_table:     Pre-built unigram noise table.
        batch_size:        Number of pairs per batch.
        num_negatives:     Number of negative samples K per pair.
        shared_negatives:  If True, share negatives across the batch (ablation).
        rng:               NumPy random generator.

    Returns:
        List of TrainingBatch objects.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Shuffle pairs
    indices = rng.permutation(len(pairs))

    batches: list[TrainingBatch] = []

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch_pairs = [pairs[i] for i in batch_indices]

        centers = np.array([p[0] for p in batch_pairs], dtype=np.int32)
        contexts = np.array([p[1] for p in batch_pairs], dtype=np.int32)
        B = len(centers)

        if shared_negatives:
            # All pairs share the same set of negatives
            shared_negs = sample_negatives_shared(unigram_table, num_negatives)
            neg_ids = np.tile(shared_negs, (B, 1))  # (B, K)
        else:
            neg_ids = sample_negatives(unigram_table, B, num_negatives)

        batches.append(TrainingBatch(
            center_ids=centers,
            context_ids=contexts,
            neg_ids=neg_ids,
        ))

    return batches
