"""
Text preprocessing pipeline for SGNS training.

Handles tokenization, vocabulary construction with frequency-based filtering,
and subsampling probabilities following Mikolov et al. (2013).

References:
    - Mikolov et al., "Distributed Representations of Words and Phrases
      and their Compositionality" (2013). arXiv:1310.4546
    - Subsampling formula: P_keep(w) = min(1, sqrt(t/f_w) + t/f_w)
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from rich.console import Console
from rich.progress import track

console = Console()


# ── Vocabulary ─────────────────────────────────────────────────────────

@dataclass
class Vocabulary:
    """Word-level vocabulary with frequency statistics.

    Attributes:
        word2idx:      Mapping from word string → integer index.
        idx2word:      Mapping from integer index → word string.
        counts:        Raw token counts (indexed by word id).
        total_count:   Total number of tokens in the vocabulary.
        frequencies:   Relative frequencies f_w = count(w) / total.
        subsample_probs: Keep probabilities for subsampling (see §3.3).
    """
    word2idx: dict[str, int] = field(default_factory=dict)
    idx2word: dict[int, str] = field(default_factory=dict)
    counts: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    total_count: int = 0

    # ── Derived arrays (computed lazily) ──
    _frequencies: np.ndarray | None = field(default=None, repr=False)
    _subsample_probs: np.ndarray | None = field(default=None, repr=False)

    @property
    def size(self) -> int:
        """Number of words in vocabulary."""
        return len(self.word2idx)

    @property
    def frequencies(self) -> np.ndarray:
        """Relative word frequencies: f_w = count(w) / total."""
        if self._frequencies is None:
            self._frequencies = self.counts.astype(np.float64) / self.total_count
        return self._frequencies

    def compute_subsample_probs(self, threshold: float = 1e-5) -> np.ndarray:
        """Compute subsampling keep-probabilities.

        Following Mikolov et al. (2013), frequent words are stochastically
        discarded during training with probability:

            P_keep(w) = min(1, sqrt(t / f_w) + t / f_w)

        where t is a threshold (typically 1e-5) and f_w is the word's
        relative frequency.

        Args:
            threshold: Subsampling threshold t.

        Returns:
            Array of shape (vocab_size,) with keep probabilities.
        """
        f = self.frequencies
        # Avoid division by zero for words with zero frequency
        ratio = threshold / np.maximum(f, 1e-20)
        self._subsample_probs = np.minimum(1.0, np.sqrt(ratio) + ratio)
        return self._subsample_probs

    @property
    def subsample_probs(self) -> np.ndarray:
        if self._subsample_probs is None:
            return self.compute_subsample_probs()
        return self._subsample_probs

    def __contains__(self, word: str) -> bool:
        return word in self.word2idx

    def encode(self, word: str) -> int | None:
        """Convert word to index, or None if OOV."""
        return self.word2idx.get(word)

    def decode(self, idx: int) -> str:
        """Convert index to word."""
        return self.idx2word[idx]

    def save(self, path: Path) -> None:
        """Save vocabulary to a JSON file."""
        data = {
            "word2idx": self.word2idx,
            "counts": self.counts.tolist(),
            "total_count": self.total_count,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        """Load vocabulary from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        word2idx = data["word2idx"]
        idx2word = {int(v): k for k, v in word2idx.items()}
        counts = np.array(data["counts"], dtype=np.int64)
        return cls(
            word2idx=word2idx,
            idx2word=idx2word,
            counts=counts,
            total_count=data["total_count"],
        )


# ── Tokenization and vocabulary building ───────────────────────────────

def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenization (text8 is already cleaned).

    Args:
        text: Raw corpus text.

    Returns:
        List of lowercase word tokens.
    """
    return text.lower().split()


def build_vocabulary(
    tokens: Sequence[str],
    min_count: int = 5,
) -> tuple[Vocabulary, np.ndarray]:
    """Build vocabulary from token list with frequency filtering.

    Words appearing fewer than `min_count` times are discarded.

    Args:
        tokens:    List of word tokens from the corpus.
        min_count: Minimum frequency threshold (default 5, as in original W2V).

    Returns:
        vocab:     Vocabulary object with word<->index mappings and statistics.
        token_ids: NumPy array of token indices (filtered), shape (N,).
    """
    console.print(f"[bold blue]Building vocabulary[/bold blue] (min_count={min_count})…")

    # Count all tokens
    counter = Counter(tokens)
    total_raw = len(tokens)
    console.print(f"  Raw tokens: {total_raw:,}")
    console.print(f"  Unique words (before filtering): {len(counter):,}")

    # Filter by min_count and sort by frequency (descending)
    filtered = {
        word: count
        for word, count in counter.items()
        if count >= min_count
    }
    sorted_words = sorted(filtered.items(), key=lambda x: -x[1])

    # Build mappings
    word2idx: dict[str, int] = {}
    idx2word: dict[int, str] = {}
    counts_list: list[int] = []

    for idx, (word, count) in enumerate(sorted_words):
        word2idx[word] = idx
        idx2word[idx] = word
        counts_list.append(count)

    counts = np.array(counts_list, dtype=np.int64)
    total_count = int(counts.sum())

    vocab = Vocabulary(
        word2idx=word2idx,
        idx2word=idx2word,
        counts=counts,
        total_count=total_count,
    )

    console.print(f"  Vocabulary size (after filtering): {vocab.size:,}")
    console.print(f"  Retained tokens: {total_count:,} ({100*total_count/total_raw:.1f}%)")

    # Convert token list → ID array (skip OOV tokens)
    console.print("  Encoding corpus…")
    token_ids = np.array(
        [word2idx[t] for t in tokens if t in word2idx],
        dtype=np.int32,
    )

    return vocab, token_ids


# ── Full preprocessing pipeline ────────────────────────────────────────

def preprocess_corpus(
    corpus_path: Path,
    min_count: int = 5,
    subsample_threshold: float = 1e-5,
) -> tuple[Vocabulary, np.ndarray]:
    """End-to-end preprocessing: read → tokenize → build vocab → subsampling probs.

    Args:
        corpus_path:         Path to a plain-text corpus file (e.g. text8).
        min_count:           Minimum word frequency to keep.
        subsample_threshold: Subsampling threshold t (default 1e-5).

    Returns:
        vocab:     Vocabulary with computed subsampling probabilities.
        token_ids: Array of integer token IDs for the full corpus.
    """
    console.print(f"\n[bold]Preprocessing:[/bold] {corpus_path}")

    # Read
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Tokenize
    tokens = tokenize(text)

    # Build vocabulary
    vocab, token_ids = build_vocabulary(tokens, min_count=min_count)

    # Compute subsampling probabilities
    vocab.compute_subsample_probs(threshold=subsample_threshold)

    # Show top words
    console.print("\n  [dim]Top 10 words:[/dim]")
    for i in range(min(10, vocab.size)):
        word = vocab.idx2word[i]
        freq = vocab.frequencies[i]
        keep = vocab.subsample_probs[i]
        console.print(f"    {i:4d}  {word:15s}  freq={freq:.6f}  P_keep={keep:.4f}")

    return vocab, token_ids
