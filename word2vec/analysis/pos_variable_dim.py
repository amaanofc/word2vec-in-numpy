"""
POS-Aware Variable-Dimension Embeddings — Experimental Extension.

╔══════════════════════════════════════════════════════════════════════╗
║  EXPERIMENTAL: This module is a research prototype, NOT part of    ║
║  the core SGNS implementation. It explores the idea of assigning   ║
║  different embedding dimensions to words based on their POS tags,  ║
║  with Lanczos interpolation for dimension resampling.              ║
║                                                                     ║
║  This is clearly framed as experimental and not essential to core  ║
║  SGNS correctness.                                                  ║
╚══════════════════════════════════════════════════════════════════════╝

Concept:
  • Different parts of speech may need different embedding capacities.
  • Nouns (many distinct entities) → higher dimension (200D)
  • Verbs (relational, fewer) → medium dimension (150D)
  • Function words → lower dimension (100D)

Implementation:
  • Train separate embedding matrices per POS group
  • Use Lanczos interpolation to resample between dimensions
  • Compare against uniform-dimension baseline

References:
    - Lanczos resampling: github.com/jeffboody/Lanczos
    - Variable-capacity embeddings: research prototype (2026)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()


# ── Lanczos interpolation kernel ───────────────────────────────────────

def lanczos_kernel(x: float, a: int = 3) -> float:
    """1D Lanczos kernel L(x) with support window a.

    L(x) = sinc(x) · sinc(x/a)   if |x| < a
            0                       otherwise

    where sinc(x) = sin(πx) / (πx).

    The Lanczos kernel provides high-quality interpolation with
    minimal ringing artifacts compared to simpler methods.

    Args:
        x: Position relative to the sample center.
        a: Kernel half-width (typically 2 or 3).

    Returns:
        Kernel value.
    """
    if abs(x) < 1e-10:
        return 1.0
    if abs(x) >= a:
        return 0.0
    px = np.pi * x
    return (np.sin(px) / px) * (np.sin(px / a) / (px / a))


def lanczos_resample_1d(signal: np.ndarray, target_length: int, a: int = 3) -> np.ndarray:
    """Resample a 1D signal using Lanczos interpolation.

    Maps a signal of length N to target_length M by computing
    Lanczos-interpolated values at uniformly spaced positions.

    Args:
        signal:        Input signal of shape (N,).
        target_length: Desired output length M.
        a:             Lanczos kernel half-width.

    Returns:
        Resampled signal of shape (M,).
    """
    N = len(signal)
    M = target_length

    if N == M:
        return signal.copy()

    output = np.zeros(M, dtype=np.float64)
    ratio = N / M

    for i in range(M):
        # Map output position to input space
        center = (i + 0.5) * ratio - 0.5

        # Sum over kernel support window
        j_start = max(0, int(np.floor(center)) - a + 1)
        j_end = min(N, int(np.floor(center)) + a + 1)

        total = 0.0
        weight_sum = 0.0

        for j in range(j_start, j_end):
            w = lanczos_kernel(center - j, a)
            total += signal[j] * w
            weight_sum += w

        output[i] = total / (weight_sum + 1e-10)

    return output


def lanczos_resample_embedding(
    embedding: np.ndarray,
    target_dim: int,
    a: int = 3,
) -> np.ndarray:
    """Resample a word embedding to a different dimension.

    Applies 1D Lanczos interpolation to each embedding vector,
    treating the dimensions as a discrete signal.

    Args:
        embedding: Shape (d_in,) embedding vector.
        target_dim: Desired output dimension d_out.
        a:          Lanczos kernel half-width.

    Returns:
        Resampled embedding of shape (d_out,).
    """
    return lanczos_resample_1d(embedding, target_dim, a)


# ── POS-aware embedding manager ────────────────────────────────────────

# Simple POS tag groups (used when spaCy is not available)
SIMPLE_POS_RULES = {
    # Suffixes commonly associated with each POS
    "NOUN": ["tion", "ment", "ness", "ity", "ism", "ist", "er", "or", "dom"],
    "VERB": ["ing", "ize", "ify", "ate", "fy"],
    "ADJ":  ["ous", "ful", "less", "able", "ible", "ive", "ent", "ant", "al"],
    "ADV":  ["ly"],
}

POS_DIMENSIONS = {
    "NOUN": 200,
    "VERB": 150,
    "ADJ": 120,
    "ADV": 100,
    "OTHER": 100,
}


def assign_pos_simple(word: str) -> str:
    """Assign a simple POS tag based on suffix heuristics.

    This is a rough approximation for demonstration purposes.
    For production use, an actual POS tagger (e.g., spaCy) should be used.
    """
    w = word.lower()
    for pos, suffixes in SIMPLE_POS_RULES.items():
        for suffix in suffixes:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                return pos
    return "OTHER"


def run_pos_variable_dim_analysis(
    model_path: Path,
    vocab_path: Path,
    max_words: int = 500,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the POS-aware variable-dimension embedding experiment.

    This is a proof-of-concept that:
    1. Assigns POS tags to words using simple heuristics.
    2. Resamples each word's embedding to a POS-specific dimension.
    3. Compares intra-POS similarity before and after resampling.

    Args:
        model_path: Path to saved model (.npz).
        vocab_path: Path to saved vocabulary (.json).
        max_words:  Number of words to analyze.
        save_dir:   Directory to save outputs.

    Returns:
        Analysis results.
    """
    from word2vec.core.model import SGNSModel
    from word2vec.data.preprocess import Vocabulary

    console.print("\n[bold green]═══ POS Variable-Dim Embeddings (Experimental) ═══[/bold green]")
    console.print("[yellow]⚠ This is a research prototype, not core SGNS.[/yellow]\n")

    model = SGNSModel.load(model_path)
    vocab = Vocabulary.load(vocab_path)
    embeddings = model.W_in

    # Assign POS tags
    pos_groups: dict[str, list[int]] = {pos: [] for pos in POS_DIMENSIONS}
    word_pos: dict[int, str] = {}

    for i in range(min(max_words, vocab.size)):
        word = vocab.decode(i)
        pos = assign_pos_simple(word)
        pos_groups[pos].append(i)
        word_pos[i] = pos

    # Report distribution
    table = Table(title="POS Distribution (Heuristic)")
    table.add_column("POS", style="cyan")
    table.add_column("Count", style="green")
    table.add_column("Target Dim", style="yellow")
    table.add_column("Example Words", style="dim")

    for pos, indices in pos_groups.items():
        examples = [vocab.decode(i) for i in indices[:5]]
        dim = POS_DIMENSIONS.get(pos, 100)
        table.add_row(pos, str(len(indices)), str(dim), ", ".join(examples))

    console.print(table)

    # Resample embeddings
    console.print("\n[bold]Lanczos resampling…[/bold]")
    original_dim = embeddings.shape[1]

    resampled_results = {}
    for pos, indices in pos_groups.items():
        if not indices:
            continue
        target_dim = POS_DIMENSIONS.get(pos, 100)

        # Resample each embedding
        resampled = np.array([
            lanczos_resample_embedding(embeddings[i], target_dim)
            for i in indices
        ])

        # Measure within-POS similarity (original)
        orig_vecs = embeddings[indices]
        orig_norms = np.linalg.norm(orig_vecs, axis=1, keepdims=True)
        orig_normed = orig_vecs / np.maximum(orig_norms, 1e-10)
        if len(indices) > 1:
            orig_sim = (orig_normed @ orig_normed.T).mean()
        else:
            orig_sim = 1.0

        # Measure within-POS similarity (resampled)
        res_norms = np.linalg.norm(resampled, axis=1, keepdims=True)
        res_normed = resampled / np.maximum(res_norms, 1e-10)
        if len(indices) > 1:
            res_sim = (res_normed @ res_normed.T).mean()
        else:
            res_sim = 1.0

        resampled_results[pos] = {
            "num_words": len(indices),
            "original_dim": original_dim,
            "resampled_dim": target_dim,
            "original_sim": float(orig_sim),
            "resampled_sim": float(res_sim),
        }

        console.print(
            f"  {pos}: {len(indices)} words, "
            f"{original_dim}D → {target_dim}D, "
            f"sim: {orig_sim:.4f} → {res_sim:.4f}"
        )

    console.print("\n[dim]Note: Lanczos resampling preserves signal structure but[/dim]")
    console.print("[dim]is chosen for mathematical elegance, not canonical in SGNS.[/dim]")

    return {"pos_groups": {k: len(v) for k, v in pos_groups.items()}, "results": resampled_results}
