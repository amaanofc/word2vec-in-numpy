"""
PMI Factorization Analysis — Levy & Goldberg (NIPS 2014).

Demonstrates that SGNS training implicitly factorizes a shifted PMI matrix:

    u_c^T v_w  ≈  PMI(w,c) - log(k)

where k is the number of negative samples.

This module:
  1. Computes the empirical co-occurrence matrix from the corpus.
  2. Derives the PMI and shifted-PMI (SPMI) matrices.
  3. Compares W_in @ W_out^T to SPMI via Frobenius norm.
  4. Tracks reconstruction error across training snapshots.

References:
    - Levy & Goldberg, "Neural Word Embedding as Implicit Matrix Factorization",
      NIPS 2014. https://papers.nips.cc/paper/5477
    - gabormelli.com/RKB/Levy_&_Goldberg,_2014
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
import matplotlib.pyplot as plt

from word2vec.data.preprocess import Vocabulary

console = Console()


def build_cooccurrence_matrix(
    token_ids: np.ndarray,
    vocab_size: int,
    window_size: int = 5,
    subset_size: int | None = None,
) -> np.ndarray:
    """Build a word-context co-occurrence count matrix.

    For efficiency, we restrict to the top `subset_size` words.

    Args:
        token_ids:   Array of integer token IDs from the corpus.
        vocab_size:  Total vocabulary size.
        window_size: Symmetric context window half-size.
        subset_size: Number of top words to include (default: min(5000, vocab_size)).

    Returns:
        cooccurrence: Shape (S, S) matrix where S = subset_size.
                      cooccurrence[i,j] = count of (word_i, word_j) co-occurrences.
    """
    if subset_size is None:
        subset_size = min(5000, vocab_size)

    console.print(f"[bold blue]Building co-occurrence matrix[/bold blue] "
                  f"(top {subset_size} words, window={window_size})…")

    cooccurrence = np.zeros((subset_size, subset_size), dtype=np.float64)
    n = len(token_ids)

    for i in range(n):
        center = token_ids[i]
        if center >= subset_size:
            continue

        start = max(0, i - window_size)
        end = min(n, i + window_size + 1)

        for j in range(start, end):
            if j == i:
                continue
            context = token_ids[j]
            if context >= subset_size:
                continue
            cooccurrence[center, context] += 1.0

    console.print(f"  [green]✓[/green] Total co-occurrences: {cooccurrence.sum():,.0f}")
    return cooccurrence


def compute_pmi_matrix(
    cooccurrence: np.ndarray,
    num_negatives: int = 5,
    smooth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PMI and shifted-PMI matrices from co-occurrence counts.

    PMI(w,c) = log( P(w,c) / (P(w) * P(c)) )
    SPMI(w,c) = PMI(w,c) - log(k)

    where k = num_negatives.

    We use Laplace smoothing to handle zero counts.

    Args:
        cooccurrence: Shape (S, S) co-occurrence count matrix.
        num_negatives: Number of negative samples k.
        smooth:        Laplace smoothing constant.

    Returns:
        pmi:  Shape (S, S) PMI matrix.
        spmi: Shape (S, S) shifted-PMI matrix (PMI - log k).
    """
    # Add smoothing
    D = cooccurrence + smooth
    total = D.sum()

    # Joint probability P(w,c) = D[w,c] / total
    P_joint = D / total

    # Marginal probabilities
    P_word = D.sum(axis=1) / total      # P(w)
    P_context = D.sum(axis=0) / total   # P(c)

    # PMI = log(P(w,c) / (P(w) * P(c)))
    expected = np.outer(P_word, P_context)
    pmi = np.log(P_joint / (expected + 1e-20))

    # Shifted PMI = PMI - log(k)
    spmi = pmi - np.log(num_negatives)

    console.print(f"  PMI range:  [{pmi.min():.2f}, {pmi.max():.2f}]")
    console.print(f"  SPMI range: [{spmi.min():.2f}, {spmi.max():.2f}]")

    return pmi, spmi


def compute_reconstruction_error(
    W_in: np.ndarray,
    W_out: np.ndarray,
    spmi: np.ndarray,
    subset_size: int | None = None,
) -> dict[str, float]:
    """Compute how well W_in @ W_out^T approximates the shifted-PMI matrix.

    Reconstruction error = ‖ W_in_sub @ W_out_sub^T - SPMI ‖_F

    Args:
        W_in:        Shape (V, d) input embedding matrix.
        W_out:       Shape (V, d) output embedding matrix.
        spmi:        Shape (S, S) shifted-PMI matrix.
        subset_size: Number of words (rows) to use. Must match spmi dimensions.

    Returns:
        Dict with:
            - "frobenius_norm": ‖W_sub W_sub^T - SPMI‖_F
            - "mean_abs_error": mean |W_sub W_sub^T - SPMI|
            - "cosine_correlation": correlation between flattened matrices
    """
    S = spmi.shape[0]
    if subset_size is not None:
        S = min(S, subset_size)

    # Restrict embeddings to the subset
    W_in_sub = W_in[:S]    # (S, d)
    W_out_sub = W_out[:S]  # (S, d)

    # Reconstruction: W_in_sub @ W_out_sub^T → (S, S)
    reconstruction = W_in_sub @ W_out_sub.T

    # Compute errors
    diff = reconstruction - spmi[:S, :S]
    frob = float(np.linalg.norm(diff, "fro"))
    mae = float(np.mean(np.abs(diff)))

    # Flattened cosine correlation
    r_flat = reconstruction.flatten()
    s_flat = spmi[:S, :S].flatten()
    cos_corr = float(
        np.dot(r_flat, s_flat) /
        (np.linalg.norm(r_flat) * np.linalg.norm(s_flat) + 1e-10)
    )

    return {
        "frobenius_norm": frob,
        "mean_abs_error": mae,
        "cosine_correlation": cos_corr,
    }


def run_pmi_analysis(
    model_path: Path,
    vocab_path: Path,
    token_ids: np.ndarray,
    num_negatives: int = 5,
    window_size: int = 5,
    subset_size: int = 2000,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Full PMI factorization analysis pipeline.

    Loads a trained model, builds the empirical PMI matrix, and
    computes reconstruction error to validate the Levy & Goldberg result.

    Args:
        model_path:    Path to saved model (.npz).
        vocab_path:    Path to saved vocabulary (.json).
        token_ids:     Corpus token IDs.
        num_negatives: Number of negative samples used in training.
        window_size:   Window size used in training.
        subset_size:   Number of top words for PMI computation.
        save_dir:      Directory to save analysis outputs.

    Returns:
        Analysis results dictionary.
    """
    from word2vec.core.model import SGNSModel

    console.print("\n[bold green]═══ PMI Factorization Analysis ═══[/bold green]")

    # Load model
    model = SGNSModel.load(model_path)
    vocab = Vocabulary.load(vocab_path)
    console.print(f"  Model: {model.vocab_size} words × {model.embed_dim}D")

    # Build co-occurrence matrix
    cooccurrence = build_cooccurrence_matrix(
        token_ids, vocab.size, window_size, subset_size
    )

    # Compute PMI / SPMI
    pmi, spmi = compute_pmi_matrix(cooccurrence, num_negatives)

    # Compute reconstruction error
    results = compute_reconstruction_error(model.W_in, model.W_out, spmi, subset_size)

    # Print results
    table = Table(title="PMI Factorization — Reconstruction Quality")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Frobenius Norm", f"{results['frobenius_norm']:.4f}")
    table.add_row("Mean Absolute Error", f"{results['mean_abs_error']:.4f}")
    table.add_row("Cosine Correlation", f"{results['cosine_correlation']:.4f}")
    console.print(table)

    # Optional: scatter plot of SPMI vs W_in @ W_out^T
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        S = min(subset_size, spmi.shape[0])
        reconstruction = model.W_in[:S] @ model.W_out[:S].T
        s_flat = spmi[:S, :S].flatten()
        r_flat = reconstruction.flatten()

        # Subsample for plotting (full matrix is huge)
        n_plot = min(50000, len(s_flat))
        idx = np.random.choice(len(s_flat), n_plot, replace=False)

        fig, ax = plt.subplots(figsize=(10, 8), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")
        ax.scatter(s_flat[idx], r_flat[idx], s=1, alpha=0.3, c="#4ECDC4")
        ax.plot(
            [s_flat.min(), s_flat.max()],
            [s_flat.min(), s_flat.max()],
            "r--", alpha=0.5, label="y = x (perfect factorization)"
        )
        ax.set_xlabel("Shifted PMI", fontsize=12, color="#e94560")
        ax.set_ylabel("W_in @ W_out^T", fontsize=12, color="#e94560")
        ax.set_title(
            "SGNS ≈ Shifted PMI Factorization (Levy & Goldberg)",
            fontsize=14, color="white", fontweight="bold",
        )
        ax.legend(facecolor="#16213e", edgecolor="#e94560")
        ax.grid(True, alpha=0.1)
        plt.tight_layout()
        plt.savefig(save_dir / "pmi_factorization.png", dpi=150)
        plt.close()
        console.print(f"  [green]✓ Scatter plot saved[/green]")

    return results
