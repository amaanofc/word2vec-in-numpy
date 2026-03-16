"""
Embedding visualization: PCA and t-SNE plots.

Generates publication-quality plots of word embeddings projected
into 2D, with optional group coloring for semantic cluster analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from rich.console import Console

from word2vec.data.preprocess import Vocabulary

console = Console()

# ── Style configuration ────────────────────────────────────────────────
plt.style.use("dark_background")
COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
    "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9",
]


def plot_pca(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    words: list[str] | None = None,
    groups: dict[str, list[str]] | None = None,
    top_n: int = 200,
    title: str = "Word Embeddings — PCA Projection",
    save_path: Path | None = None,
    figsize: tuple[int, int] = (14, 10),
) -> None:
    """Create a 2D PCA scatter plot of word embeddings.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        words:      Specific words to plot (overrides top_n).
        groups:     Dict of group_name → word_list for coloring.
        top_n:      If words is None, plot the top_n most frequent words.
        title:      Plot title.
        save_path:  Path to save the plot (PNG).
        figsize:    Figure size in inches.
    """
    # Select words to plot
    if groups:
        word_list = []
        for g_words in groups.values():
            word_list.extend(g_words)
    elif words:
        word_list = words
    else:
        word_list = [vocab.decode(i) for i in range(min(top_n, vocab.size))]

    # Filter to in-vocab words
    valid_words = [w for w in word_list if w in vocab]
    indices = [vocab.encode(w) for w in valid_words]

    if len(indices) < 2:
        console.print("[red]Not enough words in vocabulary for PCA plot[/red]")
        return

    # Extract and project
    vecs = embeddings[indices]
    pca = PCA(n_components=2)
    projected = pca.fit_transform(vecs)

    # Plot
    fig, ax = plt.subplots(figsize=figsize, facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    if groups:
        for i, (group_name, g_words) in enumerate(groups.items()):
            color = COLORS[i % len(COLORS)]
            group_mask = [w in g_words for w in valid_words]
            group_proj = projected[group_mask]
            group_words_valid = [w for w, m in zip(valid_words, group_mask) if m]

            ax.scatter(
                group_proj[:, 0], group_proj[:, 1],
                c=color, s=60, alpha=0.8, label=group_name,
                edgecolors="white", linewidths=0.5,
            )
            for j, word in enumerate(group_words_valid):
                ax.annotate(
                    word, (group_proj[j, 0], group_proj[j, 1]),
                    fontsize=8, color=color, alpha=0.9,
                    xytext=(5, 5), textcoords="offset points",
                )
        ax.legend(facecolor="#16213e", edgecolor="#e94560", fontsize=10)
    else:
        ax.scatter(
            projected[:, 0], projected[:, 1],
            c="#4ECDC4", s=40, alpha=0.7,
            edgecolors="white", linewidths=0.3,
        )
        for i, word in enumerate(valid_words):
            ax.annotate(
                word, (projected[i, 0], projected[i, 1]),
                fontsize=7, color="#FFEAA7", alpha=0.8,
                xytext=(3, 3), textcoords="offset points",
            )

    variance = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({variance[0]:.1%} variance)", fontsize=12, color="#e94560")
    ax.set_ylabel(f"PC2 ({variance[1]:.1%} variance)", fontsize=12, color="#e94560")
    ax.set_title(title, fontsize=16, color="white", fontweight="bold", pad=15)
    ax.grid(True, alpha=0.1)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        console.print(f"[green]✓ PCA plot saved to {save_path}[/green]")
    else:
        plt.show()
    plt.close()


def plot_tsne(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    words: list[str] | None = None,
    groups: dict[str, list[str]] | None = None,
    top_n: int = 200,
    perplexity: float = 30.0,
    title: str = "Word Embeddings — t-SNE Projection",
    save_path: Path | None = None,
    figsize: tuple[int, int] = (14, 10),
) -> None:
    """Create a 2D t-SNE scatter plot of word embeddings.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        words:      Specific words to plot.
        groups:     Dict of group_name → word_list for coloring.
        top_n:      If words is None, plot the top_n most frequent words.
        perplexity: t-SNE perplexity parameter.
        title:      Plot title.
        save_path:  Path to save the plot (PNG).
        figsize:    Figure size in inches.
    """
    # Select words
    if groups:
        word_list = []
        for g_words in groups.values():
            word_list.extend(g_words)
    elif words:
        word_list = words
    else:
        word_list = [vocab.decode(i) for i in range(min(top_n, vocab.size))]

    valid_words = [w for w in word_list if w in vocab]
    indices = [vocab.encode(w) for w in valid_words]

    if len(indices) < 2:
        console.print("[red]Not enough words in vocabulary for t-SNE plot[/red]")
        return

    vecs = embeddings[indices]

    console.print("[dim]Running t-SNE (this may take a moment)…[/dim]")
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(indices) - 1),
        random_state=42,
        n_iter=1000,
    )
    projected = tsne.fit_transform(vecs)

    # Plot (same styling as PCA)
    fig, ax = plt.subplots(figsize=figsize, facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    if groups:
        for i, (group_name, g_words) in enumerate(groups.items()):
            color = COLORS[i % len(COLORS)]
            group_mask = [w in g_words for w in valid_words]
            group_proj = projected[group_mask]
            group_words_valid = [w for w, m in zip(valid_words, group_mask) if m]

            ax.scatter(
                group_proj[:, 0], group_proj[:, 1],
                c=color, s=60, alpha=0.8, label=group_name,
                edgecolors="white", linewidths=0.5,
            )
            for j, word in enumerate(group_words_valid):
                ax.annotate(
                    word, (group_proj[j, 0], group_proj[j, 1]),
                    fontsize=8, color=color, alpha=0.9,
                    xytext=(5, 5), textcoords="offset points",
                )
        ax.legend(facecolor="#16213e", edgecolor="#e94560", fontsize=10)
    else:
        ax.scatter(
            projected[:, 0], projected[:, 1],
            c="#4ECDC4", s=40, alpha=0.7,
            edgecolors="white", linewidths=0.3,
        )
        for i, word in enumerate(valid_words):
            ax.annotate(
                word, (projected[i, 0], projected[i, 1]),
                fontsize=7, color="#FFEAA7", alpha=0.8,
                xytext=(3, 3), textcoords="offset points",
            )

    ax.set_xlabel("t-SNE dim 1", fontsize=12, color="#e94560")
    ax.set_ylabel("t-SNE dim 2", fontsize=12, color="#e94560")
    ax.set_title(title, fontsize=16, color="white", fontweight="bold", pad=15)
    ax.grid(True, alpha=0.1)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        console.print(f"[green]✓ t-SNE plot saved to {save_path}[/green]")
    else:
        plt.show()
    plt.close()
