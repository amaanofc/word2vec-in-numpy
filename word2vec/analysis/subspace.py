"""
Semantic subspace analysis.

Explores the hypothesis that semantically related words form
low-dimensional subspaces in the embedding space. For each semantic
group, we compute principal components and measure how well within-group
similarities improve under subspace projection.

Inspired by semantic-subspace methods (e.g., Feucht et al., 2020) but
kept simple and grounded: PCA on word groups + projection analysis.

This is a post-training analysis module that reads saved embeddings.

References:
    - "Semantic Sentence Embeddings via Subspace Analysis" (2020).
      arXiv:2002.09620v1
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from rich.console import Console
from rich.table import Table

from word2vec.data.preprocess import Vocabulary

console = Console()


# ── Built-in semantic groups for analysis ──────────────────────────────

SEMANTIC_GROUPS = {
    "countries": [
        "france", "germany", "italy", "spain", "china", "japan",
        "russia", "canada", "brazil", "india", "australia", "mexico",
        "egypt", "sweden", "portugal", "poland",
    ],
    "cities": [
        "paris", "london", "berlin", "tokyo", "rome", "moscow",
        "madrid", "beijing", "cairo", "sydney", "toronto", "mumbai",
    ],
    "animals": [
        "dog", "cat", "horse", "bear", "lion", "tiger", "elephant",
        "wolf", "eagle", "fish", "bird", "snake", "monkey", "rabbit",
    ],
    "colors": [
        "red", "blue", "green", "yellow", "black", "white",
        "orange", "purple", "brown", "gray", "pink", "gold",
    ],
    "numbers": [
        "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "hundred", "thousand", "million",
    ],
    "body_parts": [
        "hand", "head", "eye", "heart", "face", "arm", "foot",
        "blood", "bone", "brain", "hair", "mouth", "skin",
    ],
}


def compute_group_subspace(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    words: list[str],
    n_components: int = 3,
) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """Compute the principal subspace for a group of words.

    Args:
        embeddings:   Shape (V, d) embedding matrix.
        vocab:        Vocabulary object.
        words:        List of words in the semantic group.
        n_components: Number of principal components to retain.

    Returns:
        components: Shape (n_components, d) principal directions, or None.
        explained_variance: Explained variance ratios, or None.
        valid_words: Words that were actually found in vocab.
    """
    valid_words = [w for w in words if w in vocab]
    if len(valid_words) < n_components + 1:
        return None, None, valid_words

    indices = [vocab.encode(w) for w in valid_words]
    vecs = embeddings[indices]

    pca = PCA(n_components=min(n_components, len(valid_words) - 1))
    pca.fit(vecs)

    return pca.components_, pca.explained_variance_ratio_, valid_words


def measure_subspace_coherence(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    group_words: list[str],
    components: np.ndarray,
) -> dict[str, float]:
    """Measure how coherent a semantic group is under subspace projection.

    Computes:
      1. Original within-group cosine similarity (no projection).
      2. Projected within-group cosine similarity (projected onto subspace).
      3. Improvement ratio.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        group_words: Words in the group.
        components: Shape (n_components, d) principal directions.

    Returns:
        Dict with similarity metrics.
    """
    valid = [w for w in group_words if w in vocab]
    if len(valid) < 2:
        return {"original_sim": 0.0, "projected_sim": 0.0, "improvement": 0.0}

    indices = [vocab.encode(w) for w in valid]
    vecs = embeddings[indices]  # (N, d)

    # Normalize for cosine
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = vecs / np.maximum(norms, 1e-10)

    # Original pairwise cosine similarity
    sim_matrix = normed @ normed.T
    np.fill_diagonal(sim_matrix, 0)
    n = len(valid)
    original_sim = sim_matrix.sum() / (n * (n - 1))

    # Project onto subspace: v_proj = Σ (v · pᵢ) pᵢ
    projected = vecs @ components.T @ components  # (N, d)
    proj_norms = np.linalg.norm(projected, axis=1, keepdims=True)
    normed_proj = projected / np.maximum(proj_norms, 1e-10)

    proj_sim_matrix = normed_proj @ normed_proj.T
    np.fill_diagonal(proj_sim_matrix, 0)
    projected_sim = proj_sim_matrix.sum() / (n * (n - 1))

    improvement = projected_sim - original_sim

    return {
        "original_sim": float(original_sim),
        "projected_sim": float(projected_sim),
        "improvement": float(improvement),
        "num_words": n,
    }


def cross_group_discrimination(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    groups: dict[str, list[str]],
    subspaces: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Test if subspace projection discriminates between different groups.

    For each group's subspace, project all groups' words and measure
    how well the "home" group scores vs. other groups.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        groups:     Dict of group_name → word_list.
        subspaces:  Dict of group_name → principal components.

    Returns:
        Dict mapping each subspace to discrimination scores.
    """
    discrimination = {}

    for subspace_name, components in subspaces.items():
        scores = {}
        for group_name, words in groups.items():
            valid = [w for w in words if w in vocab]
            if not valid:
                continue

            indices = [vocab.encode(w) for w in valid]
            vecs = embeddings[indices]

            # Measure how much of the group's variance is captured by this subspace
            projected = vecs @ components.T  # (N, n_components)
            proj_var = np.var(projected, axis=0).sum()
            total_var = np.var(vecs, axis=0).sum()
            capture_ratio = proj_var / (total_var + 1e-10)

            scores[group_name] = float(capture_ratio)

        discrimination[subspace_name] = scores

    return discrimination


def run_subspace_analysis(
    model_path: Path,
    vocab_path: Path,
    groups: dict[str, list[str]] | None = None,
    n_components: int = 3,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full semantic subspace analysis.

    Args:
        model_path:   Path to saved model (.npz).
        vocab_path:   Path to saved vocabulary (.json).
        groups:       Custom semantic groups (or use built-in).
        n_components: Number of PCA components per group.
        save_dir:     Directory to save analysis outputs.

    Returns:
        Analysis results dictionary.
    """
    from word2vec.core.model import SGNSModel

    console.print("\n[bold green]═══ Semantic Subspace Analysis ═══[/bold green]")

    model = SGNSModel.load(model_path)
    vocab = Vocabulary.load(vocab_path)
    embeddings = model.W_in

    if groups is None:
        groups = SEMANTIC_GROUPS

    results = {}
    subspaces = {}

    # Step 1: Compute subspaces for each group
    console.print("\n[bold]Step 1: Computing group subspaces[/bold]")
    for group_name, words in groups.items():
        components, explained_var, valid_words = compute_group_subspace(
            embeddings, vocab, words, n_components
        )
        if components is None:
            console.print(f"  [yellow]{group_name}: too few words in vocab[/yellow]")
            continue

        subspaces[group_name] = components
        console.print(
            f"  {group_name}: {len(valid_words)} words, "
            f"explained variance = {explained_var.sum():.1%} "
            f"({', '.join(f'{v:.1%}' for v in explained_var)})"
        )

    # Step 2: Measure within-group coherence
    console.print("\n[bold]Step 2: Within-group coherence[/bold]")
    coherence_table = Table(title="Subspace Coherence Analysis")
    coherence_table.add_column("Group", style="cyan")
    coherence_table.add_column("Words", style="dim")
    coherence_table.add_column("Original Sim", style="yellow")
    coherence_table.add_column("Projected Sim", style="green")
    coherence_table.add_column("Improvement", style="bold")

    for group_name, components in subspaces.items():
        coherence = measure_subspace_coherence(
            embeddings, vocab, groups[group_name], components
        )
        results[group_name] = {
            "coherence": coherence,
            "n_components": n_components,
        }

        imp = coherence["improvement"]
        imp_style = "green" if imp > 0 else "red"
        coherence_table.add_row(
            group_name,
            str(coherence["num_words"]),
            f"{coherence['original_sim']:.4f}",
            f"{coherence['projected_sim']:.4f}",
            f"[{imp_style}]{imp:+.4f}[/{imp_style}]",
        )

    console.print(coherence_table)

    # Step 3: Cross-group discrimination
    console.print("\n[bold]Step 3: Cross-group discrimination[/bold]")
    disc = cross_group_discrimination(embeddings, vocab, groups, subspaces)

    disc_table = Table(title="Variance Captured by Each Subspace")
    disc_table.add_column("Subspace ↓ / Group →", style="cyan bold")
    group_names = list(subspaces.keys())
    for gn in group_names:
        disc_table.add_column(gn, style="dim")

    for subspace_name in group_names:
        row = [subspace_name]
        for group_name in group_names:
            val = disc.get(subspace_name, {}).get(group_name, 0.0)
            style = "bold green" if subspace_name == group_name else ""
            row.append(f"[{style}]{val:.3f}[/{style}]" if style else f"{val:.3f}")
        disc_table.add_row(*row)

    console.print(disc_table)
    results["discrimination"] = disc

    return results
