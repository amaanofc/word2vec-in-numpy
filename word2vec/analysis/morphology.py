"""
Morphological transformation vector analysis.

Demonstrates that word embeddings capture morphological regularities:
differences between base/inflected word pairs form consistent
"transformation vectors" in embedding space.

For example, the average of (walked - walk), (talked - talk), etc.
produces a "past tense" vector t_past such that:
    v_eat + t_past ≈ v_ate

This is a post-training analysis that reads saved embeddings.

References:
    - Soricut & Och, "Unsupervised Morphology Induction Using Word Embeddings",
      Google Research (2015).
    - Mikolov et al. (2013), analogy structure in word2vec embeddings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from word2vec.data.preprocess import Vocabulary
from word2vec.eval.neighbors import NearestNeighbors

console = Console()

# ── Built-in morphological test pairs ──────────────────────────────────

MORPHOLOGICAL_RELATIONS = {
    "past_tense": {
        "train_pairs": [
            ("walk", "walked"), ("talk", "talked"), ("play", "played"),
            ("work", "worked"), ("look", "looked"), ("start", "started"),
            ("call", "called"), ("move", "moved"), ("turn", "turned"),
            ("ask", "asked"),
        ],
        "test_pairs": [
            ("jump", "jumped"), ("help", "helped"), ("learn", "learned"),
            ("open", "opened"), ("close", "closed"),
        ],
    },
    "comparative": {
        "train_pairs": [
            ("big", "bigger"), ("small", "smaller"), ("fast", "faster"),
            ("old", "older"), ("young", "younger"), ("long", "longer"),
            ("strong", "stronger"), ("high", "higher"),
        ],
        "test_pairs": [
            ("tall", "taller"), ("short", "shorter"), ("cold", "colder"),
            ("warm", "warmer"),
        ],
    },
    "superlative": {
        "train_pairs": [
            ("big", "biggest"), ("small", "smallest"), ("fast", "fastest"),
            ("old", "oldest"), ("young", "youngest"), ("long", "longest"),
        ],
        "test_pairs": [
            ("tall", "tallest"), ("short", "shortest"), ("high", "highest"),
        ],
    },
    "plural": {
        "train_pairs": [
            ("car", "cars"), ("dog", "dogs"), ("cat", "cats"),
            ("city", "cities"), ("country", "countries"), ("year", "years"),
            ("day", "days"), ("man", "men"), ("game", "games"),
            ("hand", "hands"),
        ],
        "test_pairs": [
            ("house", "houses"), ("book", "books"), ("tree", "trees"),
            ("bird", "birds"), ("word", "words"),
        ],
    },
}


def compute_transformation_vector(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    pairs: list[tuple[str, str]],
) -> tuple[np.ndarray | None, list[tuple[str, str]]]:
    """Compute the average transformation vector from word pairs.

    t = (1/N) Σᵢ (v_target_i - v_source_i)

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        pairs:      List of (source, target) word pairs.

    Returns:
        transform: Shape (d,) transformation vector, or None if no valid pairs.
        valid_pairs: List of pairs that were actually used.
    """
    valid_pairs = []
    diffs = []

    for source, target in pairs:
        if source in vocab and target in vocab:
            idx_s = vocab.encode(source)
            idx_t = vocab.encode(target)
            diffs.append(embeddings[idx_t] - embeddings[idx_s])
            valid_pairs.append((source, target))

    if not diffs:
        return None, []

    transform = np.mean(diffs, axis=0)
    return transform, valid_pairs


def test_transformation(
    embeddings: np.ndarray,
    vocab: Vocabulary,
    transform: np.ndarray,
    test_pairs: list[tuple[str, str]],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Test a transformation vector on held-out pairs.

    For each (source, target) pair, compute v_source + t and rank
    the target word among nearest neighbors.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object.
        transform:  Shape (d,) transformation vector.
        test_pairs: List of (source, expected_target) pairs.
        top_k:      Maximum rank to consider a "hit".

    Returns:
        List of result dicts per test pair.
    """
    nn = NearestNeighbors(embeddings, vocab)
    results = []

    for source, expected_target in test_pairs:
        if source not in vocab or expected_target not in vocab:
            continue

        idx_s = vocab.encode(source)
        predicted_vec = embeddings[idx_s] + transform

        # Find nearest neighbors of predicted vector
        neighbors = nn.query_vector(predicted_vec, k=top_k)
        neighbor_words = [w for w, _ in neighbors]

        rank = None
        if expected_target in neighbor_words:
            rank = neighbor_words.index(expected_target) + 1

        results.append({
            "source": source,
            "expected": expected_target,
            "rank": rank,
            "top_predictions": neighbor_words[:5],
            "hit": rank is not None,
        })

    return results


def run_morphology_analysis(
    model_path: Path,
    vocab_path: Path,
    relations: dict | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run full morphological transformation analysis.

    Args:
        model_path: Path to saved model (.npz).
        vocab_path: Path to saved vocabulary (.json).
        relations:  Custom morphological relations (or use built-in).
        top_k:      Rank threshold for evaluation.

    Returns:
        Analysis results dictionary.
    """
    from word2vec.core.model import SGNSModel

    console.print("\n[bold green]═══ Morphological Transformation Analysis ═══[/bold green]")

    model = SGNSModel.load(model_path)
    vocab = Vocabulary.load(vocab_path)
    embeddings = model.W_in

    if relations is None:
        relations = MORPHOLOGICAL_RELATIONS

    all_results = {}

    for rel_name, rel_data in relations.items():
        console.print(f"\n[bold cyan]Relation: {rel_name}[/bold cyan]")

        # Compute transformation vector from training pairs
        transform, valid_train = compute_transformation_vector(
            embeddings, vocab, rel_data["train_pairs"]
        )

        if transform is None:
            console.print("  [yellow]No valid training pairs found[/yellow]")
            continue

        console.print(f"  Training pairs used: {len(valid_train)}")
        console.print(f"  Transform vector norm: {np.linalg.norm(transform):.4f}")

        # Test on held-out pairs
        test_results = test_transformation(
            embeddings, vocab, transform,
            rel_data["test_pairs"], top_k
        )

        # Print results table
        table = Table(title=f"{rel_name} — Test Results")
        table.add_column("Source", style="cyan")
        table.add_column("Expected", style="green")
        table.add_column("Rank", style="yellow")
        table.add_column("Top Predictions", style="dim")

        hits = 0
        for r in test_results:
            rank_str = str(r["rank"]) if r["rank"] else f">{top_k}"
            style = "green" if r["hit"] else "red"
            table.add_row(
                r["source"],
                r["expected"],
                f"[{style}]{rank_str}[/{style}]",
                ", ".join(r["top_predictions"]),
            )
            if r["hit"]:
                hits += 1

        console.print(table)
        accuracy = hits / max(1, len(test_results))
        console.print(f"  Hit rate (rank ≤ {top_k}): {accuracy:.1%}")

        all_results[rel_name] = {
            "train_pairs_used": len(valid_train),
            "test_results": test_results,
            "hit_rate": accuracy,
        }

    return all_results
