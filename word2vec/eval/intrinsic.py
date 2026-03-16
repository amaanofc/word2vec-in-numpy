"""
Intrinsic evaluation: word similarity and analogy benchmarks.

Evaluates word embeddings on standard benchmarks:
  • Word similarity: Spearman correlation on WordSim353
  • Analogies: 3CosAdd accuracy on the Google analogy dataset

References:
    - Finkelstein et al. (2002): WordSim353
    - Mikolov et al. (2013): Google analogy dataset
    - Evaluation methodology: flyrank.com/blogs/ai-insights/how-to-evaluate-word-embeddings
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()


# ── Embedding helpers ──────────────────────────────────────────────────

def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows for cosine similarity."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return embeddings / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ── Word Similarity Evaluation ────────────────────────────────────────

def parse_similarity_dataset(path: Path) -> list[tuple[str, str, float]]:
    """Parse a word similarity dataset (tab-separated: word1, word2, score).

    Supports WordSim353, MEN, SimLex-999, etc.
    """
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("Word"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    w1, w2, score = parts[0].lower(), parts[1].lower(), float(parts[2])
                    pairs.append((w1, w2, score))
                except (ValueError, IndexError):
                    continue
    return pairs


def eval_word_similarity(
    embeddings: np.ndarray,
    word2idx: dict[str, int],
    dataset_path: Path,
) -> dict[str, Any]:
    """Evaluate on a word similarity benchmark.

    Computes Spearman rank correlation between human similarity
    judgments and cosine similarities from the embedding space.

    Args:
        embeddings:   Shape (V, d) embedding matrix.
        word2idx:     Word → index mapping.
        dataset_path: Path to similarity dataset file.

    Returns:
        Dictionary with:
            - "spearman_rho": Spearman correlation coefficient
            - "coverage": fraction of pairs where both words are in vocab
            - "num_pairs": number of evaluated pairs
    """
    from scipy.stats import spearmanr

    pairs = parse_similarity_dataset(dataset_path)
    if not pairs:
        return {"spearman_rho": 0.0, "coverage": 0.0, "num_pairs": 0}

    normed = normalize_embeddings(embeddings)
    human_scores = []
    model_scores = []
    found = 0

    for w1, w2, score in pairs:
        if w1 in word2idx and w2 in word2idx:
            idx1, idx2 = word2idx[w1], word2idx[w2]
            sim = float(np.dot(normed[idx1], normed[idx2]))
            human_scores.append(score)
            model_scores.append(sim)
            found += 1

    if found < 2:
        return {"spearman_rho": 0.0, "coverage": found / len(pairs), "num_pairs": found}

    rho, p_value = spearmanr(human_scores, model_scores)

    return {
        "spearman_rho": float(rho),
        "p_value": float(p_value),
        "coverage": found / len(pairs),
        "num_pairs": found,
    }


# ── Analogy Evaluation ────────────────────────────────────────────────

def parse_analogy_dataset(path: Path) -> dict[str, list[tuple[str, str, str, str]]]:
    """Parse the Google analogy dataset.

    Format: each section starts with ': section_name'
    followed by lines of 'a b c d' (a:b :: c:d).

    Returns:
        Dict mapping section name → list of (a, b, c, d) tuples.
    """
    sections: dict[str, list[tuple[str, str, str, str]]] = {}
    current_section = "unknown"

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(":"):
                current_section = line[1:].strip()
                sections[current_section] = []
            else:
                parts = line.lower().split()
                if len(parts) == 4:
                    sections.setdefault(current_section, [])
                    sections[current_section].append(tuple(parts))  # type: ignore

    return sections


def eval_analogies(
    embeddings: np.ndarray,
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    dataset_path: Path,
    method: str = "3cosadd",
) -> dict[str, Any]:
    """Evaluate on the analogy benchmark using 3CosAdd.

    For analogy a:b :: c:d, predict d using:
      d* = argmax_w cos(w, b - a + c)  (excluding a, b, c)

    Args:
        embeddings:   Shape (V, d) embedding matrix.
        word2idx:     Word → index mapping.
        idx2word:     Index → word mapping.
        dataset_path: Path to analogy dataset file.
        method:       "3cosadd" (default) or "3cosmul".

    Returns:
        Dictionary with:
            - "accuracy": overall accuracy
            - "section_results": per-section accuracy
            - "coverage": fraction of questions where all 4 words in vocab
    """
    sections = parse_analogy_dataset(dataset_path)
    normed = normalize_embeddings(embeddings)

    total_correct = 0
    total_evaluated = 0
    total_questions = 0
    section_results: dict[str, dict[str, float]] = {}

    for section_name, questions in sections.items():
        correct = 0
        evaluated = 0

        for a, b, c, d in questions:
            total_questions += 1
            if not all(w in word2idx for w in [a, b, c, d]):
                continue

            idx_a = word2idx[a]
            idx_b = word2idx[b]
            idx_c = word2idx[c]
            idx_d = word2idx[d]

            # 3CosAdd: d* = argmax cos(w, b - a + c)
            query = normed[idx_b] - normed[idx_a] + normed[idx_c]
            query_norm = np.linalg.norm(query)
            if query_norm > 0:
                query /= query_norm

            similarities = normed @ query  # (V,)
            # Exclude a, b, c from candidates
            similarities[idx_a] = -np.inf
            similarities[idx_b] = -np.inf
            similarities[idx_c] = -np.inf

            predicted = int(np.argmax(similarities))
            if predicted == idx_d:
                correct += 1
            evaluated += 1

        if evaluated > 0:
            section_results[section_name] = {
                "accuracy": correct / evaluated,
                "correct": correct,
                "evaluated": evaluated,
            }
        total_correct += correct
        total_evaluated += evaluated

    overall_accuracy = total_correct / max(1, total_evaluated)
    coverage = total_evaluated / max(1, total_questions)

    return {
        "accuracy": overall_accuracy,
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "coverage": coverage,
        "section_results": section_results,
    }


def print_eval_results(similarity_results: dict, analogy_results: dict) -> None:
    """Pretty-print evaluation results using Rich tables."""
    # Similarity
    table = Table(title="Word Similarity Evaluation")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for key, val in similarity_results.items():
        if isinstance(val, float):
            table.add_row(key, f"{val:.4f}")
        else:
            table.add_row(key, str(val))
    console.print(table)

    # Analogies
    table = Table(title="Analogy Evaluation")
    table.add_column("Section", style="cyan")
    table.add_column("Accuracy", style="green")
    table.add_column("Correct/Total", style="dim")

    for section, results in analogy_results.get("section_results", {}).items():
        table.add_row(
            section,
            f"{results['accuracy']:.1%}",
            f"{results['correct']}/{results['evaluated']}",
        )
    table.add_row(
        "[bold]Overall[/bold]",
        f"[bold]{analogy_results['accuracy']:.1%}[/bold]",
        f"[bold]{analogy_results['total_correct']}/{analogy_results['total_evaluated']}[/bold]",
    )
    console.print(table)
