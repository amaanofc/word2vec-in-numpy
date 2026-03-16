"""
Nearest-neighbor queries using cosine similarity.

Provides fast top-k neighbor lookup for word embeddings,
useful for interactive exploration and qualitative evaluation.
"""

from __future__ import annotations

import numpy as np
from rich.console import Console
from rich.table import Table

from word2vec.data.preprocess import Vocabulary

console = Console()


class NearestNeighbors:
    """Fast nearest-neighbor index for word embeddings.

    Precomputes L2-normalized embeddings for O(V·d) cosine queries.

    Args:
        embeddings: Shape (V, d) embedding matrix.
        vocab:      Vocabulary object for word↔index mapping.
    """

    def __init__(self, embeddings: np.ndarray, vocab: Vocabulary):
        self.vocab = vocab
        # Pre-normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        self.normed = embeddings / norms

    def query(self, word: str, k: int = 10) -> list[tuple[str, float]]:
        """Find the k nearest neighbors of a word.

        Args:
            word: Query word string.
            k:    Number of neighbors to return.

        Returns:
            List of (word, cosine_similarity) tuples, sorted by similarity.
        """
        if word not in self.vocab:
            raise KeyError(f"Word '{word}' not in vocabulary")

        idx = self.vocab.encode(word)
        vec = self.normed[idx]

        # Cosine similarity against all words
        similarities = self.normed @ vec  # (V,)
        similarities[idx] = -np.inf  # exclude self

        top_indices = np.argsort(similarities)[-k:][::-1]

        return [
            (self.vocab.decode(int(i)), float(similarities[i]))
            for i in top_indices
        ]

    def query_vector(self, vector: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        """Find the k nearest neighbors of an arbitrary vector.

        Args:
            vector: Shape (d,) query vector.
            k:      Number of neighbors to return.

        Returns:
            List of (word, cosine_similarity) tuples.
        """
        norm = np.linalg.norm(vector)
        if norm < 1e-10:
            return []
        normed_vec = vector / norm

        similarities = self.normed @ normed_vec
        top_indices = np.argsort(similarities)[-k:][::-1]

        return [
            (self.vocab.decode(int(i)), float(similarities[i]))
            for i in top_indices
        ]

    def analogy(
        self, a: str, b: str, c: str, k: int = 5
    ) -> list[tuple[str, float]]:
        """Solve analogy a:b :: c:? using 3CosAdd.

        Computes: d* = argmax cos(w, b - a + c), excluding {a, b, c}.

        Args:
            a, b, c: Words in the analogy.
            k:       Number of candidates to return.

        Returns:
            List of (word, similarity) tuples.
        """
        for word in [a, b, c]:
            if word not in self.vocab:
                raise KeyError(f"Word '{word}' not in vocabulary")

        idx_a = self.vocab.encode(a)
        idx_b = self.vocab.encode(b)
        idx_c = self.vocab.encode(c)

        # b - a + c
        query = self.normed[idx_b] - self.normed[idx_a] + self.normed[idx_c]
        norm = np.linalg.norm(query)
        if norm > 0:
            query /= norm

        similarities = self.normed @ query
        # Exclude input words
        similarities[idx_a] = -np.inf
        similarities[idx_b] = -np.inf
        similarities[idx_c] = -np.inf

        top_indices = np.argsort(similarities)[-k:][::-1]

        return [
            (self.vocab.decode(int(i)), float(similarities[i]))
            for i in top_indices
        ]

    def print_neighbors(self, word: str, k: int = 10) -> None:
        """Pretty-print nearest neighbors using Rich."""
        try:
            neighbors = self.query(word, k)
        except KeyError as e:
            console.print(f"[red]{e}[/red]")
            return

        table = Table(title=f"Nearest neighbors of '{word}'")
        table.add_column("Rank", style="dim")
        table.add_column("Word", style="cyan bold")
        table.add_column("Cosine Similarity", style="green")

        for i, (neighbor, sim) in enumerate(neighbors, 1):
            table.add_row(str(i), neighbor, f"{sim:.4f}")

        console.print(table)

    def print_analogy(self, a: str, b: str, c: str, k: int = 5) -> None:
        """Pretty-print analogy results."""
        try:
            results = self.analogy(a, b, c, k)
        except KeyError as e:
            console.print(f"[red]{e}[/red]")
            return

        console.print(f"\n[bold]Analogy:[/bold] {a} : {b} :: {c} : ?")
        table = Table()
        table.add_column("Rank", style="dim")
        table.add_column("Word", style="cyan bold")
        table.add_column("Score", style="green")

        for i, (word, sim) in enumerate(results, 1):
            table.add_row(str(i), word, f"{sim:.4f}")

        console.print(table)
