"""
Training hooks for SGNS: evaluation, PMI checks, checkpoints, and logging.

Hooks are called at configurable intervals during training to provide
monitoring, evaluation, and persistence without cluttering the core
training loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()


class TrainingHook(ABC):
    """Abstract base class for training hooks.

    Hooks are called by the Trainer at specified step intervals.
    """

    def __init__(self, every_n_steps: int = 1000):
        self.every_n_steps = every_n_steps

    def should_run(self, step: int) -> bool:
        return step > 0 and step % self.every_n_steps == 0

    @abstractmethod
    def __call__(self, state: dict[str, Any]) -> None:
        """Execute the hook.

        Args:
            state: Dictionary with training state:
                - "step": current global step
                - "epoch": current epoch
                - "loss": latest batch loss
                - "lr": current learning rate
                - "model": SGNSModel reference
                - "vocab": Vocabulary reference
                - "tokens_processed": total tokens seen
        """
        ...


class LoggingHook(TrainingHook):
    """Log training metrics with Rich formatting.

    Displays a compact summary line with loss, learning rate,
    progress, and tokens/second.
    """

    def __init__(self, every_n_steps: int = 500):
        super().__init__(every_n_steps)
        self._loss_history: list[float] = []

    @property
    def loss_history(self) -> list[float]:
        return self._loss_history

    def __call__(self, state: dict[str, Any]) -> None:
        loss = state["loss"]
        lr = state["lr"]
        step = state["step"]
        epoch = state["epoch"]
        progress = state.get("progress", 0.0)

        self._loss_history.append(loss)
        avg_loss = np.mean(self._loss_history[-100:])  # running average

        console.print(
            f"  [dim]step={step:>7,d}[/dim]  "
            f"epoch={epoch}  "
            f"loss=[{'green' if loss < avg_loss else 'yellow'}]{loss:.4f}[/]  "
            f"avg_loss={avg_loss:.4f}  "
            f"lr={lr:.6f}  "
            f"progress={progress:.1%}"
        )


class CheckpointHook(TrainingHook):
    """Save model and vocabulary checkpoints periodically."""

    def __init__(self, save_dir: Path, every_n_steps: int = 5000):
        super().__init__(every_n_steps)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, state: dict[str, Any]) -> None:
        step = state["step"]
        model = state["model"]
        vocab = state.get("vocab")

        model_path = self.save_dir / f"model_step{step}.npz"
        model.save(model_path)

        if vocab is not None:
            vocab_path = self.save_dir / f"vocab_step{step}.json"
            vocab.save(vocab_path)

        console.print(f"  [green]✓ Checkpoint saved:[/green] {model_path}")


class EvalHook(TrainingHook):
    """Run intrinsic evaluation (nearest neighbors for key words).

    This is a lightweight evaluation that shows nearest neighbors
    for a set of probe words, giving intuitive feedback during training.
    """

    def __init__(
        self,
        probe_words: list[str] | None = None,
        top_k: int = 5,
        every_n_steps: int = 5000,
    ):
        super().__init__(every_n_steps)
        self.probe_words = probe_words or [
            "king", "computer", "university", "france", "water",
            "good", "first", "time", "new", "city",
        ]
        self.top_k = top_k

    def __call__(self, state: dict[str, Any]) -> None:
        model = state["model"]
        vocab = state["vocab"]

        embeddings = model.W_in  # Use input embeddings
        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        normed = embeddings / norms

        table = Table(title=f"Nearest Neighbors (step {state['step']:,})")
        table.add_column("Word", style="bold cyan")
        table.add_column("Neighbors", style="white")

        for word in self.probe_words:
            if word not in vocab:
                continue
            idx = vocab.encode(word)
            vec = normed[idx]  # (d,)
            similarities = normed @ vec  # (V,)
            similarities[idx] = -1.0  # exclude self
            top_indices = np.argsort(similarities)[-self.top_k:][::-1]
            neighbors = [
                f"{vocab.decode(int(i))} ({similarities[i]:.3f})"
                for i in top_indices
            ]
            table.add_row(word, ", ".join(neighbors))

        console.print(table)
