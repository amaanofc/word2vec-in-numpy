"""
SGNS Training loop.

Orchestrates the full training pipeline:
  1. Preprocessing (tokenize, build vocab, compute subsampling)
  2. Build unigram noise table for negative sampling
  3. Epoch loop: generate training pairs → batch → forward/backward → update
  4. Hook system for logging, evaluation, and checkpointing

The trainer is the glue between data, model, optimizer, schedule, and hooks.
It does not contain any math itself — that lives in core/model.py.

References:
    - Training pipeline follows the original word2vec C implementation pattern
    - Shuffled, chunked data processing for cache-friendliness
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TextColumn,
)

from word2vec.core.model import SGNSModel
from word2vec.core.optimizer import Optimizer, SGDOptimizer
from word2vec.core.schedule import LRSchedule
from word2vec.core.sampler import (
    build_unigram_table,
    generate_training_pairs,
    create_batches,
)
from word2vec.data.preprocess import Vocabulary
from word2vec.train.hooks import TrainingHook

console = Console()


@dataclass
class TrainingConfig:
    """Configuration for SGNS training.

    All hyperparameters in one place for reproducibility and experiment tracking.
    """
    # Model
    embed_dim: int = 100
    # Training
    epochs: int = 5
    batch_size: int = 512
    num_negatives: int = 5
    max_window: int = 5
    # Optimizer
    optimizer_type: str = "sgd"  # "sgd" or "adagrad"
    lr_start: float = 0.025
    min_lr_factor: float = 1e-4
    warmup_tokens: int = 0
    # Sampling
    subsample_threshold: float = 1e-5
    shared_negatives: bool = False
    # Misc
    seed: int = 42

    def to_dict(self) -> dict:
        """Convert to dictionary for logging/serialization."""
        return {k: v for k, v in self.__dict__.items()}


class Trainer:
    """SGNS training loop orchestrator.

    Manages the complete training pipeline from raw token IDs to
    trained embeddings, with a flexible hook system for monitoring.

    Args:
        model:   SGNSModel instance (initialized with vocab_size, embed_dim).
        vocab:   Vocabulary object with counts and subsampling probabilities.
        config:  TrainingConfig with all hyperparameters.
        hooks:   List of TrainingHook instances to call during training.
    """

    def __init__(
        self,
        model: SGNSModel,
        vocab: Vocabulary,
        config: TrainingConfig,
        hooks: list[TrainingHook] | None = None,
    ):
        self.model = model
        self.vocab = vocab
        self.config = config
        self.hooks = hooks or []

        # Build optimizer
        if config.optimizer_type == "adagrad":
            from word2vec.core.optimizer import AdagradOptimizer
            self.optimizer: Optimizer = AdagradOptimizer(
                vocab.size, config.embed_dim
            )
        else:
            self.optimizer = SGDOptimizer()

        # Build unigram noise table
        console.print("[bold blue]Building unigram noise table…[/bold blue]")
        self.unigram_table = build_unigram_table(vocab.counts)

        # RNG for reproducibility
        self.rng = np.random.default_rng(config.seed)

        # Training state
        self.global_step: int = 0
        self.tokens_processed: int = 0

    def train(self, token_ids: np.ndarray, save_dir: Path | None = None) -> dict[str, Any]:
        """Run the full training loop.

        Args:
            token_ids: Array of integer token IDs from preprocessing.
            save_dir:  Directory to save final model (optional).

        Returns:
            Dictionary with training results:
                - "final_loss": last batch loss
                - "total_steps": total gradient steps taken
                - "loss_history": list of all logged losses
        """
        config = self.config
        n_tokens = len(token_ids)

        # Initialize LR schedule
        total_training_tokens = n_tokens * config.epochs
        schedule = LRSchedule(
            lr_start=config.lr_start,
            total_tokens=total_training_tokens,
            min_lr_factor=config.min_lr_factor,
            warmup_tokens=config.warmup_tokens,
        )

        console.print(f"\n[bold green]═══ SGNS Training ═══[/bold green]")
        console.print(f"  Vocab size:     {self.vocab.size:,}")
        console.print(f"  Embed dim:      {config.embed_dim}")
        console.print(f"  Epochs:         {config.epochs}")
        console.print(f"  Batch size:     {config.batch_size}")
        console.print(f"  Negatives (K):  {config.num_negatives}")
        console.print(f"  Window (W):     {config.max_window}")
        console.print(f"  LR start:       {config.lr_start}")
        console.print(f"  Optimizer:      {config.optimizer_type}")
        console.print(f"  Total tokens:   {total_training_tokens:,}")
        console.print()

        loss_history: list[float] = []
        last_loss = 0.0

        for epoch in range(config.epochs):
            console.print(f"[bold]Epoch {epoch + 1}/{config.epochs}[/bold]")

            # ── Generate training pairs for this epoch ──────────────────
            console.print("  Generating training pairs…")
            pairs = generate_training_pairs(
                token_ids=token_ids,
                subsample_probs=self.vocab.subsample_probs,
                max_window=config.max_window,
                rng=self.rng,
            )
            console.print(f"  Pairs generated: {len(pairs):,}")

            # ── Create batches with negative samples ────────────────────
            batches = create_batches(
                pairs=pairs,
                unigram_table=self.unigram_table,
                batch_size=config.batch_size,
                num_negatives=config.num_negatives,
                shared_negatives=config.shared_negatives,
                rng=self.rng,
            )
            console.print(f"  Batches: {len(batches):,}")

            # ── Training loop over batches ──────────────────────────────
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(
                    f"Epoch {epoch + 1}", total=len(batches)
                )

                for batch in batches:
                    # Forward + backward
                    loss, grads = self.model.forward_backward(
                        center_ids=batch.center_ids,
                        context_ids=batch.context_ids,
                        neg_ids=batch.neg_ids,
                    )

                    # Get current LR and advance schedule
                    lr = schedule.current_lr
                    schedule.step(batch.batch_size)

                    # Optimizer step
                    self.optimizer.step(self.model, grads, lr)

                    # Update state
                    self.global_step += 1
                    self.tokens_processed += batch.batch_size
                    last_loss = loss
                    loss_history.append(loss)

                    # Run hooks
                    hook_state = {
                        "step": self.global_step,
                        "epoch": epoch + 1,
                        "loss": loss,
                        "lr": lr,
                        "model": self.model,
                        "vocab": self.vocab,
                        "tokens_processed": self.tokens_processed,
                        "progress": schedule.progress,
                    }
                    for hook in self.hooks:
                        if hook.should_run(self.global_step):
                            hook(hook_state)

                    progress.advance(task)

            # End-of-epoch summary
            epoch_losses = loss_history[-len(batches):]
            console.print(
                f"  [green]Epoch {epoch + 1} complete:[/green] "
                f"avg_loss={np.mean(epoch_losses):.4f}  "
                f"lr={schedule.current_lr:.6f}"
            )

        # ── Save final model ────────────────────────────────────────────
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            self.model.save(save_path / "model_final.npz")
            self.vocab.save(save_path / "vocab.json")
            # Save config
            import json
            with open(save_path / "config.json", "w") as f:
                json.dump(config.to_dict(), f, indent=2)
            console.print(f"\n[green]✓ Model saved to {save_path}[/green]")

        console.print(f"\n[bold green]Training complete![/bold green]")
        console.print(f"  Total steps:  {self.global_step:,}")
        console.print(f"  Final loss:   {last_loss:.4f}")

        return {
            "final_loss": last_loss,
            "total_steps": self.global_step,
            "loss_history": loss_history,
        }
