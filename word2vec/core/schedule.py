"""
Learning rate schedules for SGNS training.

Implements the linear decay schedule used in the original word2vec
C implementation, with an optional warmup phase.

References:
    - Original word2vec: lr decays linearly from lr_start to ~0 over
      the total number of training tokens.
    - Warmup: linear ramp from near-zero to lr_start over the first
      N tokens, to stabilize early training.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LRSchedule:
    """Learning rate schedule with linear decay and optional warmup.

    The schedule follows the original word2vec pattern:

        lr(t) = lr_start × max(min_lr_factor, 1 - t / total_tokens)

    With optional linear warmup over the first `warmup_tokens`:

        lr(t) = lr_start × (t / warmup_tokens)   if t < warmup_tokens

    Args:
        lr_start:       Initial (peak) learning rate.
        total_tokens:   Total number of training tokens across all epochs.
        min_lr_factor:  Minimum LR as a fraction of lr_start (default 1e-4).
        warmup_tokens:  Number of tokens for linear warmup (default 0 = no warmup).
    """
    lr_start: float = 0.025
    total_tokens: int = 1
    min_lr_factor: float = 1e-4
    warmup_tokens: int = 0

    def __post_init__(self):
        self._tokens_processed: int = 0

    @property
    def current_lr(self) -> float:
        """Compute the current learning rate based on tokens processed."""
        t = self._tokens_processed

        if self.warmup_tokens > 0 and t < self.warmup_tokens:
            # Linear warmup: ramp from min_lr to lr_start
            warmup_frac = t / self.warmup_tokens
            return self.lr_start * max(self.min_lr_factor, warmup_frac)

        # Linear decay: lr_start × max(min_factor, 1 - progress)
        progress = t / max(1, self.total_tokens)
        decay = max(self.min_lr_factor, 1.0 - progress)
        return self.lr_start * decay

    def step(self, num_tokens: int) -> float:
        """Advance the schedule by `num_tokens` and return the new LR.

        Args:
            num_tokens: Number of tokens just processed.

        Returns:
            Updated learning rate.
        """
        self._tokens_processed += num_tokens
        return self.current_lr

    @property
    def tokens_processed(self) -> int:
        return self._tokens_processed

    @property
    def progress(self) -> float:
        """Training progress as a fraction in [0, 1]."""
        return min(1.0, self._tokens_processed / max(1, self.total_tokens))
