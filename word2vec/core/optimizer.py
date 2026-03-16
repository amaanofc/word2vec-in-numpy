"""
Optimizers for SGNS training: SGD and Adagrad.

Both optimizers implement *sparse* parameter updates using np.add.at,
which mirrors the Hogwild-style sparse access pattern of the original
word2vec C implementation.

References:
    - SGD with linear decay: original word2vec C code by Mikolov
    - Adagrad: Duchi, Hazan & Singer (2011), "Adaptive Subgradient Methods"
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from word2vec.core.model import SGNSModel, SGNSGradients


class Optimizer(ABC):
    """Abstract base class for SGNS optimizers."""

    @abstractmethod
    def step(self, model: SGNSModel, grads: SGNSGradients, lr: float) -> None:
        """Apply one gradient update step.

        Args:
            model: The SGNS model to update.
            grads: Gradients from forward_backward().
            lr:    Current learning rate.
        """
        ...

    def state_dict(self) -> dict:
        """Return optimizer state for checkpointing."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore optimizer state from checkpoint."""
        pass


class SGDOptimizer(Optimizer):
    """Stochastic gradient descent with sparse updates.

    Updates only the embedding rows that participated in the batch,
    using np.add.at for correct accumulation when indices repeat.

    This matches the original word2vec update rule:
        W_in[center_ids]  -= lr * grad_center
        W_out[context_ids] -= lr * grad_context
        W_out[neg_ids]     -= lr * grad_neg
    """

    def step(self, model: SGNSModel, grads: SGNSGradients, lr: float) -> None:
        # ── Update center (input) embeddings ───────────────────────────
        # W_in[center_ids] -= lr * grad_center
        np.add.at(model.W_in, grads.center_ids, -lr * grads.grad_center)

        # ── Update positive context (output) embeddings ────────────────
        # W_out[context_ids] -= lr * grad_context
        np.add.at(model.W_out, grads.context_ids, -lr * grads.grad_context)

        # ── Update negative (output) embeddings ────────────────────────
        # W_out[neg_ids[b,k]] -= lr * grad_neg[b,k]
        # neg_ids is (B, K), grad_neg is (B, K, d)
        # We reshape to 1-D index arrays for np.add.at
        B, K = grads.neg_ids.shape
        flat_neg_ids = grads.neg_ids.reshape(-1)            # (B*K,)
        flat_grad_neg = grads.grad_neg.reshape(-1, model.embed_dim)  # (B*K, d)
        np.add.at(model.W_out, flat_neg_ids, -lr * flat_grad_neg)


class AdagradOptimizer(Optimizer):
    """Adagrad optimizer with sparse updates.

    Maintains per-parameter sum-of-squared-gradients accumulators,
    providing adaptive learning rates. This is especially beneficial
    for rare words, which receive larger effective updates.

    Update rule:
        G[i] += grad[i]²
        param[i] -= lr * grad[i] / (√G[i] + ε)

    Args:
        vocab_size: Number of words V.
        embed_dim:  Embedding dimensionality d.
        eps:        Small constant for numerical stability (default 1e-8).
    """

    def __init__(self, vocab_size: int, embed_dim: int, eps: float = 1e-8):
        self.eps = eps
        # Accumulators for sum of squared gradients
        self.G_in = np.zeros((vocab_size, embed_dim), dtype=np.float64)
        self.G_out = np.zeros((vocab_size, embed_dim), dtype=np.float64)

    def step(self, model: SGNSModel, grads: SGNSGradients, lr: float) -> None:
        B, K = grads.neg_ids.shape

        # ── Center embeddings (W_in) ──────────────────────────────────
        # Accumulate squared gradients
        np.add.at(
            self.G_in, grads.center_ids,
            grads.grad_center ** 2,
        )
        # Adaptive update
        adaptive_lr_center = lr / (
            np.sqrt(self.G_in[grads.center_ids]) + self.eps
        )
        np.add.at(
            model.W_in, grads.center_ids,
            -adaptive_lr_center * grads.grad_center,
        )

        # ── Positive context embeddings (W_out) ───────────────────────
        np.add.at(
            self.G_out, grads.context_ids,
            grads.grad_context ** 2,
        )
        adaptive_lr_ctx = lr / (
            np.sqrt(self.G_out[grads.context_ids]) + self.eps
        )
        np.add.at(
            model.W_out, grads.context_ids,
            -adaptive_lr_ctx * grads.grad_context,
        )

        # ── Negative embeddings (W_out) ───────────────────────────────
        flat_neg_ids = grads.neg_ids.reshape(-1)
        flat_grad_neg = grads.grad_neg.reshape(-1, model.embed_dim)
        np.add.at(
            self.G_out, flat_neg_ids,
            flat_grad_neg ** 2,
        )
        adaptive_lr_neg = lr / (
            np.sqrt(self.G_out[flat_neg_ids]) + self.eps
        )
        np.add.at(
            model.W_out, flat_neg_ids,
            -adaptive_lr_neg * flat_grad_neg,
        )

    def state_dict(self) -> dict:
        return {"G_in": self.G_in.copy(), "G_out": self.G_out.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.G_in = state["G_in"]
        self.G_out = state["G_out"]
