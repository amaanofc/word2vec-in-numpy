"""
SGNS Model — Skip-Gram with Negative Sampling in pure NumPy.

This is the central module of the project. It implements the SGNS objective,
forward pass, loss computation, and analytical gradients, all fully vectorized
over batch and negative dimensions.

═══════════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION
═══════════════════════════════════════════════════════════════════════════════

For center word w, positive context c, and negatives n₁…nₖ:

  • Input embedding:  v_w ∈ ℝᵈ   (row of W_in,  the "center" matrix)
  • Output embedding: u_c ∈ ℝᵈ   (row of W_out, the "context" matrix)

SGNS maximizes:

    J = log σ(uᶜᵀ vʷ) + Σᵢ log σ(−uⁿⁱᵀ vʷ)

Equivalently, we minimize the loss:

    L = −log σ(uᶜᵀ vʷ) − Σᵢ log σ(−uⁿⁱᵀ vʷ)

GRADIENTS (§3.2 of project spec):

  Using  d/dz log σ(z)  = 1 − σ(z)
  and   d/dz log σ(−z) = −σ(z)

  Positive pair (score x = uᶜᵀ vʷ):
    ∂L/∂vʷ  += (σ(x) − 1) · uᶜ
    ∂L/∂uᶜ  += (σ(x) − 1) · vʷ

  Each negative i (score yᵢ = uⁿⁱᵀ vʷ):
    ∂L/∂vʷ   += σ(yᵢ) · uⁿⁱ
    ∂L/∂uⁿⁱ += σ(yᵢ) · vʷ

PMI FACTORIZATION VIEW (Levy & Goldberg, NIPS 2014):

  At convergence, SGNS implicitly factorizes a shifted PMI matrix:

    uᶜᵀ vʷ  ≈  PMI(w,c) − log k

  where k is the number of negative samples.

═══════════════════════════════════════════════════════════════════════════════

References:
    [1] Mikolov et al., "Distributed Representations of Words and Phrases
        and their Compositionality" (2013). arXiv:1310.4546
    [2] Levy & Goldberg, "Neural Word Embedding as Implicit Matrix
        Factorization" (NIPS 2014).
    [3] McCormick, "Word2Vec Tutorial Part 2 — Negative Sampling" (2017).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ── Numerically stable sigmoid ─────────────────────────────────────────

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid: σ(x) = 1 / (1 + e⁻ˣ).

    Uses the piecewise formula to avoid overflow in exp():
      • x ≥ 0: σ(x) = 1 / (1 + e⁻ˣ)
      • x < 0: σ(x) = eˣ / (1 + eˣ)

    Args:
        x: Input array of any shape.

    Returns:
        σ(x), same shape as input, values in (0, 1).
    """
    result = np.empty_like(x, dtype=np.float64)
    pos_mask = x >= 0
    neg_mask = ~pos_mask

    # For x >= 0
    exp_neg = np.exp(-x[pos_mask])
    result[pos_mask] = 1.0 / (1.0 + exp_neg)

    # For x < 0
    exp_pos = np.exp(x[neg_mask])
    result[neg_mask] = exp_pos / (1.0 + exp_pos)

    return result


# ── SGNS Model ─────────────────────────────────────────────────────────

@dataclass
class SGNSGradients:
    """Container for gradients from one forward-backward pass.

    These are *sparse* gradients: only the rows corresponding to the
    center, positive-context, and negative words in the batch are nonzero.

    Attributes:
        grad_center:   Shape (B, d) — gradient w.r.t. center embeddings.
        grad_context:  Shape (B, d) — gradient w.r.t. positive context embeddings.
        grad_neg:      Shape (B, K, d) — gradient w.r.t. negative embeddings.
        center_ids:    Shape (B,) — which rows of W_in were used.
        context_ids:   Shape (B,) — which rows of W_out were used (positive).
        neg_ids:       Shape (B, K) — which rows of W_out were used (negative).
    """
    grad_center: np.ndarray
    grad_context: np.ndarray
    grad_neg: np.ndarray
    center_ids: np.ndarray
    context_ids: np.ndarray
    neg_ids: np.ndarray


class SGNSModel:
    """Skip-Gram with Negative Sampling model.

    Maintains two embedding matrices:
      • W_in  (V × d): "center" / "input" embeddings
      • W_out (V × d): "context" / "output" embeddings

    The model is parameterized by embed_dim d and initialized with
    Xavier uniform initialization for W_in and zeros for W_out
    (following the original word2vec C implementation).

    Args:
        vocab_size: Number of words V in the vocabulary.
        embed_dim:  Embedding dimensionality d.
        seed:       Random seed for reproducible initialization.
    """

    def __init__(self, vocab_size: int, embed_dim: int, seed: int | None = None):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        rng = np.random.default_rng(seed)

        # Xavier uniform: U(-√(6/(fan_in+fan_out)), +√(6/(fan_in+fan_out)))
        # For embeddings, fan_in = fan_out = embed_dim
        limit = np.sqrt(6.0 / (2 * embed_dim))

        # W_in: center/input embeddings — Xavier init
        self.W_in = rng.uniform(-limit, limit, size=(vocab_size, embed_dim))

        # W_out: context/output embeddings — zero init (as in original C code)
        self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float64)

    def forward_backward(
        self,
        center_ids: np.ndarray,
        context_ids: np.ndarray,
        neg_ids: np.ndarray,
    ) -> tuple[float, SGNSGradients]:
        """Compute SGNS loss and gradients for a batch.

        This is the heart of the SGNS implementation. Given a batch of
        (center, positive-context) pairs and their negative samples, we
        compute the loss and exact analytical gradients, fully vectorized.

        ─── Forward Pass ────────────────────────────────────────────────

        1. Look up embeddings:
             v      = W_in[center_ids]     → (B, d)
             u_pos  = W_out[context_ids]   → (B, d)
             u_neg  = W_out[neg_ids]       → (B, K, d)

        2. Compute scores:
             score_pos = Σⱼ v[b,j] · u_pos[b,j]      → (B,)
             score_neg = Σⱼ v[b,j] · u_neg[b,k,j]    → (B, K)

        3. Apply sigmoid:
             σ_pos = σ(score_pos)                      → (B,)
             σ_neg = σ(score_neg)                      → (B, K)

        4. Compute loss:
             L = -Σ_b [log σ(score_pos_b) + Σ_k log σ(-score_neg_bk)]

        ─── Backward Pass ───────────────────────────────────────────────

        Using ∂/∂z log σ(z)  = 1 - σ(z)        (gradient signal for positive)
        and   ∂/∂z log σ(-z) = -σ(z)            (gradient signal for negative)

        5. Gradient signals:
             g_pos = σ_pos - 1                         → (B,)     [§3.2, positive]
             g_neg = σ_neg                             → (B, K)   [§3.2, negative]

        6. Parameter gradients:
             ∂L/∂v[b]       = g_pos[b] · u_pos[b] + Σ_k g_neg[b,k] · u_neg[b,k]
             ∂L/∂u_pos[b]   = g_pos[b] · v[b]
             ∂L/∂u_neg[b,k] = g_neg[b,k] · v[b]

        Args:
            center_ids:  Shape (B,)    — indices into W_in for center words.
            context_ids: Shape (B,)    — indices into W_out for positive contexts.
            neg_ids:     Shape (B, K)  — indices into W_out for negative samples.

        Returns:
            loss:  Scalar mean loss over the batch.
            grads: SGNSGradients with per-element gradients and index arrays.
        """
        B = len(center_ids)
        K = neg_ids.shape[1]

        # ────────────────────────────────────────────────────────────────
        # STEP 1: Embedding lookup
        # ────────────────────────────────────────────────────────────────
        v = self.W_in[center_ids]        # (B, d) — center embeddings
        u_pos = self.W_out[context_ids]  # (B, d) — positive context embeddings
        u_neg = self.W_out[neg_ids]      # (B, K, d) — negative embeddings

        # ────────────────────────────────────────────────────────────────
        # STEP 2: Score computation (dot products)
        # ────────────────────────────────────────────────────────────────
        #   score_pos[b] = vᵇᵀ · u_posᵇ  =  Σⱼ v[b,j] · u_pos[b,j]
        score_pos = np.sum(v * u_pos, axis=1)  # (B,)

        #   score_neg[b,k] = vᵇᵀ · u_negᵇᵏ
        #   Using einsum for clarity: 'bd,bkd->bk'
        score_neg = np.einsum('bd,bkd->bk', v, u_neg)  # (B, K)

        # ────────────────────────────────────────────────────────────────
        # STEP 3: Sigmoid activation
        # ────────────────────────────────────────────────────────────────
        sigma_pos = sigmoid(score_pos)  # σ(uᶜᵀ vʷ)  →  (B,)
        sigma_neg = sigmoid(score_neg)  # σ(uⁿᵀ vʷ)  →  (B, K)

        # ────────────────────────────────────────────────────────────────
        # STEP 4: SGNS loss (mean over batch)
        # ────────────────────────────────────────────────────────────────
        #   L = -log σ(score_pos) - Σ_k log σ(-score_neg)
        #
        # Note: log σ(-z) = log(1 - σ(z)), but we compute it stably:
        #   log σ(-z) = -z - log(1 + e^{-z}) = log(1 - σ(z))
        #
        # We use: log σ(z) = z - log(1 + e^z)  for large z (stable)
        #         log σ(z) = -log(1 + e^{-z})   for small z
        # But since we already have σ(z), we can just use log(σ(z)):
        eps = 1e-15  # numerical floor to avoid log(0)
        loss_pos = -np.log(np.maximum(sigma_pos, eps))           # (B,)
        loss_neg = -np.log(np.maximum(1.0 - sigma_neg, eps))     # (B, K)

        loss = np.sum(loss_pos + np.sum(loss_neg, axis=1))  # scalar (sum over batch)

        # ────────────────────────────────────────────────────────────────
        # STEP 5: Gradient signals
        # ────────────────────────────────────────────────────────────────
        #   From ∂/∂z log σ(z)  = 1 - σ(z):
        #     g_pos = σ(x) - 1    (want to maximize log σ(x), so gradient of -log σ(x))
        #
        #   From ∂/∂z log σ(-z) = -σ(z):
        #     g_neg = σ(y)         (gradient of -log σ(-y))
        #
        g_pos = sigma_pos - 1.0   # (B,)   — always ∈ (-1, 0)
        g_neg = sigma_neg         # (B, K) — always ∈ (0, 1)

        # ────────────────────────────────────────────────────────────────
        # STEP 6: Parameter gradients (vectorized outer products)
        # ────────────────────────────────────────────────────────────────

        # ∂L/∂u_pos[b] = g_pos[b] · v[b]
        grad_context = g_pos[:, np.newaxis] * v  # (B, d)

        # ∂L/∂u_neg[b,k] = g_neg[b,k] · v[b]
        grad_neg = g_neg[:, :, np.newaxis] * v[:, np.newaxis, :]  # (B, K, d)

        # ∂L/∂v[b] = g_pos[b] · u_pos[b]  +  Σ_k g_neg[b,k] · u_neg[b,k]
        grad_center = g_pos[:, np.newaxis] * u_pos  # (B, d)  — positive contribution
        # Add negative contributions: Σ_k g_neg[b,k] · u_neg[b,k,:]
        #   = einsum('bk,bkd->bd', g_neg, u_neg)
        grad_center += np.einsum('bk,bkd->bd', g_neg, u_neg)  # (B, d)

        # Return sum of gradients over batch (do not divide by B)
        # This matches sequential SGD update magnitudes.

        grads = SGNSGradients(
            grad_center=grad_center,
            grad_context=grad_context,
            grad_neg=grad_neg,
            center_ids=center_ids,
            context_ids=context_ids,
            neg_ids=neg_ids,
        )

        return loss, grads

    def get_embedding(self, mode: str = "input") -> np.ndarray:
        """Return the word embedding matrix.

        Args:
            mode: Which embedding to return:
                  "input"   — W_in (center embeddings, most common)
                  "output"  — W_out (context embeddings)
                  "average" — (W_in + W_out) / 2 (sometimes better for analogies)

        Returns:
            Embedding matrix of shape (vocab_size, embed_dim).
        """
        if mode == "input":
            return self.W_in.copy()
        elif mode == "output":
            return self.W_out.copy()
        elif mode == "average":
            return (self.W_in + self.W_out) / 2.0
        else:
            raise ValueError(f"Unknown embedding mode: {mode!r}. "
                             f"Use 'input', 'output', or 'average'.")

    def save(self, path: Path) -> None:
        """Save model parameters to a .npz file.

        Args:
            path: File path (should end in .npz).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W_in=self.W_in,
            W_out=self.W_out,
            vocab_size=self.vocab_size,
            embed_dim=self.embed_dim,
        )

    @classmethod
    def load(cls, path: Path) -> "SGNSModel":
        """Load model parameters from a .npz file.

        Args:
            path: Path to saved model file.

        Returns:
            Loaded SGNSModel.
        """
        data = np.load(path)
        model = cls.__new__(cls)
        model.W_in = data["W_in"]
        model.W_out = data["W_out"]
        model.vocab_size = int(data["vocab_size"])
        model.embed_dim = int(data["embed_dim"])
        return model
