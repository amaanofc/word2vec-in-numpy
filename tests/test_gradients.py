"""
Numerical gradient checks for SGNS model.

Verifies that the analytical gradients computed in model.forward_backward()
match numerical gradients computed via finite differences.

This is the most important test: if gradients are wrong, nothing else
can work correctly.
"""

import numpy as np
import pytest

from word2vec.core.model import SGNSModel, sigmoid


class TestSigmoid:
    """Test the numerically stable sigmoid implementation."""

    def test_basic_values(self):
        """σ(0) = 0.5, σ(large) ≈ 1, σ(-large) ≈ 0."""
        assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)
        assert sigmoid(np.array([100.0]))[0] > 0.999
        assert sigmoid(np.array([-100.0]))[0] < 0.001

    def test_symmetry(self):
        """σ(x) + σ(-x) = 1."""
        x = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
        assert np.allclose(sigmoid(x) + sigmoid(-x), 1.0)

    def test_no_overflow(self):
        """Should not produce NaN/Inf for extreme values."""
        x = np.array([-1000.0, -500.0, 500.0, 1000.0])
        result = sigmoid(x)
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_batch(self):
        """Works with 2D arrays."""
        x = np.random.randn(10, 5)
        result = sigmoid(x)
        assert result.shape == (10, 5)
        assert np.all(result > 0)
        assert np.all(result < 1)


class TestSGNSGradients:
    """Numerical gradient verification for SGNS forward_backward."""

    def setup_method(self):
        """Set up a small model for testing."""
        self.vocab_size = 50
        self.embed_dim = 10
        self.batch_size = 4
        self.num_negatives = 3
        self.eps = 1e-5  # finite difference step size

        np.random.seed(42)
        self.model = SGNSModel(self.vocab_size, self.embed_dim, seed=42)

        # Generate random batch
        self.center_ids = np.random.randint(0, self.vocab_size, self.batch_size)
        self.context_ids = np.random.randint(0, self.vocab_size, self.batch_size)
        self.neg_ids = np.random.randint(
            0, self.vocab_size, (self.batch_size, self.num_negatives)
        )

    def _compute_loss(self, model: SGNSModel) -> float:
        """Compute loss without modifying the model."""
        loss, _ = model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )
        return loss

    def test_grad_W_in(self):
        """Verify ∂L/∂W_in via finite differences."""
        loss, grads = self.model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )

        # Check gradient for each unique center word
        for idx in range(self.batch_size):
            word_id = self.center_ids[idx]
            for dim in range(self.embed_dim):
                # Perturb +ε
                self.model.W_in[word_id, dim] += self.eps
                loss_plus = self._compute_loss(self.model)
                self.model.W_in[word_id, dim] -= self.eps

                # Perturb -ε
                self.model.W_in[word_id, dim] -= self.eps
                loss_minus = self._compute_loss(self.model)
                self.model.W_in[word_id, dim] += self.eps

                # Numerical gradient
                numerical_grad = (loss_plus - loss_minus) / (2 * self.eps)

                # Analytical gradient (from forward_backward)
                analytical_grad = grads.grad_center[idx, dim]

                assert np.isclose(numerical_grad, analytical_grad, atol=1e-4), (
                    f"W_in gradient mismatch at batch={idx}, dim={dim}: "
                    f"numerical={numerical_grad:.6f}, analytical={analytical_grad:.6f}"
                )

    def test_grad_W_out_positive(self):
        """Verify ∂L/∂W_out for positive context words."""
        loss, grads = self.model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )

        for idx in range(self.batch_size):
            word_id = self.context_ids[idx]
            for dim in range(self.embed_dim):
                self.model.W_out[word_id, dim] += self.eps
                loss_plus = self._compute_loss(self.model)
                self.model.W_out[word_id, dim] -= self.eps

                self.model.W_out[word_id, dim] -= self.eps
                loss_minus = self._compute_loss(self.model)
                self.model.W_out[word_id, dim] += self.eps

                numerical_grad = (loss_plus - loss_minus) / (2 * self.eps)
                analytical_grad = grads.grad_context[idx, dim]

                assert np.isclose(numerical_grad, analytical_grad, atol=1e-4), (
                    f"W_out(pos) gradient mismatch at batch={idx}, dim={dim}: "
                    f"numerical={numerical_grad:.6f}, analytical={analytical_grad:.6f}"
                )

    def test_grad_W_out_negative(self):
        """Verify ∂L/∂W_out for negative samples."""
        loss, grads = self.model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )

        for idx in range(self.batch_size):
            for k in range(self.num_negatives):
                word_id = self.neg_ids[idx, k]
                for dim in range(min(3, self.embed_dim)):  # Check first 3 dims for speed
                    self.model.W_out[word_id, dim] += self.eps
                    loss_plus = self._compute_loss(self.model)
                    self.model.W_out[word_id, dim] -= self.eps

                    self.model.W_out[word_id, dim] -= self.eps
                    loss_minus = self._compute_loss(self.model)
                    self.model.W_out[word_id, dim] += self.eps

                    numerical_grad = (loss_plus - loss_minus) / (2 * self.eps)

                    # Analytical gradient is the sum of all references to this word_id
                    # in both context_ids and neg_ids
                    analytical_grad_pos = np.sum(
                        grads.grad_context[self.context_ids == word_id, dim]
                    )
                    analytical_grad_neg = np.sum(
                        grads.grad_neg[self.neg_ids == word_id, dim]
                    )
                    analytical_grad = analytical_grad_pos + analytical_grad_neg

                    assert np.isclose(numerical_grad, analytical_grad, atol=1e-4), (
                        f"W_out(neg) gradient mismatch at batch={idx}, neg={k}, dim={dim}: "
                        f"numerical={numerical_grad:.6f}, analytical={analytical_grad:.6f}"
                    )

    def test_loss_positive(self):
        """Loss should always be non-negative."""
        loss, _ = self.model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )
        assert loss >= 0, f"Loss should be non-negative, got {loss}"

    def test_loss_decreases_with_training(self):
        """A few SGD steps should reduce loss on this fixed batch."""
        from word2vec.core.optimizer import SGDOptimizer

        optimizer = SGDOptimizer()
        initial_loss, _ = self.model.forward_backward(
            self.center_ids, self.context_ids, self.neg_ids
        )

        for _ in range(50):
            loss, grads = self.model.forward_backward(
                self.center_ids, self.context_ids, self.neg_ids
            )
            optimizer.step(self.model, grads, lr=0.1)

        assert loss < initial_loss, (
            f"Loss should decrease after training: initial={initial_loss:.4f}, final={loss:.4f}"
        )


class TestModelSaveLoad:
    """Test model serialization."""

    def test_save_load_roundtrip(self, tmp_path):
        model = SGNSModel(100, 50, seed=42)
        path = tmp_path / "model.npz"
        model.save(path)

        loaded = SGNSModel.load(path)
        assert loaded.vocab_size == model.vocab_size
        assert loaded.embed_dim == model.embed_dim
        assert np.allclose(loaded.W_in, model.W_in)
        assert np.allclose(loaded.W_out, model.W_out)

    def test_get_embedding_modes(self):
        model = SGNSModel(100, 50, seed=42)
        model.W_out = np.ones_like(model.W_out)

        assert model.get_embedding("input").shape == (100, 50)
        assert model.get_embedding("output").shape == (100, 50)
        assert model.get_embedding("average").shape == (100, 50)
        assert np.allclose(
            model.get_embedding("average"),
            (model.W_in + model.W_out) / 2,
        )
