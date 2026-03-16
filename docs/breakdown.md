# Step-by-Step Training Walk-Through

This document walks through exactly what happens during a **single training step** with concrete numbers.

---

## Setup

| Parameter | Value |
|-----------|-------|
| Vocab size V | 71,290 |
| Embedding dim d | 100 |
| Batch size B | 4 (for clarity) |
| Negatives K | 5 |
| Learning rate | 0.020 |

---

## Step 1: Batch Selection

The sampler has produced 4 (center, context) pairs from the subsampled corpus:

| Pair | Center word | Center ID | Context word | Context ID |
|------|-------------|-----------|--------------|------------|
| 1 | "neural" | 1847 | "network" | 952 |
| 2 | "france" | 312 | "paris" | 1205 |
| 3 | "deep" | 2001 | "learning" | 487 |
| 4 | "king" | 885 | "queen" | 3742 |

Negative samples drawn from the unigram^{3/4} table (K=5 per pair):

```
neg_ids = [[12450, 891, 34001, 5523, 18902],    # negatives for pair 1
           [7102, 45210, 331, 28844, 9017],      # negatives for pair 2
           [50123, 2244, 18330, 6678, 42001],     # negatives for pair 3
           [15609, 38871, 1002, 55231, 7893]]     # negatives for pair 4
```

---

## Step 2: Embedding Lookup

```python
v     = W_in[center_ids]     # shape (4, 100) — center embeddings
u_pos = W_out[context_ids]   # shape (4, 100) — positive context embeddings
u_neg = W_out[neg_ids]       # shape (4, 5, 100) — negative embeddings
```

Each row is a 100-dimensional vector.

---

## Step 3: Score Computation

**Positive scores** — dot product between center and positive context:

```python
score_pos = np.sum(v * u_pos, axis=1)  # shape (4,)
# Example: [2.31, -0.45, 1.87, 0.92]
```

**Negative scores** — dot product between center and each negative:

```python
score_neg = np.einsum('bd,bkd->bk', v, u_neg)  # shape (4, 5)
# Example: [[-0.12, 0.83, -1.50, 0.04, -0.67],
#           [ 0.55, -0.31, 1.22, -0.89, 0.18],
#           [-0.73, 0.41, 0.09, -1.12, 0.56],
#           [ 0.28, -0.95, 0.63, 0.11, -0.44]]
```

---

## Step 4: Sigmoid and Loss

```python
σ_pos = sigmoid(score_pos)
# [0.909, 0.389, 0.866, 0.715]

σ_neg = sigmoid(score_neg)
# [[0.470, 0.696, 0.182, 0.510, 0.339],
#  [0.634, 0.423, 0.772, 0.291, 0.545],
#  [0.325, 0.601, 0.522, 0.246, 0.637],
#  [0.570, 0.279, 0.653, 0.527, 0.392]]
```

**Per-pair loss:**
```
L[b] = -log(σ_pos[b]) - Σ_k log(1 - σ_neg[b,k])

L[0] = -log(0.909) - [log(0.530) + log(0.304) + log(0.818) + log(0.490) + log(0.661)]
     ≈ 0.095 + [0.635 + 1.191 + 0.201 + 0.713 + 0.414]
     ≈ 3.249

Mean batch loss = mean(L) ≈ 3.1
```

---

## Step 5: Gradient Signals

```python
g_pos = σ_pos - 1
# [-0.091, -0.611, -0.134, -0.285]  ← always negative (push positive closer)

g_neg = σ_neg
# [[ 0.470, 0.696, ...], ...]  ← always positive (push negatives apart)
```

---

## Step 6: Parameter Gradients

**Center embedding gradient** (∂L/∂v):
```python
grad_v[b] = g_pos[b] * u_pos[b]  +  Σ_k g_neg[b,k] * u_neg[b,k]
```

This pushes the center embedding:
- **toward** the positive context (g_pos < 0, so direction is toward u_pos)
- **away** from negative contexts (g_neg > 0, so direction is away from u_neg)

**Output embedding gradients** (∂L/∂u):
```python
grad_u_pos[b] = g_pos[b] * v[b]     # push positive context toward center
grad_u_neg[b,k] = g_neg[b,k] * v[b] # push negatives away from center
```

---

## Step 7: Parameter Update (SGD)

```python
# Sparse updates via np.add.at (handles repeated indices correctly)
W_in[center_ids]  -= 0.020 * grad_v       # Update 4 rows of W_in
W_out[context_ids] -= 0.020 * grad_u_pos   # Update 4 rows of W_out
W_out[neg_ids]     -= 0.020 * grad_u_neg   # Update 20 rows of W_out
```

Total updates: 4 + 4 + 20 = **28 rows** out of 71,290 (0.04%).
This is why SGNS is efficient: each step only touches a tiny fraction of the parameters.

---

## Step 8: Learning Rate Update

```python
tokens_processed += 4  # batch_size
progress = tokens_processed / total_tokens
lr = 0.025 * max(0.0001, 1 - progress)  # linear decay
```

---

## What Happens Over Training

After millions of steps:
- Words that frequently co-occur develop **similar** input embeddings
- The inner product `W_in @ W_out.T` converges to the **shifted PMI matrix**
- Semantic relationships emerge as linear directions in the space
