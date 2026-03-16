# SGNS Mathematical Foundation

This document presents the mathematical underpinnings of Skip-Gram with Negative Sampling (SGNS), including the objective function, gradient derivations, and the PMI factorization interpretation.

---

## 1. Skip-Gram Objective

Given a corpus of words $w_1, w_2, \dots, w_T$, the skip-gram model seeks to maximize the probability of observing context words given center words:

$$\max_\theta \sum_{t=1}^{T} \sum_{-W \leq j \leq W, j \neq 0} \log P(w_{t+j} \mid w_t; \theta)$$

where $W$ is the context window half-size.

The softmax formulation uses:

$$P(c \mid w) = \frac{\exp(u_c^\top v_w)}{\sum_{c'} \exp(u_{c'}^\top v_w)}$$

where:
- $v_w \in \mathbb{R}^d$ = input (center) embedding for word $w$
- $u_c \in \mathbb{R}^d$ = output (context) embedding for context $c$

This is intractable for large vocabularies, motivating negative sampling.

---

## 2. Negative Sampling Objective

**SGNS** replaces the softmax with a binary classification task:

$$J = \log \sigma(u_c^\top v_w) + \sum_{i=1}^{K} \mathbb{E}_{n_i \sim P_n} [\log \sigma(-u_{n_i}^\top v_w)]$$

Loss to minimize:

$$L = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{K} \log \sigma(-u_{n_i}^\top v_w)$$

where:
- $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid function
- $K$ = number of negative samples
- $P_n(w) \propto \text{count}(w)^{3/4}$ is the noise distribution

---

## 3. Gradient Derivations

Using the identity $\frac{d}{dz} \log \sigma(z) = 1 - \sigma(z)$:

### Positive pair (score $x = u_c^\top v_w$):

$$\frac{\partial L}{\partial v_w} += (\sigma(x) - 1) \cdot u_c$$

$$\frac{\partial L}{\partial u_c} += (\sigma(x) - 1) \cdot v_w$$

### Each negative $i$ (score $y_i = u_{n_i}^\top v_w$):

$$\frac{\partial L}{\partial v_w} += \sigma(y_i) \cdot u_{n_i}$$

$$\frac{\partial L}{\partial u_{n_i}} += \sigma(y_i) \cdot v_w$$

### Batched vectorization:

For batch size $B$ and $K$ negatives:

```
v      = W_in[center_ids]       # (B, d)
u_pos  = W_out[context_ids]     # (B, d)
u_neg  = W_out[neg_ids]         # (B, K, d)

score_pos = sum(v * u_pos, axis=1)             # (B,)
score_neg = einsum('bd,bkd->bk', v, u_neg)     # (B, K)

g_pos = σ(score_pos) - 1                       # (B,)
g_neg = σ(score_neg)                            # (B, K)

∂L/∂u_pos = g_pos[:, None] * v                 # (B, d)
∂L/∂u_neg = g_neg[:, :, None] * v[:, None, :]  # (B, K, d)
∂L/∂v     = g_pos[:, None] * u_pos + einsum('bk,bkd->bd', g_neg, u_neg)
```

---

## 4. PMI Factorization (Levy & Goldberg, NIPS 2014)

### Theorem

At the global optimum of the SGNS objective with $K$ negative samples, the inner product of embeddings approximates the **shifted Pointwise Mutual Information**:

$$u_c^\top v_w = \text{PMI}(w, c) - \log K$$

where:

$$\text{PMI}(w,c) = \log \frac{P(w,c)}{P(w) \cdot P(c)}$$

### Interpretation

SGNS implicitly factorizes the matrix $M$ where:

$$M_{w,c} = \text{PMI}(w,c) - \log K = \text{SPMI}(w,c)$$

So:

$$W_{\text{in}} \cdot W_{\text{out}}^\top \approx M_{\text{SPMI}}$$

### Verification

We compute the Frobenius-norm reconstruction error:

$$\epsilon = \| W_{\text{in,sub}} W_{\text{out,sub}}^\top - M_{\text{SPMI}} \|_F$$

on a subset of top-frequency words, confirming this theoretical result empirically.

---

## 5. Subsampling

Frequent words like "the", "a" provide less training signal. We randomly discard them with probability:

$$P_{\text{keep}}(w) = \min\left(1, \sqrt{\frac{t}{f_w}} + \frac{t}{f_w}\right)$$

where $f_w$ is the word's relative frequency and $t \approx 10^{-5}$.

---

## 6. Dynamic Windows

Instead of a fixed window $W$, for each center position we sample $R \sim \text{Uniform}(1, W)$. This effectively weights closer words more: a word at distance 1 always appears in the window, while a word at distance $W$ appears with probability $1/W$.

---

## References

1. Mikolov et al., "Efficient Estimation of Word Representations in Vector Space" (2013).
2. Mikolov et al., "Distributed Representations of Words and Phrases and their Compositionality" (2013). arXiv:1310.4546
3. Levy & Goldberg, "Neural Word Embedding as Implicit Matrix Factorization" (NIPS 2014).
4. Goldberg & Levy, "word2vec Explained" (2014). arXiv:1402.3722
