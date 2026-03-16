# Design Tradeoffs

This document discusses the key design decisions in Word2Vec and contrast alternatives.

---

## 1. SGNS vs CBOW

| Aspect | Skip-Gram (SGNS) | CBOW |
|--------|------------------|------|
| **Task** | Predict context from center | Predict center from context |
| **Rare words** | Better — each word is a center many times | Worse — rare words averaged out in context |
| **Training speed** | Slower (more pairs per position) | Faster |
| **Common choice** | Default for most tasks | Good for high-frequency tasks |

**Our choice: SGNS** — better for rare words and produces higher-quality embeddings on standard benchmarks. The mathematical transparency of the per-pair objective also makes SGNS the ideal pedagogical choice.

---

## 2. Negative Sampling vs Hierarchical Softmax vs Full Softmax

| Method | Complexity per step | Quality | Implementation |
|--------|-------------------|---------|---------------|
| **Full softmax** | O(V·d) | Best (exact) | Impractical for V > 10K |
| **Hierarchical softmax** | O(d·log V) | Good | Complex tree structure |
| **Negative sampling** | O(K·d), K=5-20 | Very good | Simple, vectorizable |

**Our choice: Negative sampling (K=5)** — the efficiency/quality tradeoff is excellent. K=5 is sufficient for large corpora; K=15-20 for small ones. Additionally, negative sampling has a clean theoretical interpretation as shifted PMI factorization.

---

## 3. SGNS (Online) vs Explicit SVD (GloVe-like)

| Aspect | SGNS (This project) | Explicit SVD / GloVe |
|--------|---------------------|---------------------|
| **Approach** | Online gradient descent on word pairs | Factorize pre-computed co-occurrence matrix |
| **Memory** | O(V·d) embeddings only | O(V²) for co-occurrence matrix |
| **Scalability** | Streams through corpus | Must fit matrix in memory |
| **Theory** | Implicitly factorizes SPMI | Explicitly factorizes log co-occurrence |
| **Quality** | Comparable | Comparable |

**Our choice: SGNS** — more natural for a "from-scratch" implementation, avoids the massive co-occurrence matrix, and the implicit factorization view is a powerful theoretical insight.

---

## 4. Optimizer: SGD vs Adagrad

| Aspect | SGD (linear decay) | Adagrad |
|--------|-------------------|---------|
| **Update rule** | `param -= lr · grad` | `param -= lr · grad / √(Σgrad²)` |
| **Rare words** | Same LR for all | Higher effective LR for rare words |
| **Memory** | No extra state | O(V·d) accumulator |
| **Original W2V** | ✓ (default) | Used in GloVe |

**Default: SGD** — matches the original implementation and is the well-understood baseline. We offer Adagrad as an option for experiments on rare-word quality.

---

## 5. Embedding Dimension: 50 vs 100 vs 300

| Dimension | text8 Analogy Acc | Memory (V=70K) | Speed |
|-----------|-------------------|----------------|-------|
| 50 | ~15% | 27 MB | Fast |
| 100 | ~22% | 54 MB | Medium |
| 300 | ~30% | 160 MB | Slow |

**Default: 100** — good balance of quality, speed, and memory. The user can increase to 300 for research-grade embeddings.

---

## 6. Core SGNS vs Experimental POS-Variable-Dim Extension

| Aspect | Core SGNS | POS-Variable-Dim (Experimental) |
|--------|-----------|-------------------------------|
| **Maturity** | Well-established (2013) | Research prototype (2026) |
| **Theory** | PMI factorization proven | Conjectural |
| **Implementation** | Production-grade | Proof-of-concept |
| **Role in project** | Central contribution | Optional extension |
| **Location** | `core/model.py` | `analysis/pos_variable_dim.py` |

The POS-variable-dim extension is explicitly separated to keep the core SGNS implementation clean and trustworthy.

---

## 7. Shared vs Per-Pair Negative Samples

| Approach | Sampling cost | Gradient accuracy | Use case |
|----------|--------------|-------------------|----------|
| **Per-pair** | O(B·K) | Exact | Default |
| **Shared** | O(K) | Approximate | Ablation, speed |

Sharing negatives across a batch reduces sampling overhead but provides slightly biased gradients. We implement both and report the ablation in `experiments.md`.

---

## References

- Mikolov et al. (2013), arXiv:1310.4546
- Levy & Goldberg (2014), NIPS
- Pennington et al., "GloVe: Global Vectors for Word Representation" (2014)
- Khobare & Bischof, HiPC 2021 — Parallel SGNS
