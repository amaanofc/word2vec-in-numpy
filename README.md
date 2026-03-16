# Word2Vec SGNS — Pure NumPy Implementation

A mathematically transparent **Skip-Gram with Negative Sampling (SGNS)** implementation in pure NumPy, elevated by PMI factorization analysis, morphological/subspace probes, and a polished CLI.

---

## ✨ Highlights

- **Core SGNS engine** with fully vectorized forward/backward pass, numerically stable sigmoid, and explicit equation references
- **PMI factorization analysis** validating Levy & Goldberg's NIPS 2014 result: SGNS implicitly factorizes a shifted PMI matrix
- **Morphological transformation vectors**: demonstrates that embedding differences capture regular morphological patterns
- **Semantic subspace analysis**: PCA-based subspace extraction showing semantic grouping in embedding space
- **Beautiful CLI** with Rich progress bars, tables, and panels
- **Comprehensive tests** with numerical gradient verification via finite differences
- **Extensive documentation**: mathematical derivations, architecture diagrams, tradeoff analysis

---

## 🚀 Quick Start

### Installation

```bash
pip install -e .
```

### Train

```bash
# Downloads text8 automatically on first run
word2vec train --dim 100 --epochs 5 --negatives 5

# Or specify a custom corpus
word2vec train --corpus path/to/corpus.txt --output ./my_model
```

### Evaluate

```bash
# Word analogies (king:queen :: man:?)
word2vec eval analogies -m output/model_final.npz -v output/vocab.json -d data/eval/google_analogies.txt

# Word similarity (Spearman correlation)
word2vec eval similarity -m output/model_final.npz -v output/vocab.json -d data/eval/wordsim353.txt

# Visualization
word2vec eval visualize -m output/model_final.npz -v output/vocab.json --method pca -o plots/pca.png
```

### Analyze

```bash
# PMI factorization check (Levy & Goldberg)
word2vec analyze pmi -m output/model_final.npz -v output/vocab.json -c text8

# Morphological transformation vectors
word2vec analyze morphology -m output/model_final.npz -v output/vocab.json

# Semantic subspace analysis
word2vec analyze subspace -m output/model_final.npz -v output/vocab.json

# [Experimental] POS-aware variable-dim embeddings
word2vec analyze pos -m output/model_final.npz -v output/vocab.json
```

### Interactive Query

```bash
# Query nearest neighbors
word2vec query -m output/model_final.npz -v output/vocab.json -w "king"

# Solve analogy
word2vec query -m output/model_final.npz -v output/vocab.json -a "king:queen::man:?"

# Interactive mode
word2vec query -m output/model_final.npz -v output/vocab.json
```

---

## 📐 Mathematical Foundation

The SGNS objective for center word *w*, context *c*, and negatives *n₁…nₖ*:

**Minimize:**

$$L = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^K \log \sigma(-u_{n_i}^\top v_w)$$

At convergence, this implicitly factorizes the shifted PMI matrix (Levy & Goldberg, NIPS 2014):

$$u_c^\top v_w \approx \text{PMI}(w,c) - \log K$$

See [`docs/math.md`](docs/math.md) for full derivations.

---

## 🏗️ Architecture

```
word2vec/
├── data/           # Download & preprocessing pipeline
│   ├── download.py
│   └── preprocess.py
├── core/           # SGNS engine (the ⭐ of the project)
│   ├── model.py    # Forward/backward with vectorized gradients
│   ├── sampler.py  # Negative sampling, dynamic windows
│   ├── optimizer.py # SGD + Adagrad with sparse updates
│   └── schedule.py # Linear decay + warmup
├── train/          # Training loop with hooks
│   ├── trainer.py
│   └── hooks.py
├── eval/           # Evaluation benchmarks
│   ├── intrinsic.py # WordSim353, Google analogies
│   ├── neighbors.py # Nearest-neighbor queries
│   └── visualize.py # PCA / t-SNE plots
├── analysis/       # Post-training analysis (reads saved models)
│   ├── pmi_factorization.py  # Levy & Goldberg verification
│   ├── morphology.py         # Transformation vectors
│   ├── subspace.py            # Semantic subspace analysis
│   └── pos_variable_dim.py    # [Experimental] POS-aware dims
├── cli.py          # Typer + Rich CLI
docs/
├── math.md         # SGNS math & gradients
├── architecture.md # Component & data-flow diagrams
├── breakdown.md    # Step-by-step training walkthrough
├── tradeoffs.md    # Design decision analysis
└── experiments.md  # Experiment tracking
tests/
├── test_gradients.py        # Finite-difference gradient checks
├── test_sampler.py          # Sampling distribution tests
└── test_pmi_factorization.py # PMI computation tests
```

---

## 🧪 Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Key tests:
- **Gradient checks**: Finite-difference verification of all analytical gradients
- **Sampler tests**: Unigram^{3/4} distribution validation, subsampling reduction
- **PMI tests**: Hand-verifiable co-occurrence counts, SPMI = PMI - log(k)

---

## 📚 References

1. Mikolov et al., "Distributed Representations of Words and Phrases and their Compositionality" (2013). [arXiv:1310.4546](https://arxiv.org/abs/1310.4546)
2. Levy & Goldberg, "Neural Word Embedding as Implicit Matrix Factorization" (NIPS 2014). [Paper](https://papers.nips.cc/paper/5477)
3. Soricut & Och, "Unsupervised Morphology Induction Using Word Embeddings" (2015). [Google Research](https://research.google/pubs/unsupervised-morphology-induction-using-word-embeddings/)
4. Khobare & Bischof, "Faster Parallel Word Embedding Training" (HiPC 2021). [ETH](https://acl.inf.ethz.ch/publications/hipc21-wordembed.pdf)

---

## License

MIT
