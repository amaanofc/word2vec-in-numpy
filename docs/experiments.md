# Experiments

Document for recording training configurations, results, and analysis outputs.

---

## Experiment 1: Baseline SGNS on text8

### Configuration

```bash
word2vec train \
    --corpus text8 \
    --dim 100 \
    --epochs 5 \
    --batch-size 512 \
    --negatives 5 \
    --window 5 \
    --lr 0.025 \
    --min-count 5 \
    --optimizer sgd \
    --seed 42
```

### Expected Results

| Metric | Expected Range |
|--------|---------------|
| Final training loss | 2.5 - 3.5 |
| Google analogy accuracy | 20-30% |
| WordSim353 Spearman ρ | 0.50-0.65 |
| PMI reconstruction correlation | 0.3-0.6 |

### Results

_(To be filled after training)_

---

## Experiment 2: Adagrad vs SGD

### Configuration

Same as Experiment 1, but with `--optimizer adagrad`.

### Hypothesis

Adagrad should improve rare-word quality (higher similarity scores for less frequent words) at the cost of slightly higher memory usage.

### Results

_(To be filled after training)_

---

## Experiment 3: Shared vs Per-Pair Negatives

### Configuration

Same as Experiment 1, but with `--shared-neg`.

### Hypothesis

Shared negatives should train ~10-20% faster with minimal quality degradation.

### Results

_(To be filled after training)_

---

## Experiment 4: Embedding Dimension Sweep

### Configuration

Train with dim ∈ {50, 100, 200, 300}, all other params from Experiment 1.

### Expected Trend

Higher dimensions → better analogy accuracy, diminishing returns past 200.

### Results

_(To be filled after training)_

---

## Analysis Results

### PMI Factorization (Experiment 1 model)

```bash
word2vec analyze pmi \
    --model output/model_final.npz \
    --vocab output/vocab.json \
    --corpus text8 \
    --subset 2000
```

_(To be filled after analysis)_

### Morphological Transformation Vectors

```bash
word2vec analyze morphology \
    --model output/model_final.npz \
    --vocab output/vocab.json
```

_(To be filled after analysis)_

### Semantic Subspace Analysis

```bash
word2vec analyze subspace \
    --model output/model_final.npz \
    --vocab output/vocab.json
```

_(To be filled after analysis)_
