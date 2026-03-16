# Architecture

This document describes the component architecture and data flow of the Word2Vec SGNS implementation.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        word2vec Pipeline                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │   data/       │    │   core/       │    │    train/            │  │
│  │              │    │              │    │                      │  │
│  │ download.py  │───>│ sampler.py   │───>│  trainer.py          │  │
│  │ preprocess.py│    │ model.py  ⭐ │    │  hooks.py            │  │
│  │              │    │ optimizer.py │    │                      │  │
│  │ Vocabulary   │    │ schedule.py  │    │ TrainingConfig       │  │
│  └──────────────┘    └──────────────┘    └────────┬─────────────┘  │
│                                                    │                │
│                                           ┌────────▼─────────┐     │
│                                           │  Trained Model   │     │
│                                           │  (W_in, W_out)   │     │
│                                           └──┬──────┬──┬─────┘     │
│                                              │      │  │           │
│  ┌──────────────┐    ┌──────────────┐    ┌───▼──────▼──▼────────┐  │
│  │   eval/       │    │  analysis/   │    │                      │  │
│  │              │    │              │    │  Post-Training        │  │
│  │ intrinsic.py │    │ pmi_fact.py  │    │  Analysis & Eval     │  │
│  │ neighbors.py │    │ morphology.py│    │                      │  │
│  │ visualize.py │    │ subspace.py  │    │  (Reads saved model) │  │
│  │              │    │ pos_var_dim  │    │                      │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  cli.py — Typer + Rich CLI                                   │   │
│  │  Subcommands: train | eval | analyze | query                 │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Training Step Data Flow

```
                     ┌─────────────────────────────────┐
                     │          Token IDs Array         │
                     │       [14, 0, 285, 7, ...]       │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │    Subsampling (P_keep check)    │
                     │   Discard frequent tokens        │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │   Dynamic Window (R ~ U(1,W))   │
                     │   Generate (center, context)     │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │      Batch + Neg Samples         │
                     │  center_ids (B,)                 │
                     │  context_ids (B,)                │
                     │  neg_ids (B, K)                  │
                     └──────────────┬──────────────────┘
                                    │
              ┌─────────────────────▼─────────────────────┐
              │            SGNS Forward Pass               │
              │                                            │
              │  v = W_in[centers]           → (B, d)      │
              │  u_pos = W_out[contexts]     → (B, d)      │
              │  u_neg = W_out[neg_ids]      → (B, K, d)   │
              │                                            │
              │  score_pos = diag(v · u_posᵀ) → (B,)      │
              │  score_neg = v ⊗ u_neg         → (B, K)    │
              │                                            │
              │  σ_pos = sigmoid(score_pos)                │
              │  σ_neg = sigmoid(score_neg)                │
              │                                            │
              │  L = -log(σ_pos) - Σ_k log(1 - σ_neg)     │
              └─────────────────────┬─────────────────────┘
                                    │
              ┌─────────────────────▼─────────────────────┐
              │           SGNS Backward Pass               │
              │                                            │
              │  g_pos = σ_pos - 1            → (B,)       │
              │  g_neg = σ_neg                → (B, K)     │
              │                                            │
              │  ∂L/∂u_pos = g_pos · v        → (B, d)     │
              │  ∂L/∂u_neg = g_neg · v        → (B,K,d)    │
              │  ∂L/∂v = g_pos·u_pos + Σg_neg·u_neg       │
              └─────────────────────┬─────────────────────┘
                                    │
              ┌─────────────────────▼─────────────────────┐
              │         Optimizer (SGD / Adagrad)          │
              │                                            │
              │  W_in[centers]  -= lr · ∂L/∂v              │
              │  W_out[contexts]-= lr · ∂L/∂u_pos          │
              │  W_out[neg_ids] -= lr · ∂L/∂u_neg          │
              │                                            │
              │  (sparse updates via np.add.at)            │
              └─────────────────────┬─────────────────────┘
                                    │
              ┌─────────────────────▼─────────────────────┐
              │           LR Schedule Update               │
              │  lr = lr_start × max(ε, 1 - progress)     │
              └───────────────────────────────────────────┘
```

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Matrix layout | Row-major (V×d) | Natural for NumPy; row = one word's embedding |
| W_in init | Xavier uniform | Breaks symmetry, controls gradient scale |
| W_out init | Zeros | Matches original word2vec C code |
| Neg sampling | Unigram table (10M) | O(1) sampling, matches original implementation |
| Sparse updates | `np.add.at` | Correct accumulation for repeated indices |
| LR decay | Linear over total tokens | Matches original word2vec, simple and effective |
| Analysis modules | Post-training only | Clean separation; don't affect training correctness |
