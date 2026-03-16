"""
Word2Vec SGNS — A mathematically transparent implementation in pure NumPy.

This package implements Skip-Gram with Negative Sampling (SGNS) as described
in Mikolov et al. (2013), with additional analysis modules grounded in
Levy & Goldberg's PMI factorization perspective (NIPS 2014).

Modules:
    data/        — Corpus download and preprocessing pipeline
    core/        — SGNS model, sampler, optimizer, schedule
    train/       — Training loop with hook system
    eval/        — Intrinsic evaluation (similarity, analogies, visualization)
    analysis/    — PMI factorization, morphology, subspace analysis
    cli          — Rich command-line interface
"""

__version__ = "1.0.0"
