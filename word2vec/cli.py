"""
Word2Vec SGNS — Rich Command-Line Interface.

Provides subcommands for the full pipeline:
    word2vec train       — Train SGNS on a corpus
    word2vec eval        — Run evaluation benchmarks
    word2vec analyze     — Run analysis modules
    word2vec query       — Interactive nearest-neighbor / analogy queries

Built with Typer + Rich for beautiful terminal output.

References:
    - Typer: https://typer.tiangolo.com
    - Rich:  https://rich.readthedocs.io
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()

# ── App and subcommands ────────────────────────────────────────────────
app = typer.Typer(
    name="word2vec",
    help="Word2Vec SGNS — A mathematically transparent implementation in pure NumPy.",
    add_completion=False,
    rich_markup_mode="rich",
)

eval_app = typer.Typer(help="Evaluation benchmarks")
analyze_app = typer.Typer(help="Research analysis modules")
app.add_typer(eval_app, name="eval")
app.add_typer(analyze_app, name="analyze")


# ── Banner ─────────────────────────────────────────────────────────────

def show_banner() -> None:
    banner = Text()
    banner.append("╔══════════════════════════════════════════════════╗\n", style="bold cyan")
    banner.append("║       ", style="bold cyan")
    banner.append("Word2Vec SGNS", style="bold white")
    banner.append("  — Pure NumPy        ", style="dim")
    banner.append("  ║\n", style="bold cyan")
    banner.append("║  ", style="bold cyan")
    banner.append("Skip-Gram with Negative Sampling + PMI Analysis", style="dim")
    banner.append("  ║\n", style="bold cyan")
    banner.append("╚══════════════════════════════════════════════════╝", style="bold cyan")
    console.print(banner)


# ── Train command ──────────────────────────────────────────────────────

@app.command()
def train(
    corpus: Path = typer.Option(
        None, "--corpus", "-c",
        help="Path to corpus file. If not provided, downloads text8.",
    ),
    output: Path = typer.Option(
        Path("./output"), "--output", "-o",
        help="Directory to save trained model.",
    ),
    dim: int = typer.Option(100, "--dim", "-d", help="Embedding dimension."),
    epochs: int = typer.Option(5, "--epochs", "-e", help="Number of training epochs."),
    batch_size: int = typer.Option(512, "--batch-size", "-b", help="Batch size."),
    negatives: int = typer.Option(5, "--negatives", "-k", help="Number of negative samples."),
    window: int = typer.Option(5, "--window", "-w", help="Max context window half-size."),
    lr: float = typer.Option(0.025, "--lr", help="Initial learning rate."),
    min_count: int = typer.Option(5, "--min-count", help="Minimum word frequency."),
    optimizer: str = typer.Option("sgd", "--optimizer", help="Optimizer: 'sgd' or 'adagrad'."),
    subsample: float = typer.Option(1e-5, "--subsample", help="Subsampling threshold."),
    shared_neg: bool = typer.Option(False, "--shared-neg", help="Share negatives per batch."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    log_every: int = typer.Option(500, "--log-every", help="Log metrics every N steps."),
    eval_every: int = typer.Option(5000, "--eval-every", help="Run eval every N steps."),
    checkpoint_every: int = typer.Option(10000, "--checkpoint-every", help="Save checkpoint every N steps."),
) -> None:
    """Train SGNS word embeddings on a corpus."""
    show_banner()

    import numpy as np
    from word2vec.data.download import download_text8
    from word2vec.data.preprocess import preprocess_corpus
    from word2vec.core.model import SGNSModel
    from word2vec.train.trainer import Trainer, TrainingConfig
    from word2vec.train.hooks import LoggingHook, CheckpointHook, EvalHook

    # Download corpus if needed
    if corpus is None:
        corpus = download_text8()

    # Preprocess
    vocab, token_ids = preprocess_corpus(corpus, min_count=min_count, subsample_threshold=subsample)

    # Create model
    model = SGNSModel(vocab.size, dim, seed=seed)

    # Configure training
    config = TrainingConfig(
        embed_dim=dim,
        epochs=epochs,
        batch_size=batch_size,
        num_negatives=negatives,
        max_window=window,
        optimizer_type=optimizer,
        lr_start=lr,
        subsample_threshold=subsample,
        shared_negatives=shared_neg,
        seed=seed,
    )

    # Set up hooks
    hooks = [
        LoggingHook(every_n_steps=log_every),
        EvalHook(every_n_steps=eval_every),
        CheckpointHook(save_dir=output / "checkpoints", every_n_steps=checkpoint_every),
    ]

    # Train
    trainer = Trainer(model, vocab, config, hooks)
    results = trainer.train(token_ids, save_dir=output)

    console.print(Panel(
        f"[green]Training complete![/green]\n"
        f"Steps: {results['total_steps']:,}  |  "
        f"Final loss: {results['final_loss']:.4f}\n"
        f"Model saved to: {output}",
        title="✓ Finished",
        border_style="green",
    ))


# ── Eval subcommands ───────────────────────────────────────────────────

@eval_app.command("similarity")
def eval_similarity(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Path to similarity dataset."),
    embedding_mode: str = typer.Option("input", "--embedding", help="'input', 'output', or 'average'."),
) -> None:
    """Evaluate on a word similarity benchmark (Spearman correlation)."""
    show_banner()

    from word2vec.core.model import SGNSModel
    from word2vec.data.preprocess import Vocabulary
    from word2vec.eval.intrinsic import eval_word_similarity

    m = SGNSModel.load(model)
    v = Vocabulary.load(vocab)
    embeddings = m.get_embedding(embedding_mode)

    results = eval_word_similarity(embeddings, v.word2idx, dataset)

    console.print(Panel(
        f"Spearman ρ = [bold green]{results['spearman_rho']:.4f}[/bold green]\n"
        f"Coverage: {results['coverage']:.1%}  |  Pairs: {results['num_pairs']}",
        title="Word Similarity Results",
        border_style="cyan",
    ))


@eval_app.command("analogies")
def eval_analogies_cmd(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Path to analogy dataset."),
    embedding_mode: str = typer.Option("input", "--embedding", help="'input', 'output', or 'average'."),
) -> None:
    """Evaluate on the analogy benchmark (3CosAdd accuracy)."""
    show_banner()

    from word2vec.core.model import SGNSModel
    from word2vec.data.preprocess import Vocabulary
    from word2vec.eval.intrinsic import eval_analogies, print_eval_results

    m = SGNSModel.load(model)
    v = Vocabulary.load(vocab)
    embeddings = m.get_embedding(embedding_mode)

    results = eval_analogies(embeddings, v.word2idx, v.idx2word, dataset)
    print_eval_results({}, results)


@eval_app.command("visualize")
def eval_visualize(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    method: str = typer.Option("pca", "--method", help="'pca' or 'tsne'."),
    output: Path = typer.Option(None, "--output", "-o", help="Save path for plot."),
    top_n: int = typer.Option(200, "--top-n", help="Number of top words to plot."),
) -> None:
    """Generate PCA or t-SNE visualization of embeddings."""
    show_banner()

    from word2vec.core.model import SGNSModel
    from word2vec.data.preprocess import Vocabulary
    from word2vec.eval.visualize import plot_pca, plot_tsne, SEMANTIC_GROUPS

    m = SGNSModel.load(model)
    v = Vocabulary.load(vocab)
    embeddings = m.get_embedding("input")

    # Use semantic groups from subspace module for coloring
    from word2vec.analysis.subspace import SEMANTIC_GROUPS as groups

    if method == "tsne":
        plot_tsne(embeddings, v, groups=groups, save_path=output, top_n=top_n)
    else:
        plot_pca(embeddings, v, groups=groups, save_path=output, top_n=top_n)


# ── Analyze subcommands ───────────────────────────────────────────────

@analyze_app.command("pmi")
def analyze_pmi(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    corpus: Path = typer.Option(..., "--corpus", "-c", help="Path to corpus for co-occurrence counts."),
    negatives: int = typer.Option(5, "--negatives", "-k", help="Negative samples used in training."),
    window: int = typer.Option(5, "--window", "-w", help="Window size used in training."),
    subset_size: int = typer.Option(2000, "--subset", help="Number of top words for PMI."),
    output: Path = typer.Option(None, "--output", "-o", help="Directory to save analysis."),
    min_count: int = typer.Option(5, "--min-count", help="Min word frequency."),
) -> None:
    """Analyze SGNS as implicit PMI matrix factorization (Levy & Goldberg)."""
    show_banner()

    from word2vec.data.preprocess import preprocess_corpus
    from word2vec.analysis.pmi_factorization import run_pmi_analysis

    # Need token_ids for co-occurrence computation
    _, token_ids = preprocess_corpus(corpus, min_count=min_count)

    run_pmi_analysis(
        model, vocab, token_ids,
        num_negatives=negatives,
        window_size=window,
        subset_size=subset_size,
        save_dir=output,
    )


@analyze_app.command("morphology")
def analyze_morphology(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    top_k: int = typer.Option(10, "--top-k", help="Rank threshold for hit evaluation."),
) -> None:
    """Analyze morphological transformation vectors in embedding space."""
    show_banner()

    from word2vec.analysis.morphology import run_morphology_analysis
    run_morphology_analysis(model, vocab, top_k=top_k)


@analyze_app.command("subspace")
def analyze_subspace(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    components: int = typer.Option(3, "--components", help="PCA components per group."),
) -> None:
    """Analyze semantic subspace structure in embeddings."""
    show_banner()

    from word2vec.analysis.subspace import run_subspace_analysis
    run_subspace_analysis(model, vocab, n_components=components)


@analyze_app.command("pos")
def analyze_pos(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    max_words: int = typer.Option(500, "--max-words", help="Number of words to analyze."),
) -> None:
    """[Experimental] POS-aware variable-dimension embedding analysis."""
    show_banner()

    from word2vec.analysis.pos_variable_dim import run_pos_variable_dim_analysis
    run_pos_variable_dim_analysis(model, vocab, max_words=max_words)


# ── Query command ──────────────────────────────────────────────────────

@app.command()
def query(
    model: Path = typer.Option(..., "--model", "-m", help="Path to model .npz file."),
    vocab: Path = typer.Option(..., "--vocab", "-v", help="Path to vocab .json file."),
    word: str = typer.Option(None, "--word", "-w", help="Word to query neighbors for."),
    analogy: str = typer.Option(None, "--analogy", "-a", help="Analogy query: 'king:queen::man:?'"),
    top_k: int = typer.Option(10, "--top-k", help="Number of results."),
) -> None:
    """Query nearest neighbors or solve analogies."""
    show_banner()

    from word2vec.core.model import SGNSModel
    from word2vec.data.preprocess import Vocabulary
    from word2vec.eval.neighbors import NearestNeighbors

    m = SGNSModel.load(model)
    v = Vocabulary.load(vocab)
    nn = NearestNeighbors(m.W_in, v)

    if word:
        nn.print_neighbors(word, k=top_k)
    elif analogy:
        # Parse "king:queen::man:?"
        parts = analogy.replace("::", ":").split(":")
        if len(parts) >= 3:
            nn.print_analogy(parts[0], parts[1], parts[2], k=top_k)
        else:
            console.print("[red]Analogy format: 'a:b::c:?'[/red]")
    else:
        # Interactive mode
        console.print("[bold]Interactive query mode[/bold] (type 'quit' to exit)")
        console.print("  Commands: '<word>' for neighbors, '<a>:<b>::<c>:?' for analogy\n")
        while True:
            try:
                query_str = console.input("[cyan]word2vec>[/cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query_str.lower() in ("quit", "exit", "q"):
                break
            if "::" in query_str:
                parts = query_str.replace("::", ":").split(":")
                if len(parts) >= 3:
                    nn.print_analogy(parts[0].strip(), parts[1].strip(), parts[2].strip(), k=top_k)
            elif query_str:
                nn.print_neighbors(query_str, k=top_k)


# ── Entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()
