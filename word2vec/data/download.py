"""
Corpus download utilities.

Downloads the text8 corpus (a cleaned Wikipedia dump commonly used for
word embedding benchmarks) and caches it locally.

Reference:
    http://mattmahoney.net/dc/textdata.html
"""

import os
import zipfile
from pathlib import Path

import requests
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    DownloadColumn,
    TransferSpeedColumn,
    TimeRemainingColumn,
)
from rich.console import Console

console = Console()

# ── Default corpus URLs ────────────────────────────────────────────────
TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
DEFAULT_DATA_DIR = Path.home() / ".word2vec" / "data"


def download_file(url: str, dest: Path) -> Path:
    """Download a file with a Rich progress bar.

    Args:
        url:  Remote URL to fetch.
        dest: Local file path to save to.

    Returns:
        The destination path.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))

    with Progress(
        SpinnerColumn(),
        "[progress.description]{task.description}",
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Downloading {dest.name}", total=total)
        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                progress.advance(task, len(chunk))

    return dest


def download_text8(data_dir: Path | None = None, force: bool = False) -> Path:
    """Download and extract the text8 corpus.

    The text8 file is a single line of ~100 MB of cleaned English Wikipedia
    text (lowercased, punctuation removed, numbers spelled out).

    Args:
        data_dir: Directory to store the corpus. Defaults to ~/.word2vec/data/.
        force:    Re-download even if the file already exists.

    Returns:
        Path to the extracted text8 file.
    """
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    text8_path = data_dir / "text8"

    if text8_path.exists() and not force:
        console.print(f"[green]✓[/green] text8 already cached at {text8_path}")
        return text8_path

    # Download zip
    zip_path = data_dir / "text8.zip"
    console.print(f"[bold blue]Downloading text8 corpus…[/bold blue]")
    download_file(TEXT8_URL, zip_path)

    # Extract
    console.print("[bold blue]Extracting…[/bold blue]")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    # Clean up zip
    zip_path.unlink()

    size_mb = text8_path.stat().st_size / (1024 * 1024)
    console.print(
        f"[green]✓[/green] text8 ready: {text8_path} ({size_mb:.1f} MB)"
    )
    return text8_path


def download_eval_datasets(data_dir: Path | None = None) -> dict[str, Path]:
    """Download standard evaluation datasets.

    Downloads:
        - wordsim353: Word similarity benchmark
        - Google analogy dataset

    Returns:
        Dict mapping dataset name → local path.
    """
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    eval_dir = data_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    datasets: dict[str, str] = {
        "wordsim353": (
            "https://raw.githubusercontent.com/nicholas-leonard/word2vec/master/"
            "questions-words.txt"
        ),
        "google_analogies": (
            "https://raw.githubusercontent.com/nicholas-leonard/word2vec/master/"
            "questions-words.txt"
        ),
    }

    paths: dict[str, Path] = {}
    for name, url in datasets.items():
        dest = eval_dir / f"{name}.txt"
        if dest.exists():
            console.print(f"[green]✓[/green] {name} already cached")
        else:
            download_file(url, dest)
        paths[name] = dest

    return paths
