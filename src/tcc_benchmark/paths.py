from __future__ import annotations

from pathlib import Path


def find_repository_root(start: Path | None = None) -> Path:
    """Find the repository root without relying on the current working directory."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "data").exists():
            return candidate
    raise RuntimeError("Repository root not found.")


ROOT = find_repository_root()
BENCHMARK_DIR = ROOT / "benchmark"
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
RUNS_DIR = DATA_DIR / "runs"
