"""Separate development artifact tasks from the historical question datasets."""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tcc_benchmark.paths import BENCHMARK_DIR


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or any(c in value for c in "\\:\0"):
        raise ValueError("Invalid relative file name.")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("Invalid relative file name.")
    return path


def regular_bytes(path: Path, limit: int) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Only regular, unlinked files are accepted: {path.name}")
    with path.open("rb") as stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError(f"File exceeds input limit: {path.name}")
    return content


@dataclass(frozen=True)
class ArtifactTask:
    metadata: dict
    public_files: dict[str, bytes]
    metadata_sha256: str

    @property
    def task_id(self) -> str:
        return self.metadata["task_id"]

    @property
    def hashes(self) -> dict[str, str]:
        return {name: digest(content) for name, content in sorted(self.public_files.items())}


def load_artifact_task(task_id: str, *, allow_draft: bool = False) -> ArtifactTask:
    """Read only public inputs; never open the reference answer or rubric here."""
    if len(safe_relative(task_id).parts) != 1:
        raise ValueError("Use a task directory name, not an arbitrary path.")
    root = BENCHMARK_DIR / "tasks" / task_id
    if root.is_symlink() or root.resolve().parent != (BENCHMARK_DIR / "tasks").resolve():
        raise ValueError("Task must belong to benchmark/tasks.")
    content = regular_bytes(root / "task.json", 65536)
    metadata = json.loads(content)
    if metadata["split"] != "development":
        raise ValueError("This harness accepts development tasks only; holdout is protected.")
    if metadata["status"] != "draft" or metadata.get("human_approved") is not False:
        raise ValueError("Only explicitly unapproved development drafts are supported here.")
    if not allow_draft:
        raise ValueError("Draft execution requires explicit --allow-draft.")
    if metadata["public_dir"] != "public" or metadata["protocol"] != "public/protocol.txt":
        raise ValueError("Unexpected public-input layout.")
    required = metadata["required_artifacts"]
    if required != ["solution.py", "results.json", "memo.md"]:
        raise ValueError("Unsupported artifact contract.")
    public = root / "public"
    if public.is_symlink() or not public.is_dir() or public.resolve() != root.resolve() / "public":
        raise ValueError("Public input directory must be local and regular.")
    # An explicit allowlist prevents accidentally publishing a private answer in a directory scan.
    names = {p.name for p in public.iterdir()}
    if names != {"case.json", "protocol.txt"}:
        raise ValueError("Public input must contain exactly case.json and protocol.txt.")
    files = {name: regular_bytes(public / name, 5 * 1024 * 1024) for name in sorted(names)}
    json.loads(files["case.json"])
    files["protocol.txt"].decode("utf-8")
    return ArtifactTask(metadata, files, digest(content))
