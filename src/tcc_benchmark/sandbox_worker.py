"""One-shot worker for Linux Docker containers, not a host-side sandbox.

The host owns isolation, resource budgets, read-only /input and the wall timeout
(including killing descendants). This internal protocol and all returned bytes
are untrusted; neither the supervisor nor its JSON is a security boundary.
Only regular-file bytes in /work and /output survive via the host's next request.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import platform
import selectors
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOTS = {"work": Path("/work"), "output": Path("/output")}
MAX_FILES = 20
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 10 * MAX_FILE_BYTES
READ_BYTES = 64 * 1024


class ArtifactError(ValueError):
    """Invalid request, restored file or collected snapshot."""


@dataclass(frozen=True)
class Limits:
    output_bytes: int
    max_files: int = MAX_FILES
    max_file_bytes: int = MAX_FILE_BYTES
    max_total_bytes: int = MAX_TOTAL_BYTES

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ArtifactError(f"{name} must be a nonnegative integer")
        for name, ceiling in (
            ("max_files", MAX_FILES),
            ("max_file_bytes", MAX_FILE_BYTES),
            ("max_total_bytes", MAX_TOTAL_BYTES),
        ):
            if getattr(self, name) > ceiling:
                raise ArtifactError(f"{name} exceeds worker ceiling {ceiling}")


def parse_limits(value: Any) -> Limits:
    if not isinstance(value, dict) or set(value) != set(Limits.__dataclass_fields__):
        raise ArtifactError("limits must contain exactly the four documented budgets")
    return Limits(**value)


def validate_path(value: Any) -> tuple[str, ...]:
    """Validate before normalization so aliases and traversal cannot disappear."""
    if not isinstance(value, str) or any(char in value for char in ("\\", ":", "\0")):
        raise ArtifactError("invalid artifact path")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise ArtifactError("artifact path is not UTF-8") from exc
    parts = tuple(value.split("/"))
    if len(parts) < 2 or parts[0] not in ROOTS or any(part in ("", ".", "..") for part in parts):
        raise ArtifactError("artifact path must be work/<rel> or output/<rel>")
    return parts


def decode_files(value: Any, limits: Limits) -> dict[str, bytes]:
    """Validate the entire incoming snapshot before touching the filesystem."""
    if not isinstance(value, dict) or len(value) > limits.max_files:
        raise ArtifactError("invalid files mapping or too many files")
    result: dict[str, bytes] = {}
    total = 0
    for name, encoded in value.items():
        parts = validate_path(name)
        if any("/".join(parts[:end]) in value for end in range(2, len(parts))):
            raise ArtifactError("a file cannot also be a parent directory")
        budget = min(limits.max_file_bytes, limits.max_total_bytes - total)
        if not isinstance(encoded, str) or len(encoded) > 4 * ((budget + 2) // 3):
            raise ArtifactError("invalid base64 or file byte budget exceeded")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ArtifactError("invalid base64 file contents") from exc
        if len(data) > budget:
            raise ArtifactError("file or total byte budget exceeded")
        total += len(data)
        result[name] = data
    return result


def _identity(metadata: os.stat_result) -> tuple[int, int]:
    return metadata.st_dev, metadata.st_ino


def _open_directory(path: str | Path, parent_fd: int | None = None) -> int:
    expected = os.stat(path, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(expected.st_mode):
        raise ArtifactError("artifact directory is not a real directory")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        actual = os.fstat(fd)
        if not stat.S_ISDIR(actual.st_mode) or _identity(actual) != _identity(expected):
            raise ArtifactError("artifact directory changed during collection")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _restore_files(files: dict[str, bytes]) -> None:
    for name, data in files.items():
        root, *parts = validate_path(name)
        directory_fd = _open_directory(ROOTS[root])
        try:
            for part in parts[:-1]:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=directory_fd)
                except FileExistsError:
                    pass
                child_fd = _open_directory(part, directory_fd)
                os.close(directory_fd)
                directory_fd = child_fd
            fd = os.open(
                parts[-1],
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
            with os.fdopen(fd, "wb") as target:
                target.write(data)
        finally:
            os.close(directory_fd)


def _check_regular(metadata: os.stat_result) -> None:
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise ArtifactError("artifacts must be regular files with exactly one hardlink")


def _read_regular_file(
    directory_fd: int, name: str, expected: os.stat_result, budget: int
) -> bytes:
    _check_regular(expected)
    if expected.st_size > budget:
        raise ArtifactError("file or total byte budget exceeded")
    # NONBLOCK prevents a raced-in FIFO from blocking before fstat rejects it.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    try:
        before = os.fstat(fd)
        _check_regular(before)
        if _identity(before) != _identity(expected) or before.st_size > budget:
            raise ArtifactError("artifact changed or exceeds its byte budget")
        data = bytearray()
        while len(data) <= budget:
            chunk = os.read(fd, min(READ_BYTES, budget + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        after = os.fstat(fd)
        _check_regular(after)
        if len(data) > budget:
            raise ArtifactError("file or total byte budget exceeded")
        if (
            _identity(after) != _identity(before)
            or after.st_size != len(data)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
        ):
            raise ArtifactError("artifact changed while being read")
        return bytes(data)
    finally:
        os.close(fd)


def collect_snapshot(limits: Limits, roots: dict[str, Path] | None = None) -> dict[str, str]:
    """Return a complete snapshot or raise; never return partially collected files.

    Descriptor-relative traversal is Linux-only. Test roots are supplied by the
    caller, never by the request; /input is deliberately absent.
    """
    roots = ROOTS if roots is None else roots
    if set(roots) != set(ROOTS):
        raise ArtifactError("both artifact roots are required")
    files: dict[str, str] = {}
    total = 0

    def visit(directory_fd: int, prefix: str) -> None:
        nonlocal total
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                name = f"{prefix}/{entry.name}"
                validate_path(name)
                metadata = os.stat(entry.name, dir_fd=directory_fd, follow_symlinks=False)
                if stat.S_ISDIR(metadata.st_mode):
                    child_fd = _open_directory(entry.name, directory_fd)
                    try:
                        visit(child_fd, name)
                    finally:
                        os.close(child_fd)
                else:
                    _check_regular(metadata)
                    if len(files) >= limits.max_files:
                        raise ArtifactError("too many artifact files")
                    budget = min(limits.max_file_bytes, limits.max_total_bytes - total)
                    data = _read_regular_file(directory_fd, entry.name, metadata, budget)
                    total += len(data)
                    files[name] = base64.b64encode(data).decode("ascii")

    try:
        for root, path in roots.items():
            fd = _open_directory(path)
            try:
                visit(fd, root)
            finally:
                os.close(fd)
    except (OSError, ValueError, RecursionError) as exc:
        raise ArtifactError(f"snapshot rejected: {exc}") from exc
    return files


class _CapturedOutput:
    """A combined raw-byte budget for both streams; excess is still drained."""

    def __init__(self, budget: int) -> None:
        self.remaining = budget
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.truncated = False

    def add(self, stream: str, chunk: bytes) -> None:
        kept = min(self.remaining, len(chunk))
        getattr(self, stream).extend(chunk[:kept])
        self.remaining -= kept
        self.truncated |= kept < len(chunk)


def _execute_code(code: str, captured: _CapturedOutput) -> int:
    # This must only run in the disposable container. No credentials are inherited.
    with subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", code],
        cwd="/work",
        env={
            "PATH": os.defpath,
            "HOME": "/work",
            "TMPDIR": "/tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        close_fds=True,
    ) as process:
        with selectors.DefaultSelector() as selector:
            for stream in ("stdout", "stderr"):
                pipe = getattr(process, stream)
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, stream)
            while selector.get_map():
                for key, _ in selector.select():
                    try:
                        chunk = os.read(key.fd, READ_BYTES)
                    except BlockingIOError:
                        continue
                    if chunk:
                        captured.add(key.data, chunk)
                    else:
                        selector.unregister(key.fileobj)
        return process.wait()


def _response(
    status: str, exit_code: int, captured: _CapturedOutput, files: dict[str, str]
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "stdout": captured.stdout.decode("utf-8", errors="replace"),
        "stderr": captured.stderr.decode("utf-8", errors="replace"),
        "output_truncated": captured.truncated,
        "files": files,
        "python_version": platform.python_version(),
    }


def _run_request(request: Any) -> dict[str, Any]:
    captured = _CapturedOutput(8192)
    exit_code = -1  # No candidate process was started.
    try:
        if not isinstance(request, dict) or set(request) != {"code", "files", "limits"}:
            raise ArtifactError("request must contain code, files and limits")
        limits = parse_limits(request["limits"])
        captured = _CapturedOutput(limits.output_bytes)
        code = request["code"]
        if not isinstance(code, str) or "\0" in code:
            raise ArtifactError("code must be a string without NUL")
        code.encode("utf-8")
        _restore_files(decode_files(request["files"], limits))
    except (OSError, ValueError, UnicodeError) as exc:
        captured.add("stderr", f"[worker] {exc}".encode("utf-8", errors="replace"))
        return _response("artifact_error", exit_code, captured, {})

    try:
        exit_code = _execute_code(code, captured)
    except OSError as exc:
        captured.add("stderr", f"[worker] could not start Python: {exc}".encode())
    try:
        files = collect_snapshot(limits)
    except ArtifactError as exc:
        captured.add("stderr", f"\n[worker] {exc}".encode("utf-8", errors="replace"))
        return _response("artifact_error", exit_code, captured, {})
    return _response("ok" if exit_code == 0 else "code_error", exit_code, captured, files)


def main() -> None:
    try:
        if sys.platform != "linux":
            raise ArtifactError("worker requires a disposable Linux Docker container")
        request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        response = _run_request(request)
    except Exception as exc:  # noqa: BLE001 - preserve the single JSON error envelope
        captured = _CapturedOutput(8192)
        captured.add("stderr", f"[worker] {exc}".encode("utf-8", errors="replace"))
        response = _response("artifact_error", -1, captured, {})
    sys.stdout.buffer.write((json.dumps(response, ensure_ascii=True) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
