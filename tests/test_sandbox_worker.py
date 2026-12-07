"""Host-safe tests: filesystem/codec helpers only, never candidate execution."""

from __future__ import annotations

import base64
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tcc_benchmark import sandbox_worker as worker


@pytest.fixture(autouse=True)
def forbid_candidate_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("host tests must never start a candidate process")

    monkeypatch.setattr(worker, "_execute_code", forbidden)
    monkeypatch.setattr(worker.subprocess, "Popen", forbidden)


@pytest.fixture
def limits() -> worker.Limits:
    return worker.Limits(output_bytes=128)


@pytest.mark.parametrize(
    "name",
    ["work/a.py", "output/a/b.csv", "work/.hidden", "output/a b", "work/a\u00e7\u00e3o"],
)
def test_valid_paths(name: str) -> None:
    assert worker.validate_path(name) == tuple(name.split("/"))


@pytest.mark.parametrize(
    "name",
    [
        None,
        1,
        "",
        "/work/a",
        "//work/a",
        "work",
        "output/",
        "input/a",
        "other/a",
        "work//a",
        "work/./a",
        "work/../a",
        "work/a/../b",
        "output/a/.",
        "work/a/",
        "work\\a",
        "work/a\\b",
        "C:/a",
        "work/a:b",
        "work/a\0b",
        "work/\ud800",
    ],
)
def test_reject_invalid_paths(name) -> None:
    with pytest.raises(worker.ArtifactError):
        worker.validate_path(name)


def test_parse_limits_requires_documented_fields(limits: worker.Limits) -> None:
    values = dict(vars(limits))
    assert worker.parse_limits(values) == limits
    for invalid in (None, [], {}, values | {"extra": 1}, {"output_bytes": 1}):
        with pytest.raises(worker.ArtifactError):
            worker.parse_limits(invalid)


@pytest.mark.parametrize("name", list(worker.Limits.__dataclass_fields__))
@pytest.mark.parametrize("value", [-1, True, 1.5, "1", None])
def test_reject_non_integer_or_negative_limits(limits, name, value) -> None:
    with pytest.raises(worker.ArtifactError):
        replace(limits, **{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_files", 21),
        ("max_file_bytes", 1024 * 1024 + 1),
        ("max_total_bytes", 10 * 1024 * 1024 + 1),
    ],
)
def test_artifact_ceilings_cannot_be_raised(limits, name, value) -> None:
    with pytest.raises(worker.ArtifactError, match="ceiling"):
        replace(limits, **{name: value})


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_decode_snapshot_is_binary_lossless(limits) -> None:
    files = {"work/a": encoded(bytes(range(256))), "output/empty": ""}
    assert worker.decode_files(files, limits) == {"work/a": bytes(range(256)), "output/empty": b""}


@pytest.mark.parametrize("value", [None, [], "", {"input/a": ""}, {1: ""}])
def test_decode_rejects_invalid_mappings(value, limits) -> None:
    with pytest.raises(worker.ArtifactError):
        worker.decode_files(value, limits)


@pytest.mark.parametrize("value", [None, 1, b"YQ==", "!!!!", "YQ", "YQ==\n", "\u00e9", "YQ==AAAA"])
def test_decode_rejects_invalid_base64(value, limits) -> None:
    with pytest.raises(worker.ArtifactError):
        worker.decode_files({"work/a": value}, limits)


@pytest.mark.parametrize("reverse", [False, True])
def test_decode_rejects_file_parent_conflicts(limits, reverse) -> None:
    files = {"work/a": "", "work/a/b": ""}
    if reverse:
        files = dict(reversed(list(files.items())))
    with pytest.raises(worker.ArtifactError, match="parent"):
        worker.decode_files(files, limits)


def test_decode_enforces_count_individual_and_aggregate_limits(limits) -> None:
    with pytest.raises(worker.ArtifactError):
        worker.decode_files({"work/a": "", "output/b": ""}, replace(limits, max_files=1))
    with pytest.raises(worker.ArtifactError):
        worker.decode_files({"work/a": encoded(b"abc")}, replace(limits, max_file_bytes=2))
    with pytest.raises(worker.ArtifactError):
        worker.decode_files(
            {"work/a": encoded(b"ab"), "output/b": encoded(b"cd")},
            replace(limits, max_total_bytes=3),
        )


def test_decode_accepts_exact_boundaries_and_zero_limits(limits) -> None:
    small = replace(limits, max_files=2, max_file_bytes=2, max_total_bytes=4)
    files = {"work/a": encoded(b"ab"), "output/b": encoded(b"cd")}
    assert worker.decode_files(files, small) == {"work/a": b"ab", "output/b": b"cd"}
    zero = worker.Limits(0, 0, 0, 0)
    assert worker.decode_files({}, zero) == {}
    with pytest.raises(worker.ArtifactError):
        worker.decode_files({"work/a": ""}, zero)


def test_decode_bounds_size_before_base64_allocation(monkeypatch, limits) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("oversized base64 must be rejected before decoding")

    monkeypatch.setattr(worker.base64, "b64decode", forbidden)
    with pytest.raises(worker.ArtifactError):
        worker.decode_files({"work/a": "A" * 100}, replace(limits, max_file_bytes=1))


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    paths = {name: tmp_path / name for name in ("work", "output")}
    for path in paths.values():
        path.mkdir()
    facade = SimpleNamespace(**vars(os))
    if os.name == "nt":
        # Emulate only POSIX directory descriptors, not candidate execution. The
        # same collector reads real test-file descriptors on Windows and Linux.
        handles: dict[int, Path] = {}
        facade.O_DIRECTORY = 1 << 28
        facade.O_NOFOLLOW = 1 << 29
        facade.O_NONBLOCK = 0

        def resolve(path, dir_fd=None):
            return handles[dir_fd] / path if dir_fd is not None else Path(path)

        def open_path(path, flags, mode=0o777, *, dir_fd=None):
            target = resolve(path, dir_fd)
            if flags & facade.O_DIRECTORY:
                fd = -len(handles) - 10
                while fd in handles:
                    fd -= 1
                handles[fd] = target
                return fd
            return os.open(target, (flags & ~facade.O_NOFOLLOW) | os.O_BINARY, mode)

        def close(fd):
            if fd in handles:
                del handles[fd]
            else:
                os.close(fd)

        facade.open = open_path
        facade.close = close
        facade.stat = lambda path, *, dir_fd=None, follow_symlinks=True: os.stat(
            resolve(path, dir_fd), follow_symlinks=follow_symlinks
        )
        facade.fstat = lambda fd: os.stat(handles[fd]) if fd in handles else os.fstat(fd)
        facade.scandir = lambda fd: os.scandir(handles[fd])
        facade.mkdir = lambda path, mode=0o777, *, dir_fd=None: os.mkdir(
            resolve(path, dir_fd), mode
        )
    monkeypatch.setattr(worker, "os", facade)
    return paths


def test_collects_complete_binary_snapshot_only_from_artifact_roots(
    roots, limits, tmp_path
) -> None:
    (roots["work"] / "nested").mkdir()
    (roots["work"] / "nested" / "a").write_bytes(bytes(range(256)))
    (roots["output"] / "empty").write_bytes(b"")
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "public").write_bytes(b"not a persisted artifact")
    snapshot = worker.collect_snapshot(limits, roots)
    assert worker.decode_files(snapshot, limits) == {
        "work/nested/a": bytes(range(256)),
        "output/empty": b"",
    }


def test_collect_requires_both_roots(roots, limits) -> None:
    with pytest.raises(worker.ArtifactError):
        worker.collect_snapshot(limits, {"work": roots["work"]})
    roots["output"].rmdir()
    with pytest.raises(worker.ArtifactError):
        worker.collect_snapshot(limits, roots)


def test_snapshot_restore_roundtrip_without_running_code(roots, limits, monkeypatch) -> None:
    monkeypatch.setattr(worker, "ROOTS", roots)
    files = {"work/nested/a": encoded(bytes(range(256))), "output/nested/empty": ""}
    worker._restore_files(worker.decode_files(files, limits))
    assert worker.collect_snapshot(limits, roots) == files


def test_restore_does_not_overwrite_existing_files(roots, limits, monkeypatch) -> None:
    monkeypatch.setattr(worker, "ROOTS", roots)
    path = roots["work"] / "existing"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        worker._restore_files(worker.decode_files({"work/existing": encoded(b"new")}, limits))
    assert path.read_bytes() == b"original"


def test_collect_exact_boundaries_and_overflow(roots, limits) -> None:
    (roots["work"] / "a").write_bytes(b"ab")
    (roots["output"] / "b").write_bytes(b"cd")
    small = replace(limits, max_files=2, max_file_bytes=2, max_total_bytes=4)
    assert len(worker.collect_snapshot(small, roots)) == 2
    for reduced in (
        replace(small, max_files=1),
        replace(small, max_file_bytes=1),
        replace(small, max_total_bytes=3),
    ):
        with pytest.raises(worker.ArtifactError):
            worker.collect_snapshot(reduced, roots)


def test_collect_counts_empty_files(roots, limits) -> None:
    for index in range(21):
        (roots["work"] / str(index)).touch()
    with pytest.raises(worker.ArtifactError, match="too many"):
        worker.collect_snapshot(limits, roots)


def test_collect_zero_byte_budget_accepts_only_empty_files(roots, limits) -> None:
    path = roots["output"] / "empty"
    path.touch()
    zero = replace(limits, max_file_bytes=0, max_total_bytes=0)
    assert worker.collect_snapshot(zero, roots) == {"output/empty": ""}
    path.write_bytes(b"a")
    with pytest.raises(worker.ArtifactError):
        worker.collect_snapshot(zero, roots)


def test_collect_rejects_hardlinks_including_links_outside_roots(roots, limits, tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    os.link(outside, roots["work"] / "link")
    with pytest.raises(worker.ArtifactError, match="hardlink"):
        worker.collect_snapshot(limits, roots)


@pytest.mark.parametrize("directory", [False, True])
def test_collect_rejects_symlinks(roots, limits, tmp_path, directory) -> None:
    target = tmp_path / "outside"
    target.mkdir() if directory else target.write_bytes(b"secret")
    try:
        (roots["output"] / "link").symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"host cannot create symlink: {exc}")
    with pytest.raises(worker.ArtifactError):
        worker.collect_snapshot(limits, roots)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="host has no FIFO support")
def test_collect_rejects_fifo_without_opening_it(roots, limits) -> None:
    os.mkfifo(roots["work"] / "fifo")
    with pytest.raises(worker.ArtifactError, match="regular"):
        worker.collect_snapshot(limits, roots)


@pytest.mark.parametrize(
    "mode", [stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFLNK]
)
def test_reject_nonregular_metadata(mode) -> None:
    with pytest.raises(worker.ArtifactError, match="regular"):
        worker._check_regular(SimpleNamespace(st_mode=mode | 0o600, st_nlink=1))


@pytest.mark.parametrize("mode", [stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFLNK])
def test_collect_rejects_special_entries_before_opening_them(
    roots, limits, monkeypatch, mode
) -> None:
    (roots["work"] / "invalid").touch()
    original_stat = worker.os.stat
    original_open = worker.os.open

    def metadata(path, **kwargs):
        if path == "invalid":
            return SimpleNamespace(st_mode=mode | 0o600, st_nlink=1)
        return original_stat(path, **kwargs)

    def guarded_open(path, *args, **kwargs):
        if path == "invalid":
            pytest.fail("special files must never be opened")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(worker.os, "stat", metadata)
    monkeypatch.setattr(worker.os, "open", guarded_open)
    with pytest.raises(worker.ArtifactError, match="regular"):
        worker.collect_snapshot(limits, roots)


@pytest.mark.parametrize("name", ["a:b", "a\\b"])
def test_collect_rejects_non_protocol_names(roots, limits, name) -> None:
    if os.name == "nt":
        # Windows cannot create these POSIX names; inject a directory entry.
        worker.os.scandir = lambda fd: _Entries([SimpleNamespace(name=name)])
    else:
        (roots["work"] / name).touch()
    with pytest.raises(worker.ArtifactError, match="path"):
        worker.collect_snapshot(limits, roots)


class _Entries:
    def __init__(self, entries):
        self.entries = entries

    def __enter__(self):
        return iter(self.entries)

    def __exit__(self, *args):
        return False


def test_reading_is_bounded_even_when_file_grows(roots, limits, monkeypatch) -> None:
    (roots["work"] / "a").write_bytes(b"a")
    sizes = []

    def growing_read(fd, size):
        sizes.append(size)
        return b"a" * size

    monkeypatch.setattr(worker.os, "read", growing_read)
    with pytest.raises(worker.ArtifactError, match="budget"):
        worker.collect_snapshot(replace(limits, max_file_bytes=3), roots)
    assert sum(sizes) == 4


@pytest.mark.parametrize(
    ("field", "change_on_call"),
    [
        ("st_ino", 1),
        ("st_nlink", 1),
        ("st_nlink", 2),
        ("st_size", 2),
        ("st_mtime_ns", 2),
        ("st_ctime_ns", 2),
    ],
)
def test_collect_rejects_replacement_links_and_mutations(
    roots, limits, monkeypatch, field, change_on_call
) -> None:
    (roots["work"] / "a").write_bytes(b"abc")
    original = worker.os.fstat
    calls = 0

    def changed(fd):
        nonlocal calls
        metadata = original(fd)
        if not stat.S_ISREG(metadata.st_mode):
            return metadata
        calls += 1
        if calls != change_on_call:
            return metadata
        values = {
            name: getattr(metadata, name)
            for name in (
                "st_dev",
                "st_ino",
                "st_mode",
                "st_nlink",
                "st_size",
                "st_mtime_ns",
                "st_ctime_ns",
            )
        }
        values[field] += 1
        return SimpleNamespace(**values)

    monkeypatch.setattr(worker.os, "fstat", changed)
    with pytest.raises(worker.ArtifactError):
        worker.collect_snapshot(limits, roots)


def test_failed_collection_never_returns_partial_artifacts(roots, limits, monkeypatch) -> None:
    (roots["work"] / "valid").write_bytes(b"valid")
    (roots["output"] / "unreadable").write_bytes(b"invalid")
    read = worker._read_regular_file
    seen = []

    def fail_second(directory_fd, name, metadata, budget):
        seen.append(name)
        if name == "unreadable":
            raise PermissionError("denied")
        return read(directory_fd, name, metadata, budget)

    monkeypatch.setattr(worker, "_read_regular_file", fail_second)
    with pytest.raises(worker.ArtifactError, match="denied"):
        worker.collect_snapshot(limits, roots)
    assert seen == ["valid", "unreadable"]


def test_output_budget_is_combined_and_continues_accepting_drained_chunks() -> None:
    capture = worker._CapturedOutput(5)
    capture.add("stdout", b"abc")
    capture.add("stderr", b"def")
    for _ in range(100):
        capture.add("stdout", b"x" * 65536)
        capture.add("stderr", b"y" * 65536)
    assert capture.stdout == b"abc"
    assert capture.stderr == b"de"
    assert capture.remaining == 0
    assert capture.truncated is True


def test_output_exact_budget_zero_budget_and_invalid_utf8() -> None:
    capture = worker._CapturedOutput(2)
    capture.add("stdout", b"\xff\xc3")
    capture.add("stderr", b"")
    response = worker._response("ok", 0, capture, {})
    assert response["stdout"] == "\ufffd\ufffd"
    assert response["output_truncated"] is False
    assert set(response) == {
        "status",
        "exit_code",
        "stdout",
        "stderr",
        "output_truncated",
        "files",
        "python_version",
    }
    zero = worker._CapturedOutput(0)
    zero.add("stderr", b"x")
    assert zero.stderr == b""
    assert zero.truncated is True
