"""Fail-closed Docker execution. Candidate Python is never executed on the host."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from tcc_benchmark.artifact_tasks import digest, safe_relative
from tcc_benchmark.paths import BENCHMARK_DIR, RUNS_DIR

POLICY_PATH = BENCHMARK_DIR / "configs/python_sandbox.json"
LOCK_PATH = RUNS_DIR / "python_sandbox_image.json"
WORKER_PATH = Path(__file__).with_name("sandbox_worker.py")


class SandboxError(RuntimeError):
    pass


class SandboxPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: int = Field(1, ge=1, le=1)
    image_reference: str = "python:3.13-slim"
    max_calls: int = Field(6, ge=1, le=20)
    max_turns: int = Field(8, ge=1, le=30)
    wall_seconds_per_call: int = Field(10, ge=1, le=60)
    wall_seconds_total: int = Field(30, ge=1, le=120)
    memory_mib: int = Field(512, ge=128, le=2048)
    cpus: float = Field(1, gt=0, le=2)
    pids_limit: int = Field(64, ge=16, le=128)
    output_bytes: int = Field(65536, ge=1024, le=262144)
    max_files: int = Field(20, ge=3, le=20)
    max_file_bytes: int = Field(1048576, ge=1024, le=1048576)
    max_total_bytes: int = Field(10485760, ge=1024, le=10485760)

    @classmethod
    def load(cls, path: Path = POLICY_PATH) -> SandboxPolicy:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def validate_snapshot(files: dict, policy: SandboxPolicy) -> dict[str, str]:
    if not isinstance(files, dict) or len(files) > policy.max_files:
        raise SandboxError("Invalid or excessive artifact count.")
    total = 0
    normalized: dict[str, str] = {}
    folded: set[str] = set()
    for name, encoded in files.items():
        path = safe_relative(name)
        if len(path.parts) < 2 or path.parts[0] not in {"work", "output"}:
            raise SandboxError("Artifact outside work/output.")
        if not isinstance(encoded, str) or len(encoded) > 4 * ((policy.max_file_bytes + 2) // 3):
            raise SandboxError("Encoded artifact exceeds size limit.")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise SandboxError("Invalid artifact encoding.") from exc
        total += len(content)
        key = name.casefold()
        if key in folded or len(content) > policy.max_file_bytes or total > policy.max_total_bytes:
            raise SandboxError("Ambiguous names or excessive artifact size.")
        folded.add(key)
        normalized[name] = base64.b64encode(content).decode("ascii")
    return normalized


def _bounded_process(
    command: list[str],
    payload: bytes,
    timeout: float,
    output_limit: int,
) -> tuple[int, bytes, bytes]:
    """Drain both pipes, cap retained bytes, and terminate Docker CLI on deadline/overflow."""
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    buffers = [bytearray(), bytearray()]
    overflow = threading.Event()

    def read(stream, index: int, limit: int) -> None:
        while block := stream.read(8192):
            room = max(0, limit - len(buffers[index]))
            buffers[index].extend(block[:room])
            if len(block) > room:
                overflow.set()

    def write() -> None:
        try:
            process.stdin.write(payload)
            process.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    readers = [
        threading.Thread(target=read, args=(process.stdout, 0, output_limit), daemon=True),
        threading.Thread(target=read, args=(process.stderr, 1, 65536), daemon=True),
    ]
    for thread in readers:
        thread.start()
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    deadline = time.monotonic() + timeout
    failure = None
    try:
        while process.poll() is None:
            if overflow.is_set() or time.monotonic() > deadline:
                failure = "Container output limit" if overflow.is_set() else "Container deadline"
                process.kill()
                break
            time.sleep(0.02)
        process.wait(timeout=5)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        writer.join(timeout=1)
        for thread in readers:
            thread.join(timeout=1)
    if failure or overflow.is_set():
        raise SandboxError(failure or "Container output limit")
    return process.returncode, bytes(buffers[0]), bytes(buffers[1])


class DockerBackend:
    def __init__(self, policy: SandboxPolicy, lock_path: Path = LOCK_PATH):
        self.policy = policy
        self.lock_path = lock_path
        self.executable = shutil.which("docker")
        if not self.executable:
            raise SandboxError("Docker CLI not found; no host-Python fallback is permitted.")
        self.context = self._cli(["context", "show"]).strip()
        context = json.loads(self._cli(["context", "inspect", self.context]))[0]
        # Commands use --context explicitly, which overrides DOCKER_HOST. Validate that target.
        endpoint = context["Endpoints"]["docker"]["Host"]
        if not endpoint.startswith(("npipe://", "unix://")):
            raise SandboxError("A local Docker endpoint is required.")
        self.prefix = [self.executable, "--context", self.context]
        info = json.loads(self._cli(["info", "--format", "{{json .}}"]))
        security = " ".join(info.get("SecurityOptions", []))
        if info.get("OSType") != "linux" or "seccomp" not in security or "unconfined" in security:
            raise SandboxError("A Linux Docker engine with default seccomp is required.")
        if not info.get("MemoryLimit") or not info.get("PidsLimit"):
            raise SandboxError("Docker engine does not advertise memory/PID enforcement.")
        self.engine_version = info["ServerVersion"]

    def _cli(self, args: list[str], timeout: float = 20) -> str:
        command = getattr(self, "prefix", [self.executable]) + args
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=timeout,
                shell=False,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxError("Docker unavailable or command timed out.") from exc
        if result.returncode:
            raise SandboxError(result.stderr.decode("utf-8", errors="replace")[:1500].strip())
        return result.stdout.decode("utf-8")

    def prepare(self) -> dict:
        """Explicit acquisition step; no image is ever pulled during a candidate attempt."""
        self._cli(["pull", self.policy.image_reference], timeout=300)
        info = json.loads(self._cli(["image", "inspect", self.policy.image_reference]))[0]
        self._validate_image(info)
        lock = {
            "image_id": info["Id"],
            "repo_digests": info.get("RepoDigests", []),
            "reference": self.policy.image_reference,
            "engine_version": self.engine_version,
        }
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        return lock

    @staticmethod
    def _validate_image(info: dict) -> None:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", info.get("Id", "")):
            raise SandboxError("Image must have an immutable content ID.")
        if info.get("Os") != "linux" or info.get("Config", {}).get("Volumes"):
            raise SandboxError("Image must be Linux and declare no anonymous volumes.")

    def locked_image(self, *, timeout: float = 20) -> dict:
        if not self.lock_path.exists():
            raise SandboxError("Image is not pinned locally. Run artifact prepare first.")
        lock = json.loads(self.lock_path.read_text(encoding="utf-8"))
        image_id = lock["image_id"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise SandboxError("Invalid immutable image lock.")
        info = json.loads(self._cli(["image", "inspect", image_id], timeout=timeout))[0]
        self._validate_image(info)
        if info["Id"] != image_id or lock["reference"] != self.policy.image_reference:
            raise SandboxError("Image does not match the declared lock/policy.")
        return lock

    def create_args(self, name: str, public: Path, worker: Path, image_id: str) -> list[str]:
        p = self.policy
        for path in (public, worker):
            if "," in str(path):
                raise SandboxError("Docker mount paths cannot contain commas.")
        return [
            "create",
            "--name",
            name,
            "--pull",
            "never",
            "--interactive",
            "--network",
            "none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges=true",
            "--runtime",
            "runc",
            "--pids-limit",
            str(p.pids_limit),
            "--memory",
            f"{p.memory_mib}m",
            "--memory-swap",
            f"{p.memory_mib}m",
            "--cpus",
            str(p.cpus),
            "--ulimit",
            f"cpu={p.wall_seconds_per_call}",
            "--ulimit",
            "nofile=128:128",
            "--ulimit",
            f"fsize={p.max_file_bytes}",
            "--no-healthcheck",
            "--log-driver",
            "none",
            "--workdir",
            "/work",
            "--tmpfs",
            "/work:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--tmpfs",
            "/output:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--mount",
            f"type=bind,src={public},dst=/input,readonly",
            "--mount",
            f"type=bind,src={worker},dst=/opt/tcc/worker.py,readonly",
            "--entrypoint",
            "python",
            image_id,
            "-I",
            "-B",
            "/opt/tcc/worker.py",
        ]

    def execute(
        self,
        code: str,
        public: Path,
        worker: Path,
        files: dict[str, str],
        timeout: float,
    ) -> dict:
        deadline = time.monotonic() + timeout

        def remaining() -> float:
            value = deadline - time.monotonic()
            if value <= 0:
                raise SandboxError("Container deadline exhausted during setup/execution.")
            return value

        lock = self.locked_image(timeout=remaining())
        name = "tcc-python-" + uuid.uuid4().hex
        payload = json.dumps(
            {
                "code": code,
                "files": validate_snapshot(files, self.policy),
                "limits": self.policy.model_dump(
                    include={
                        "output_bytes",
                        "max_files",
                        "max_file_bytes",
                        "max_total_bytes",
                    }
                ),
            }
        ).encode("utf-8")
        try:
            self._cli(
                self.create_args(name, public, worker, lock["image_id"]),
                timeout=remaining(),
            )
            returncode, stdout, stderr = _bounded_process(
                self.prefix + ["start", "--attach", "--interactive", name],
                payload,
                remaining(),
                16 * 1024 * 1024,
            )
            try:
                result = json.loads(stdout)
            except (ValueError, UnicodeError) as exc:
                raise SandboxError("Container did not return a valid worker envelope.") from exc
            fields = {
                "status",
                "exit_code",
                "stdout",
                "stderr",
                "output_truncated",
                "files",
                "python_version",
            }
            if not isinstance(result, dict) or set(result) != fields:
                raise SandboxError("Worker envelope must contain exactly the documented fields.")
            if not isinstance(result["status"], str) or result["status"] not in {
                "ok",
                "code_error",
                "artifact_error",
            }:
                raise SandboxError("Invalid worker status.")
            if returncode != 0 or stderr or type(result["exit_code"]) is not int:
                raise SandboxError("Worker failed outside the candidate protocol.")
            if (
                type(result["output_truncated"]) is not bool
                or not isinstance(result["python_version"], str)
                or not re.fullmatch(r"3\.13\.\d{1,4}", result["python_version"])
                or (result["status"] == "ok" and result["exit_code"] != 0)
                or (result["status"] == "code_error" and result["exit_code"] == 0)
            ):
                raise SandboxError("Invalid worker version, exit code or output flag.")
            if result["status"] == "artifact_error":
                result["files"] = {}
            else:
                result["files"] = validate_snapshot(result["files"], self.policy)
            for key in ("stdout", "stderr"):
                value = result.get(key)
                if (
                    not isinstance(value, str)
                    or len(value.encode("utf-8")) > 4 * self.policy.output_bytes
                ):
                    raise SandboxError("Worker text output exceeds the protocol limit.")
            result["image_id"] = lock["image_id"]
        finally:
            # Names are generated here, not supplied by the candidate; remove kills all descendants.
            try:
                # Cleanup always runs, even after the execution deadline; failure is fatal.
                self._cli(["rm", "--force", name], timeout=10)
            except SandboxError:
                # Failure to establish cleanup is a failed attempt, not a successful result.
                raise SandboxError(f"Could not confirm cleanup of container {name}.") from None
        remaining()  # Successful setup, execution and cleanup must all fit the call budget.
        return result


class PythonSession:
    """Persist only approved bytes, with a fresh container/interpreter on every call."""

    def __init__(self, public_files: dict[str, bytes], policy: SandboxPolicy, backend=None):
        self.policy = policy
        self.backend = backend if backend is not None else DockerBackend(policy)
        self.directory = tempfile.TemporaryDirectory(prefix="tcc-python-")
        self.root = Path(self.directory.name)
        self.public = self.root / "input"
        self.public.mkdir()
        for name, content in public_files.items():
            if len(safe_relative(name).parts) != 1:
                raise ValueError("Only explicit public files are accepted.")
            (self.public / name).write_bytes(content)
        self.worker = self.root / "worker.py"
        self.worker.write_bytes(WORKER_PATH.read_bytes())
        self.worker_sha256 = digest(self.worker.read_bytes())
        self.files: dict[str, str] = {}
        self.calls = 0
        self.wall_seconds = 0.0

    def run(self, code: str) -> dict:
        if not isinstance(code, str) or not code.strip() or len(code.encode("utf-8")) > 65536:
            raise SandboxError("Python code must have 1..65536 UTF-8 bytes.")
        remaining = self.policy.wall_seconds_total - self.wall_seconds
        if self.calls >= self.policy.max_calls or remaining <= 0:
            raise SandboxError("Python tool budget exhausted.")
        self.calls += 1
        started = time.monotonic()
        try:
            result = self.backend.execute(
                code,
                self.public,
                self.worker,
                self.files,
                min(remaining, self.policy.wall_seconds_per_call),
            )
            if result["status"] != "artifact_error":
                self.files = validate_snapshot(result["files"], self.policy)
            return result
        finally:
            # Host wall time includes setup and cleanup, conservatively reducing the next-call budget.
            self.wall_seconds += time.monotonic() - started

    def close(self) -> None:
        self.directory.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.close()
