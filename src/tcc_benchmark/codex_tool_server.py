"""Private, trusted MCP bridge; candidate Python runs only through Docker.

Start with ``python -m tcc_benchmark.codex_tool_server --workspace <PUBLIC>
--audit-dir <PRIVATE>``. Omitting audit-dir retains the legacy workspace audit
location for compatibility; production must supply a separate private directory.
The orchestrator must disable native shell, files/images, apps, web and agents.
Its temporary workspace is not the candidate's filesystem. Only the explicit
public file bytes reach PythonSession; neither this module nor the repository's
PYTHONPATH is mounted in the container. No host-file reader is exposed by MCP.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from tcc_benchmark.python_sandbox import (
    DockerBackend,
    PythonSession,
    SandboxError,
    SandboxPolicy,
    validate_snapshot,
)

PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
MAX_REQUEST_BYTES = 100_000
MAX_CODE_BYTES = 65_536
MAX_CONFIG_BYTES = 16 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_JOURNAL_BYTES = 65_536
PUBLIC_FIELDS = {"files", "python_enabled", "required_artifacts", "sandbox_policy"}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number.")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number.")
    return number


def _parse_json(data: bytes) -> object:
    result = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )
    pending = [(result, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON exceeds the nesting limit.")
        if isinstance(value, dict):
            pending.extend((child, depth + 1) for child in value.values())
        elif isinstance(value, list):
            pending.extend((child, depth + 1) for child in value)
    return result


def _filename(name: object) -> str:
    # Public names are copied by PythonSession, so also exclude Windows aliases.
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", name)
        or name.endswith(".")
        or name.split(".")[0].upper()
        in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(10)),
            *(f"LPT{i}" for i in range(10)),
        }
    ):
        raise ValueError("Only plain, portable filenames are accepted.")
    return name


def _decode_files(files: object, policy: SandboxPolicy) -> dict[str, bytes]:
    if not isinstance(files, dict):
        raise TypeError("files must be an object.")
    for name in files:
        _filename(name)
    snapshot = validate_snapshot({f"output/{name}": data for name, data in files.items()}, policy)
    return {name.removeprefix("output/"): base64.b64decode(data) for name, data in snapshot.items()}


def _metadata(files: dict[str, str]) -> list[dict]:
    result = []
    for name, encoded in sorted(files.items()):
        data = base64.b64decode(encoded, validate=True)
        result.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
    return result


def _write_private_json(path: Path, value: object) -> None:
    temporary = None
    try:
        # Replace the fixed private filename atomically, never following its symlink.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.stem}-", delete=False
        ) as target:
            temporary = Path(target.name)
            target.write(_json(value) + "\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class TrackedDockerBackend(DockerBackend):
    """Write-ahead cleanup journal, independent of MCP/session finally blocks.

    containers.json is private orchestration state with exactly this shape:
    {"context": "desktop-linux", "containers": ["tcc-python-<32 hex>"]}.
    Entries include prospective creates and already-removed containers. The
    parent must remove/confirm every entry after the MCP has stopped; this
    backend never deletes entries or claims that cleanup has been confirmed.
    """

    def __init__(self, policy: SandboxPolicy, audit_dir: Path):
        self.journal_path = audit_dir / "containers.json"
        super().__init__(policy)

    @staticmethod
    def _valid_context(context: object) -> bool:
        return (
            isinstance(context, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", context) is not None
        )

    @staticmethod
    def _valid_name(name: object) -> bool:
        return isinstance(name, str) and re.fullmatch(r"tcc-python-[0-9a-f]{32}", name) is not None

    def create_args(self, name: str, public: Path, worker: Path, image_id: str) -> list[str]:
        args = super().create_args(name, public, worker, image_id)
        if not self._valid_context(self.context) or not self._valid_name(name):
            raise SandboxError("Invalid container cleanup identity.")
        try:
            try:
                info = self.journal_path.lstat()
            except FileNotFoundError:
                journal = {"context": self.context, "containers": []}
            else:
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise SandboxError("Container journal must be a regular, unlinked file.")
                with self.journal_path.open("rb") as source:
                    actual = os.fstat(source.fileno())
                    if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                        raise SandboxError("Container journal changed during opening.")
                    raw = source.read(MAX_JOURNAL_BYTES + 1)
                if len(raw) > MAX_JOURNAL_BYTES:
                    raise SandboxError("Container journal exceeds the size limit.")
                journal = _parse_json(raw)
            if (
                not isinstance(journal, dict)
                or set(journal) != {"context", "containers"}
                or not self._valid_context(journal["context"])
                or not isinstance(journal["containers"], list)
                or not all(self._valid_name(previous) for previous in journal["containers"])
            ):
                raise SandboxError("Invalid container cleanup journal.")
            if journal["context"] != self.context:
                raise SandboxError("Container journal context changed; create blocked.")
            if name not in journal["containers"]:
                journal["containers"].append(name)
            if len(_json(journal).encode("utf-8")) + 1 > MAX_JOURNAL_BYTES:
                raise SandboxError("Container journal exceeds the size limit.")
            # DockerBackend calls create only after this returns: a process kill
            # before the durable replacement cannot leave an unjournaled create.
            _write_private_json(self.journal_path, journal)
        except (OSError, ValueError, RecursionError) as exc:
            raise SandboxError("Container journal could not be persisted; create blocked.") from exc
        return args


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message


def _error(request_id: str | int | None, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class CodexToolServer:
    """One invocation's public configuration, Docker session and private audit.

    Configuration is read once; existing tool audits are never read. The private
    cleanup journal is preserved across backend/session restarts. python_calls
    counts valid, enabled attempts, including failures to establish Docker
    isolation. It is not a count of successful executions.
    """

    def __init__(self, workspace: Path, audit_dir: Path | None = None):
        self.workspace = workspace.resolve(strict=True)
        self.audit_dir = self.workspace if audit_dir is None else audit_dir.resolve()
        if audit_dir is not None:
            if self.audit_dir.is_relative_to(self.workspace):
                raise ValueError("Explicit audit-dir must be outside the public workspace.")
            self.audit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.workspace / "public_inputs.json"
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("public_inputs.json must be a regular, unlinked file.")
        with path.open("rb") as source:
            actual = os.fstat(source.fileno())
            if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("Public configuration changed during opening.")
            raw = source.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ValueError("Public configuration exceeds the size limit.")
        config = _parse_json(raw)
        if not isinstance(config, dict) or set(config) != PUBLIC_FIELDS:
            raise ValueError("Public configuration must contain exactly the four public fields.")
        if type(config["python_enabled"]) is not bool or not isinstance(
            config["sandbox_policy"], dict
        ):
            raise ValueError("Invalid Python enablement or sandbox policy.")
        self.policy = SandboxPolicy(**config["sandbox_policy"])
        self.public_files = _decode_files(config["files"], self.policy)
        required = config["required_artifacts"]
        if not isinstance(required, list) or len(required) > self.policy.max_files:
            raise ValueError("Invalid required_artifacts list.")
        self.required_artifacts = tuple(_filename(name) for name in required)
        if len({name.casefold() for name in required}) != len(required):
            raise ValueError("Ambiguous required artifact names.")
        self.python_enabled = config["python_enabled"]
        self.session: PythonSession | None = None
        self.events: list[dict] = []
        self.artifacts: dict[str, str] = {}
        self.python_calls = 0
        self._audit_failed = False

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None

    def _write_audit(self) -> None:
        audit = {
            "events": self.events,
            "artifacts": self.artifacts,
            "python_calls": self.python_calls,
        }
        _write_private_json(self.audit_dir / "tool_audit.json", audit)

    def _tools(self) -> list[dict]:
        return [
            {
                "name": "python",
                "description": (
                    "Execute Python only in a disposable, network-disabled Linux Docker sandbox. "
                    "Public files are read-only under /input; use /output for required artifacts. "
                    "Each call starts a fresh interpreter; only /work and /output files persist. "
                    "Returns stdout, stderr and file metadata, not file contents. "
                    f"Enabled: {self.python_enabled}. Code limit: {MAX_CODE_BYTES} UTF-8 bytes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "minLength": 1, "maxLength": MAX_CODE_BYTES}
                    },
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "submit_artifacts",
                "description": (
                    "Submit UTF-8 text artifacts without executing them or writing candidate paths "
                    "on the host. Financial grading remains pending. Allowed filenames: "
                    f"{_json(self.required_artifacts)}. Limits: {self.policy.max_file_bytes} bytes "
                    f"per artifact, {self.policy.max_total_bytes} total. "
                    f"MCP message limit: {MAX_REQUEST_BYTES} bytes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "files": {
                            "type": "object",
                            "properties": {
                                name: {"type": "string"} for name in self.required_artifacts
                            },
                            "minProperties": 1,
                            "additionalProperties": False,
                        }
                    },
                    "required": ["files"],
                    "additionalProperties": False,
                },
            },
        ]

    def _merge_artifacts(self, updates: dict[str, str]) -> None:
        merged = {**self.artifacts, **updates}
        _decode_files(merged, self.policy)
        self.artifacts = merged

    def _python(self, arguments: dict) -> dict:
        code = arguments.get("code")
        if (
            set(arguments) != {"code"}
            or not isinstance(code, str)
            or not code.strip()
            or "\0" in code
            or len(code.encode("utf-8")) > MAX_CODE_BYTES
        ):
            raise ValueError("code must contain 1..65536 UTF-8 bytes without NUL.")
        result = {
            "status": "error",
            "stdout": "",
            "stderr": "",
            "python_version": None,
            "image_id": None,
            "files": [],
        }
        if not self.python_enabled:
            return {**result, "stderr": "Python is disabled for this invocation."}
        if self.python_calls >= self.policy.max_calls:
            return {**result, "stderr": "Python tool budget exhausted."}
        self.python_calls += 1
        try:
            if self.session is None:
                backend = TrackedDockerBackend(self.policy, self.audit_dir)
                self.session = PythonSession(self.public_files, self.policy, backend=backend)
            executed = self.session.run(code)
            sandbox_status = executed["status"]
            # The worker collects only regular files; revalidate the byte envelope,
            # then promote only exact /output names. Never read host output paths.
            files = (
                {}
                if sandbox_status == "artifact_error"
                else validate_snapshot(self.session.files, self.policy)
            )
            result = {
                "status": "ok" if sandbox_status == "ok" else "error",
                "sandbox_status": sandbox_status,
                "stdout": executed["stdout"],
                "stderr": executed["stderr"],
                "python_version": executed["python_version"],
                "image_id": executed["image_id"],
                "exit_code": executed["exit_code"],
                "output_truncated": executed["output_truncated"],
                "files": _metadata(files),
            }
            self._merge_artifacts(
                {
                    name: files[f"output/{name}"]
                    for name in self.required_artifacts
                    if f"output/{name}" in files
                }
            )
            return result
        except Exception:  # noqa: BLE001 - audit failures without exposing host/Docker diagnostics
            return {
                "status": "error",
                "stdout": "",
                "stderr": ("Sandbox execution failed; host execution is never permitted."),
                "python_version": None,
                "image_id": None,
                "files": [],
            }

    def _submit(self, arguments: dict) -> dict:
        files = arguments.get("files")
        if set(arguments) != {"files"} or not isinstance(files, dict) or not files:
            raise ValueError("files must be a nonempty object of UTF-8 texts.")
        updates = {}
        for name, text in files.items():
            if name not in self.required_artifacts or not isinstance(text, str):
                raise ValueError("Only configured artifact filenames and UTF-8 texts are accepted.")
            data = text.encode("utf-8")
            if len(data) > self.policy.max_file_bytes:
                raise ValueError("Artifact exceeds the file byte limit.")
            updates[name] = base64.b64encode(data).decode("ascii")
        self._merge_artifacts(updates)
        return {"status": "ok", "files": _metadata(updates), "financial_grade": "pending"}

    def _call_tool(self, params: dict) -> dict:
        if self._audit_failed:
            raise _RpcError(-32603, "Private audit is unavailable; further tools are blocked.")
        started = time.monotonic()
        timestamp = datetime.now(UTC).isoformat()
        name = params.get("name")
        arguments = params.get("arguments", {})
        error = None
        pending_index = None
        try:
            if (
                set(params) - {"name", "arguments", "_meta"}
                or not isinstance(name, str)
                or not isinstance(arguments, dict)
            ):
                raise ValueError("Invalid tool call parameters.")
            if name == "python":
                # A killed process must leave a durable, non-successful call record.
                pending_index = len(self.events)
                self.events.append(
                    {
                        "tool": name,
                        "arguments": arguments,
                        "result": {"status": "started"},
                        "elapsed_seconds": 0.0,
                        "timestamp": timestamp,
                        "status": "started",
                    }
                )
                try:
                    self._write_audit()
                except OSError:
                    self._audit_failed = True
                    raise _RpcError(-32603, "Private audit could not be persisted.") from None
                result = self._python(arguments)
            elif name == "submit_artifacts":
                result = self._submit(arguments)
            else:
                raise ValueError("Unknown tool.")
        except (ValueError, TypeError, RuntimeError):
            error = _RpcError(-32602, "Invalid tool name or arguments.")
            result = {"status": "error", "error": error.message}
        event = {
            "tool": name,
            "arguments": arguments,
            "result": result,
            "elapsed_seconds": time.monotonic() - started,
            "timestamp": timestamp,
            "status": result["status"],
        }
        if pending_index is None:
            self.events.append(event)
        else:
            self.events[pending_index] = event
        try:
            self._write_audit()
        except OSError:
            self._audit_failed = True
            raise _RpcError(-32603, "Private audit could not be persisted.") from None
        if error is not None:
            raise error
        return {
            "content": [{"type": "text", "text": _json(result)}],
            "isError": result["status"] != "ok",
        }

    def handle_request(self, request: object) -> dict | None:
        if not isinstance(request, dict):
            return _error(
                None, -32600, "Expected a JSON-RPC request object; batches are unsupported."
            )
        # Notifications cannot execute tools, and never elicit a response.
        if "id" not in request and isinstance(request.get("method"), str):
            return None
        request_id = request.get("id")
        if (
            request.get("jsonrpc") != "2.0"
            or type(request_id) not in (str, int)
            or not isinstance(request.get("method"), str)
            or set(request) - {"jsonrpc", "id", "method", "params"}
        ):
            return _error(
                request_id if type(request_id) in (str, int) else None,
                -32600,
                "Invalid JSON-RPC request.",
            )
        try:
            params = request.get("params", {})
            if not isinstance(params, dict):
                raise _RpcError(-32602, "params must be an object.")
            method = request["method"]
            if method == "initialize":
                version = params.get("protocolVersion")
                client = params.get("clientInfo", {"name": "", "version": ""})
                if (
                    not isinstance(version, str)
                    or not isinstance(params.get("capabilities", {}), dict)
                    or not isinstance(client, dict)
                    or not isinstance(client.get("name"), str)
                    or not isinstance(client.get("version"), str)
                ):
                    raise _RpcError(-32602, "Invalid initialize parameters.")
                result = {
                    "protocolVersion": version
                    if version in PROTOCOL_VERSIONS
                    else PROTOCOL_VERSIONS[-1],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "tcc-benchmark", "version": "0.1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._tools()}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                raise _RpcError(-32601, "Method not found.")
        except _RpcError as exc:
            return _error(request_id, exc.code, exc.message)
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def serve(self, source: BinaryIO, target: BinaryIO) -> None:
        """Newline-delimited JSON, not Content-Length framing; drain oversized lines."""
        while raw := source.readline(MAX_REQUEST_BYTES + 1):
            if len(raw) > MAX_REQUEST_BYTES:
                while not raw.endswith(b"\n"):
                    raw = source.readline(MAX_REQUEST_BYTES + 1)
                    if not raw:
                        break
                response = _error(None, -32600, "Request exceeds the message byte limit.")
            else:
                try:
                    request = _parse_json(raw)
                except (ValueError, UnicodeError, RecursionError):
                    response = _error(None, -32700, "Invalid UTF-8 JSON.")
                else:
                    response = self.handle_request(request)
            if response is not None:
                target.write((_json(response) + "\n").encode("utf-8"))
                target.flush()


Bridge = CodexToolServer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--audit-dir", type=Path, help="Private directory outside the public workspace"
    )
    args = parser.parse_args(argv)
    server = None
    try:
        server = Bridge(args.workspace, audit_dir=args.audit_dir)
        server.serve(sys.stdin.buffer, sys.stdout.buffer)
    except (OSError, ValueError, RuntimeError, TypeError):
        print(
            "tcc-benchmark: tool server unavailable; check private workspace configuration.",
            file=sys.stderr,
        )
        return 1
    finally:
        if server is not None:
            server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
