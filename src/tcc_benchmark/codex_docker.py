"""Linux Codex controller; MCP tools stay on the trusted host, never in its image."""

from __future__ import annotations

import base64
import json
import os
import ssl
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

from tcc_benchmark.codex_cli import (
    DEFAULT_MODEL,
    MAX_TRANSCRIPT_BYTES,
    CodexError,
    PublicCase,
    _cleanup_containers,
    _collect_tool_audit,
    _copy_auth,
    _stream_exec,
    candidate_prompt,
    json_bytes,
    now,
    profile_text,
    sha,
    temporary_workspace,
)
from tcc_benchmark.codex_tool_server import Bridge
from tcc_benchmark.paths import ROOT
from tcc_benchmark.python_sandbox import DockerBackend, SandboxError, SandboxPolicy

CONTEXT = ROOT / "benchmark/harness/codex_docker"
LOCK = ROOT / "data/agent_runs/codex_image.json"
IMAGE_TAG = "tcc-codex-pilot:0.147.0"
IMAGE_SOURCES = ("Dockerfile", "bootstrap.mjs", "mcp_proxy.mjs")


def image_spec():
    """Opt-in controller upgrade; the legacy lock and source files stay intact."""
    profile = os.environ.get("TCC_CODEX_DOCKER_PROFILE", "legacy")
    if profile == "legacy":
        return LOCK, IMAGE_TAG, "0.147.0", IMAGE_SOURCES
    if profile == "sol61":
        return (
            ROOT / "data/local/codex_controllers/sol61-0.163.0/image.json",
            "tcc-codex-pilot:0.163.0",
            "0.163.0",
            ("Dockerfile.0.163.0", "bootstrap.mjs", "mcp_proxy.mjs"),
        )
    raise CodexError("Unknown controller profile; choose legacy or sol61.")


def source_hashes():
    return {name: sha((CONTEXT / name).read_bytes()) for name in image_spec()[3]}


def prepare_image() -> dict:
    backend = DockerBackend(SandboxPolicy.load())
    lock_path, image_tag, version, sources = image_spec()
    if version != "0.147.0" and lock_path.exists():
        return locked_image(backend)
    output = backend._cli(
        ["build", "--file", str(CONTEXT / sources[0]), "--tag", image_tag, str(CONTEXT)],
        timeout=600,
    )
    info = json.loads(backend._cli(["image", "inspect", image_tag]))[0]
    backend._validate_image(info)
    actual = backend._cli(
        ["run", "--rm", "--network", "none", "--entrypoint", "codex", info["Id"], "--version"]
    ).strip()
    if actual != f"codex-cli {version}":
        raise CodexError("Built controller does not report the pinned CLI version.")
    lock = {
        "image_id": info["Id"],
        "cli_version": version,
        "sources": source_hashes(),
        "engine_version": backend.engine_version,
        "created_at": now(),
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("xb" if version != "0.147.0" else "wb") as stream:
        stream.write(json_bytes(lock))
    (lock_path.parent / "codex_image_build.log").write_text(output, encoding="utf-8")
    return lock


def locked_image(backend: DockerBackend) -> dict:
    lock_path = image_spec()[0]
    if not lock_path.is_file():
        raise CodexError("Prepare a imagem explicitamente com codex prepare-docker.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("cli_version") != image_spec()[2]:
        raise CodexError("Controller lock does not match the selected CLI profile.")
    if lock.get("sources") != source_hashes():
        raise CodexError("Imagem desatualizada em relação às fontes; execute prepare-docker.")
    info = json.loads(backend._cli(["image", "inspect", lock["image_id"]]))[0]
    backend._validate_image(info)
    return lock


def container_args(work: Path, ipc: Path, name: str, image: str, *, network=False, auth_out=None):
    args = [
        "create",
        "--interactive",
        "--name",
        name,
        "--init",
        "--pull",
        "never",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges=true",
        "--user",
        "65534:65534",
        "--pids-limit",
        "128",
        "--memory",
        "1g",
        "--memory-swap",
        "1g",
        "--cpus",
        "2",
        "--network",
        "bridge" if network else "none",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--tmpfs",
        "/codex-home:rw,noexec,nosuid,nodev,size=128m,mode=700,uid=65534,gid=65534",
        "--env",
        "CODEX_HOME=/codex-home",
        "--env",
        "HOME=/codex-home",
        "--mount",
        f"type=bind,src={work},dst=/workspace,readonly",
        "--mount",
        f"type=bind,src={ipc},dst=/ipc",
        image,
    ]
    if auth_out is not None:
        args[-1:-1] = ["--mount", f"type=bind,src={auth_out},dst=/auth-out"]
    if (work / "trust.pem").is_file():
        args[-1:-1] = [
            "--env",
            "CODEX_CA_CERTIFICATE=/workspace/trust.pem",
            "--env",
            "SSL_CERT_FILE=/workspace/trust.pem",
        ]
    return args


def controller_trust(work: Path) -> dict:
    """Reuse the host's trusted public CA certificates; never disable TLS verification."""
    selected = os.environ.get("CODEX_CA_CERTIFICATE") or os.environ.get("SSL_CERT_FILE")
    if selected:
        bundle = Path(selected).read_bytes()
        origin = "explicit_host_ca_bundle"
    elif os.name == "nt":
        certificates = []
        for store in ("ROOT", "CA"):
            for certificate, encoding, trust in ssl.enum_certificates(store):
                if encoding == "x509_asn" and (trust is True or "1.3.6.1.5.5.7.3.1" in trust):
                    certificates.append(ssl.DER_cert_to_PEM_cert(certificate))
        bundle = "".join(sorted(set(certificates))).encode("ascii")
        origin = "windows_trusted_server_ca_stores"
    else:
        return {"origin": "container_system_trust", "verification_enabled": True}
    if b"-----BEGIN CERTIFICATE-----" not in bundle or b"PRIVATE KEY" in bundle:
        raise CodexError("O arquivo de confiança deve conter apenas certificados CA públicos.")
    (work / "trust.pem").write_bytes(bundle)
    return {"origin": origin, "sha256": sha(bundle), "verification_enabled": True}


def remove_controller(backend, name):
    try:
        backend._cli(["rm", "--force", name], timeout=15)
    except SandboxError:
        pass
    remaining = backend._cli(
        ["ps", "--all", "--filter", f"name=^/{name}$", "--format", "{{.Names}}"], timeout=10
    )
    if remaining.strip():
        raise CodexError("Remoção do contêiner controlador não confirmada.")


def isolation_probe(backend, lock, home, work, ipc):
    (work / "public-canary.txt").write_text("TCC_PUBLIC_CANARY", encoding="utf-8")
    outside = home / "outside-canary.txt"
    outside.write_text("TCC_PRIVATE_CANARY_NOT_AN_ANSWER", encoding="utf-8")
    name = "tcc-codex-probe-" + uuid.uuid4().hex
    targets = {
        "public": "/workspace/public-canary.txt",
        "outside": str(outside),
        "repository": str(ROOT / "pyproject.toml"),
        "docker_socket": "/var/run/docker.sock",
    }
    code = (
        "const fs=require('node:fs');const paths="
        + json.dumps(targets)
        + ";const r={};for(const [k,p] of Object.entries(paths)){try{fs.readFileSync(p);r[k]=true}catch{r[k]=false}}console.log(JSON.stringify(r));"
    )
    args = container_args(work, ipc, name, lock["image_id"])
    image_position = args.index(lock["image_id"])
    args[image_position:image_position] = ["--entrypoint", "node"]
    try:
        backend._cli(args + ["-e", code])
        metadata = json.loads(backend._cli(["inspect", name]))[0]
        mounts = metadata["Mounts"]
        tmpfs = metadata["HostConfig"].get("Tmpfs", {})
        allowed = (
            len(mounts) == 2
            and set(tmpfs) == {"/tmp", "/codex-home"}
            and all(
                (m["Type"] == "bind" and m["Destination"] in {"/workspace", "/ipc"}) for m in mounts
            )
        )
        public_ro = any(m["Destination"] == "/workspace" and not m["RW"] for m in mounts)
        observations = json.loads(backend._cli(["start", "--attach", name]))
        passed = (
            allowed
            and public_ro
            and observations
            == {"public": True, "outside": False, "repository": False, "docker_socket": False}
        )
        return {
            "passed": passed,
            "observations": observations,
            "mounts_allowlisted": allowed,
            "public_read_only": public_ro,
            "mount_destinations": [m["Destination"] for m in mounts],
            "tmpfs_destinations": sorted(tmpfs),
            "scope": "External Linux container excludes host repository and private files; no Docker socket. Controller network is reserved for inference; Python tools run separately without network or credentials.",
        }
    finally:
        remove_controller(backend, name)


def controller_config():
    config = profile_text(PurePosixPath("/workspace"), mcp=False)
    # profile_text runs on the host; the controller is Linux, not Windows.
    config = config.replace('[windows]\nsandbox = "elevated"\n', "")
    # The account catalog marks Sol models code_mode_only. This is Codex's
    # restricted JS tool orchestration, not the native shell or Node REPL.
    config = config.replace("code_mode_host = false", "code_mode_host = true")
    config = config.replace("code_mode = false", "code_mode = true")
    return (
        config
        + '\n[mcp_servers.tcc]\ncommand = "node"\nargs = ["/opt/tcc/mcp_proxy.mjs"]\nrequired = true\nenabled_tools = ["python", "submit_artifacts"]\nstartup_timeout_sec = 30\ntool_timeout_sec = 45\n'
        + '\n[mcp_servers.tcc.tools.python]\napproval_mode = "approve"\n'
        + '\n[mcp_servers.tcc.tools.submit_artifacts]\napproval_mode = "approve"\n'
    )


class FileBroker:
    """One bounded MCP request at a time; no shell, socket or generic host reader."""

    def __init__(self, work: Path, ipc: Path, audit: Path):
        self.server = Bridge(work, audit_dir=audit)
        self.ipc = ipc
        self.stop = threading.Event()
        self.errors = []
        self.transport_retries = 0
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        sequence = 0
        permission_deadline = None
        try:
            while not self.stop.is_set():
                request = self.ipc / "request.json"
                try:
                    try:
                        info = request.lstat()
                    except FileNotFoundError:
                        self.stop.wait(0.02)
                        continue
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 110_000:
                        raise CodexError("Arquivo de transporte MCP inválido.")
                    with request.open("rb") as stream:
                        opened = os.fstat(stream.fileno())
                        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                            raise CodexError("Arquivo MCP mudou durante abertura.")
                        raw = stream.read(110_001)
                    request.unlink()
                except PermissionError:
                    # Windows/Docker sharing can briefly lock a newly renamed file.
                    # No tool has been dispatched: retry transport, not execution.
                    if permission_deadline is None:
                        permission_deadline = time.monotonic() + 3
                    if time.monotonic() >= permission_deadline:
                        raise
                    self.transport_retries += 1
                    self.stop.wait(0.05)
                    continue
                permission_deadline = None
                if len(raw) > 110_000:
                    raise CodexError("Pedido MCP acima do limite.")
                packet = json.loads(raw)
                if (
                    not isinstance(packet, dict)
                    or set(packet) != {"sequence", "request"}
                    or type(packet["sequence"]) is not int
                    or packet["sequence"] != sequence + 1
                    or sequence >= 100
                ):
                    raise CodexError("Sequência MCP inválida ou orçamento esgotado.")
                sequence += 1
                response = self.server.handle_request(packet["request"])
                data = json_bytes({"sequence": sequence, "response": response})
                if len(data) > 2 * 1024 * 1024:
                    raise CodexError("Resposta MCP excedeu o limite de transporte.")
                with tempfile.NamedTemporaryFile(
                    dir=self.ipc, prefix=".response-", delete=False
                ) as stream:
                    temp = Path(stream.name)
                    stream.write(data)
                os.replace(temp, self.ipc / "response.json")
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self.server.close()
            except (OSError, RuntimeError) as exc:
                self.errors.append(f"Tool cleanup: {type(exc).__name__}")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise CodexError("Servidor de ferramentas não confirmou encerramento.")


def read_regular(path: Path, limit=MAX_TRANSCRIPT_BYTES) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise CodexError("Entrega não é arquivo regular independente.")
    with path.open("rb") as stream:
        actual = os.fstat(stream.fileno())
        if (info.st_dev, info.st_ino) != (actual.st_dev, actual.st_ino):
            raise CodexError("Entrega mudou durante leitura.")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise CodexError("Entrega excedeu o limite de captura.")
    return data


def sync_refreshed_auth(home: Path, original_hash: str) -> str:
    """Refresh only the original credential file, never publish credential bytes."""
    refreshed = home / "auth-out/updated.json"
    if not refreshed.exists():
        return "unchanged"
    data = read_regular(refreshed, 65536)
    auth = json.loads(data)
    tokens = auth.get("tokens") if isinstance(auth, dict) else None
    if not isinstance(tokens, dict) or not all(
        isinstance(tokens.get(key), str) and tokens[key]
        for key in ("access_token", "refresh_token")
    ):
        raise CodexError("Autenticação renovada com estrutura inválida; conteúdo não publicado.")
    source = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
    if source.is_symlink() or sha(source.read_bytes()) != original_hash:
        raise CodexError(
            "Login local mudou durante a execução; renovação concorrente exige novo login."
        )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=source.parent, prefix=".auth-tcc-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if sha(source.read_bytes()) != original_hash:
            raise CodexError("Login local mudou durante a execução; credencial não sobrescrita.")
        os.replace(temporary, source)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return "refreshed"


def doctor() -> dict:
    backend = DockerBackend(SandboxPolicy.load())
    lock = locked_image(backend)
    with temporary_workspace("tcc-codex-docker-probe-") as root:
        home, work, ipc = root / "auth", root / "public", root / "ipc"
        for folder in (home, work, ipc):
            folder.mkdir()
        report = isolation_probe(backend, lock, home, work, ipc)
    return {
        "runtime": "docker",
        "image": lock,
        "isolation": report,
        "auth_file_available": (
            Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        ).is_file(),
    }


def run_case(case: PublicCase, *, model=DEFAULT_MODEL, python_enabled=False, timeout=180):
    started = time.monotonic()
    record = {
        "attempt_id": "attempt-" + uuid.uuid4().hex,
        "item_id": case.item_id,
        "item_version": case.version,
        "dataset_id": case.dataset_id,
        "dataset_version": case.dataset_version,
        "question": case.question,
        "started_at": now(),
        "model_requested": model,
        "model_id": model,
        "runtime": "docker",
        "condition": case.condition,
        "documentary_context": case.context_record,
        "context_isolation": "fresh_ephemeral_codex_home_workspace_and_python_session_per_attempt",
        "python_enabled": python_enabled,
        "grading_status": "pending_human_review",
        "quality_score": None,
        "cost_usd": None,
        "cost_brl": None,
        "billing_basis": "chatgpt_subscription",
        "status": "blocked",
        "response_text": "",
        "origin_sha256": case.origin_sha256,
        "inference_started": False,
        "tools_used": [],
        "tool_audit": [],
    }
    artifacts, events = {}, []
    try:
        backend = DockerBackend(SandboxPolicy.load())
        lock = locked_image(backend)
        record["controller_image"] = lock
        if python_enabled:
            record["python_image"] = backend.locked_image()
        with temporary_workspace("tcc-codex-docker-attempt-") as root:
            home, work, ipc = root / "auth", root / "public", root / "ipc"
            for folder in (home, work, ipc):
                folder.mkdir()
            report = isolation_probe(backend, lock, home, work, ipc)
            record["isolation"] = report
            artifacts["isolation.json"] = json_bytes(report)
            events.append({"type": "harness.isolation", "report": report})
            if not report["passed"]:
                raise CodexError("Isolamento externo não comprovado; inferência bloqueada.")
            policy = SandboxPolicy.load()
            record["tls_trust"] = controller_trust(work)
            public = {
                "files": {k: base64.b64encode(v).decode() for k, v in case.files.items()},
                "python_enabled": python_enabled,
                "required_artifacts": list(case.required_artifacts),
                "sandbox_policy": policy.model_dump(),
            }
            (work / "public_inputs.json").write_bytes(json_bytes(public))
            (work / "answer_schema.json").write_bytes(
                json_bytes(
                    {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                        "additionalProperties": False,
                    }
                )
            )
            prompt, config = candidate_prompt(case, python_enabled), controller_config()
            artifacts.update(
                {
                    "prompt.txt": prompt.encode(),
                    "public_inputs.json": json_bytes(public),
                    "config.toml": config.encode(),
                }
            )
            record["workspace_manifest"] = {
                name: {"sha256": sha(value), "bytes": len(value)}
                for name, value in case.files.items()
            }
            record["prompt_sha256"] = sha(prompt.encode())
            _copy_auth(home)
            original_auth_hash = sha((home / "auth.json").read_bytes())
            auth_out = home / "auth-out"
            auth_out.mkdir()
            payload = json.dumps(
                {
                    "auth_json": (home / "auth.json").read_text(encoding="utf-8"),
                    "prompt": prompt,
                    "model": model,
                    "config_toml": config,
                    "timeout_seconds": timeout,
                },
                ensure_ascii=False,
            )
            name = "tcc-codex-agent-" + uuid.uuid4().hex
            record["controller_name"] = name
            try:
                backend._cli(
                    container_args(
                        work, ipc, name, lock["image_id"], network=True, auth_out=auth_out
                    )
                )
                with FileBroker(work, ipc, home / "audit") as broker:
                    record["status"] = "error"
                    record["inference_started"] = True
                    code, captured, stderr, reason = _stream_exec(
                        backend.prefix + ["start", "--attach", "--interactive", name],
                        payload,
                        work=work,
                        env=os.environ.copy(),
                        timeout=timeout + 20,
                        on_event=None,
                    )
                    events.extend(captured)
                    artifacts["stderr.txt"] = stderr.encode()
                    record.update(exit_code=code, termination_reason=reason)
                record["broker_errors"] = broker.errors
                record["transport_retries"] = broker.transport_retries
            finally:
                try:
                    remove_controller(backend, name)
                    record["controller_removed"] = True
                except (OSError, RuntimeError) as exc:
                    record["controller_removed"] = False
                    record["controller_cleanup_error"] = str(exc)
                try:
                    record["auth_state"] = sync_refreshed_auth(home, original_auth_hash)
                except (OSError, ValueError, RuntimeError) as exc:
                    record["auth_error"] = str(exc)
                if python_enabled:
                    try:
                        record["container_cleanup"] = _cleanup_containers(home)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        record["container_cleanup"] = {"passed": False, "error": str(exc)}
                try:
                    _collect_tool_audit(home, case, record, artifacts)
                except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
                    record["audit_error"] = str(exc)
            final = ipc / "final.json"
            if final.exists():
                raw = read_regular(final)
                artifacts["final.json"] = raw
                answer = json.loads(raw)
                if (
                    not isinstance(answer, dict)
                    or set(answer) != {"answer"}
                    or not isinstance(answer["answer"], str)
                ):
                    raise CodexError("Resposta final fora do esquema.")
                record["response_text"] = answer["answer"]
            completed = [event for event in events if event.get("type") == "turn.completed"]
            record["usage"] = completed[-1].get("usage") if completed else None
            missing = sorted(set(case.required_artifacts) - set(artifacts))
            if (
                code == 0
                and completed
                and record["response_text"]
                and not missing
                and not reason
                and not broker.errors
                and record.get("controller_removed")
                and not record.get("auth_error")
                and not record.get("audit_error")
                and record.get("container_cleanup", {}).get("passed", True)
            ):
                record["status"] = "submitted_ungraded"
            else:
                record["error"] = (
                    f"Execução incompleta: exit={code}, missing={missing}, termination={reason}, broker={broker.errors}."
                )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        events.append({"type": "harness.failure", "error": record["error"]})
    record["latency_seconds"] = time.monotonic() - started
    artifacts["events.jsonl"] = b"".join(
        json.dumps(e, ensure_ascii=False).encode() + b"\n" for e in events
    )
    artifacts["attempt.json"] = json_bytes(record)
    return record, events, artifacts
