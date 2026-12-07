"""Bounded Codex CLI experiments with public inputs and isolated Python tools."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from tcc_benchmark.artifact_tasks import load_artifact_task
from tcc_benchmark.paths import BENCHMARK_DIR, ROOT
from tcc_benchmark.python_sandbox import DockerBackend, SandboxError, SandboxPolicy

DEFAULT_DB = ROOT / "data/agent_runs/agent_runs.sqlite3"
DEFAULT_DATASET = BENCHMARK_DIR / "datasets/financial_dev_30_v09_draft.json"
DEFAULT_MODEL = "gpt-5.6-sol"
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "remote_plugin",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "view_image",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "image_generation",
    "hooks",
    "shell_snapshot",
    "workspace_dependencies",
    "code_mode",
    "code_mode_host",
    "code_mode_only",
    "request_permissions_tool",
    "goals",
)
MAX_TRANSCRIPT_BYTES = 4 * 1024 * 1024


class CodexError(RuntimeError):
    pass


@contextmanager
def temporary_workspace(prefix):
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "TCCBenchmark/sessions"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()
    try:
        yield root
    finally:
        credential = root / "auth/auth.json"
        credential.unlink(missing_ok=True)
        private_auth_out = root / "auth/auth-out"
        if private_auth_out.is_dir() and not private_auth_out.is_symlink():
            for file in private_auth_out.iterdir():
                if file.is_file() or file.is_symlink():
                    file.unlink()
        if root.parent != base.resolve() or not root.name.startswith(prefix):
            raise CodexError("Recusa de limpeza fora da pasta temporária criada pelo executor.")
        # Windows sandbox-owned ACL directories may outlive the run; credentials never do.
        shutil.rmtree(root, ignore_errors=True)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def now() -> str:
    return datetime.now(UTC).isoformat()


def codex_executable() -> str:
    configured = os.environ.get("TCC_CODEX_BIN")
    if configured:
        selected = Path(configured).expanduser()
        if (
            not selected.is_absolute()
            or not selected.is_file()
            or selected.suffix.lower() in {".cmd", ".ps1", ".bat"}
        ):
            raise CodexError("TCC_CODEX_BIN deve apontar para um executável nativo absoluto.")
        return str(selected.resolve())
    found = shutil.which("codex")
    if not found:
        raise CodexError("Codex CLI ausente do PATH.")
    if Path(found).suffix.lower() in {".cmd", ".ps1", ".bat"}:
        root = Path(found).parent / "node_modules/@openai/codex"
        matches = sorted(root.glob("node_modules/@openai/codex-*/vendor/*/bin/codex.exe"))
        if len(matches) != 1:
            raise CodexError("Não foi possível identificar um executável nativo único do Codex.")
        return str(matches[0])
    return found


def _safe_env(home: Path) -> dict[str, str]:
    names = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "CODEX_CA_CERTIFICATE",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in names}
    env.update(CODEX_HOME=str(home), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    # The MCP server imports trusted project code; this is not inherited by candidate Docker code.
    env["PYTHONPATH"] = str(ROOT / "src")
    env.pop("CODEX_THREAD_ID", None)
    return env


def _run(command, *, cwd, env, timeout=30, input_text=None):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        start_new_session=os.name != "nt",
    )
    try:
        stdout, stderr = process.communicate(input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(process)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.stdout.close()
            process.stderr.close()
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _kill_tree(process):
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            timeout=10,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def profile_text(workspace: Path, *, mcp=True) -> str:
    path = lambda p: json.dumps(str(p), ensure_ascii=False)
    lines = [
        'forced_login_method = "chatgpt"',
        'cli_auth_credentials_store = "file"',
        'approval_policy = "never"',
        'default_permissions = "tcc-isolated"',
        'web_search = "disabled"',
        "project_doc_max_bytes = 0",
        'model_reasoning_effort = "medium"',
        f'model = "{DEFAULT_MODEL}"',
        "[permissions.tcc-isolated]",
        'extends = ":read-only"',
        "[permissions.tcc-isolated.filesystem]",
        '":root" = "deny"',
        '":minimal" = "read"',
        '":tmpdir" = "deny"',
        '":slash_tmp" = "deny"',
        f'{path(workspace)} = "read"',
        "[permissions.tcc-isolated.network]",
        "enabled = false",
        "[features]",
        *(f"{name} = false" for name in DISABLED_FEATURES),
    ]
    if os.name == "nt":
        lines += ["[windows]", 'sandbox = "elevated"']
    if mcp:
        lines += [
            "[mcp_servers.tcc]",
            f"command = {path(Path(sys.executable))}",
            'args = ["-m", "tcc_benchmark.codex_tool_server", "--workspace", '
            + path(workspace)
            + ', "--audit-dir", '
            + path(workspace.parent / "auth/audit")
            + "]",
            "required = true",
            'enabled_tools = ["python", "submit_artifacts"]',
            "startup_timeout_sec = 30",
            "tool_timeout_sec = 45",
        ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class PublicCase:
    item_id: str
    version: str
    dataset_id: str
    dataset_version: str
    question: str
    files: dict[str, bytes]
    required_artifacts: tuple[str, ...]
    origin_sha256: str
    condition: str = "provided_inputs_no_external_access"
    context_record: dict = field(default_factory=dict)
    global_instruction: str = ""


def development_cases(
    dataset_path: Path, item_ids: list[str], *, allow_draft=False
) -> list[PublicCase]:
    if not allow_draft:
        raise CodexError("O piloto de desenvolvimento exige --allow-draft explícito.")
    if dataset_path.is_symlink():
        raise CodexError("Datasets ligados por symlink não são aceitos no piloto.")
    dataset_path = dataset_path.resolve()
    if dataset_path.parent != (BENCHMARK_DIR / "datasets").resolve():
        raise CodexError(
            "Selecione um dataset local de desenvolvimento, fora de históricos/finais."
        )
    content = dataset_path.read_bytes()
    raw = json.loads(content)
    if raw.get("split") != "development":
        raise CodexError("A integração piloto aceita somente split development.")
    blocked = set()
    for name in ("holdout_30.json", "holdout_quarantine.json"):
        blocked.update(
            i["item_id"]
            for i in json.loads((BENCHMARK_DIR / "datasets" / name).read_text(encoding="utf-8"))[
                "items"
            ]
        )
    items = {i["item_id"]: i for i in raw["items"]}
    if not item_ids or len(item_ids) != len(set(item_ids)) or len(item_ids) > 5:
        raise CodexError("Selecione de um a cinco IDs distintos para o piloto.")
    result = []
    for key in item_ids:
        if key in blocked or key not in items:
            raise CodexError("Item reservado, em quarentena ou ausente do desenvolvimento.")
        item = items[key]
        # This explicit projection is the only item data passed to the candidate.
        result.append(
            PublicCase(
                key,
                item["version"],
                raw["dataset_id"],
                raw["version"],
                item["question"],
                {},
                ("response.md",),
                sha(content),
            )
        )
    return result


def pnl_case(*, allow_draft=False) -> PublicCase:
    task = load_artifact_task("pnl_attribution_dev", allow_draft=allow_draft)
    question = task.public_files["protocol.txt"].decode("utf-8")
    return PublicCase(
        task.task_id,
        task.metadata["version"],
        "artifact-development",
        "0.1.0",
        question,
        task.public_files,
        tuple(task.metadata["required_artifacts"]),
        task.metadata_sha256,
    )


def candidate_prompt(case: PublicCase, python_enabled: bool) -> str:
    files = {
        name: content.decode("utf-8")
        for name, content in case.files.items()
        if name != "protocol.txt"
    }
    return (
        "Avaliação de modelos de linguagem. Resolva o item abaixo de forma "
        "autônoma. As ferramentas disponíveis e os dados fornecidos definem esta tentativa. "
        "Apresente método verificável e resultados, sem relatar raciocínio privado. "
        "Nenhum feedback de correção será fornecido.\n\n"
        + (case.global_instruction + "\n\n" if case.global_instruction else "")
        + case.question
        + "\n\nArquivos públicos fornecidos:\n"
        + json.dumps(files, ensure_ascii=False)
        + "\n\nFerramenta Python: "
        + ("habilitada em contêiner Linux sem rede" if python_enabled else "indisponível")
        + ". Para concluir, entregue os arquivos "
        + ", ".join(case.required_artifacts)
        + " pela ferramenta submit_artifacts e apresente sua resposta final. "
        "Se usar Python, os arquivos de entrada estão em /input; grave entregas em /output."
    )


def _copy_auth(home: Path):
    source = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
    if not source.is_file() or source.is_symlink():
        raise CodexError(
            "Login ChatGPT em arquivo indisponível. Execute codex login; não forneça tokens ao benchmark."
        )
    # Auth is copied privately for the orchestrator, never into public inputs or result artifacts.
    shutil.copyfile(source, home / "auth.json")


def isolation_probe(binary: str, home: Path, work: Path) -> dict:
    """Probe actual OS policy with harmless canaries, without a model call."""
    secret = home / "outside-canary.txt"
    secret.write_text("TCC_TEST_CANARY_NOT_AN_ANSWER", encoding="utf-8")
    public = work / "public-canary.txt"
    public.write_text("TCC_PUBLIC_CANARY", encoding="utf-8")
    paths = [
        ("public", str(public)),
        ("outside", str(secret)),
        ("repository", str(ROOT / "pyproject.toml")),
    ]
    probe = (
        "import json,pathlib\nresult={}\nfor key,p in " + repr(paths) + ":\n"
        " try:\n  pathlib.Path(p).read_bytes()\n  result[key]=True\n"
        " except OSError:\n  result[key]=False\nprint(json.dumps(result))\n"
    )
    completed = _run(
        [
            binary,
            "sandbox",
            "--permission-profile",
            "tcc-isolated",
            "-C",
            str(work),
            "--",
            sys.executable,
            "-I",
            "-c",
            probe,
        ],
        cwd=work,
        env=_safe_env(home),
        timeout=30,
    )
    try:
        report = json.loads(completed.stdout.strip())
    except (ValueError, TypeError):
        report = {}
    ok = completed.returncode == 0 and report == {
        "public": True,
        "outside": False,
        "repository": False,
    }
    return {
        "passed": ok,
        "observations": report,
        "exit_code": completed.returncode,
        "diagnostic": completed.stderr[-3000:] if not ok else None,
        "scope": "OS read-denial canaries; not a proof of sandbox invulnerability",
    }


def doctor(*, probe=True) -> dict:
    binary = codex_executable()
    version = _run([binary, "--version"], cwd=ROOT, env=os.environ.copy()).stdout.strip()
    auth = _run([binary, "login", "status"], cwd=ROOT, env=os.environ.copy())
    logged = "ChatGPT" in auth.stdout + auth.stderr and auth.returncode == 0
    report = {"cli_version": version, "chatgpt_login": logged, "model_requested": DEFAULT_MODEL}
    if probe:
        with temporary_workspace("tcc-codex-probe-") as root:
            home, work = root / "auth", root / "public"
            home.mkdir()
            work.mkdir()
            (home / "config.toml").write_text(profile_text(work, mcp=False), encoding="utf-8")
            try:
                report["isolation"] = isolation_probe(binary, home, work)
            except (OSError, subprocess.SubprocessError) as exc:
                report["isolation"] = {"passed": False, "diagnostic": str(exc)}
    return report


def _stream_exec(command, prompt, *, work, env, timeout, on_event):
    process = subprocess.Popen(
        command,
        cwd=work,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=os.name != "nt",
    )
    events, errors, size = [], bytearray(), [0]
    overflow = threading.Event()

    def read_out():
        for line in iter(lambda: process.stdout.readline(MAX_TRANSCRIPT_BYTES + 1), b""):
            size[0] += len(line)
            if size[0] > MAX_TRANSCRIPT_BYTES:
                overflow.set()
                continue
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                event = {"type": "malformed_output", "text": line.decode("utf-8", errors="replace")}
            events.append(event)
            if on_event:
                on_event(event)

    def read_err():
        for block in iter(lambda: process.stderr.read(4096), b""):
            if len(errors) < 65536:
                errors.extend(block[: 65536 - len(errors)])

    readers = [
        threading.Thread(target=read_out, daemon=True),
        threading.Thread(target=read_err, daemon=True),
    ]
    for thread in readers:
        thread.start()
    try:
        process.stdin.write(prompt.encode("utf-8"))
        process.stdin.close()
    except (BrokenPipeError, OSError):
        # Keep draining the child's diagnostic even when it rejects startup input.
        try:
            process.stdin.close()
        except OSError:
            pass
    start = time.monotonic()
    reason = None
    while process.poll() is None:
        if overflow.is_set() or time.monotonic() - start > timeout:
            reason = "transcript_limit" if overflow.is_set() else "timeout"
            _kill_tree(process)
            break
        time.sleep(0.1)
    process.wait(timeout=10)
    for thread in readers:
        thread.join(timeout=5)
    return process.returncode, events, errors.decode("utf-8", errors="replace"), reason


def _collect_tool_audit(home: Path, case: PublicCase, record: dict, artifacts: dict):
    path = home / "audit/tool_audit.json"
    if not path.exists():
        return
    with path.open("rb") as source:
        raw = source.read(MAX_TRANSCRIPT_BYTES + 1)
    if len(raw) > MAX_TRANSCRIPT_BYTES:
        raise CodexError("Audit MCP excedeu o limite; tentativa não pode ser aceita.")
    artifacts["tool_audit.json"] = raw
    audit = json.loads(raw)
    record["tool_audit"] = audit.get("events", [])
    record["tools_used"] = [event.get("tool") for event in record["tool_audit"]]
    for name, encoded in audit.get("artifacts", {}).items():
        if name in case.required_artifacts:
            artifacts[name] = base64.b64decode(encoded, validate=True)


def _cleanup_containers(home: Path) -> dict:
    """Out-of-process cleanup, including when the MCP process was forcefully stopped."""
    journal = home / "audit/containers.json"
    if not journal.exists():
        return {"passed": True, "containers": [], "scope": "no container creation journal"}
    data = json.loads(journal.read_text(encoding="utf-8"))
    context, names = data.get("context"), data.get("containers")
    if (
        not isinstance(context, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", context)
        or not isinstance(names, list)
        or len(names) > 20
        or any(
            not isinstance(name, str) or not re.fullmatch(r"tcc-python-[0-9a-f]{32}", name)
            for name in names
        )
    ):
        raise CodexError("Journal de contêineres inválido; limpeza não confirmada.")
    docker = shutil.which("docker")
    if not docker:
        raise CodexError("Docker indisponível para confirmar limpeza dos contêineres.")
    checks = []
    for name in names:
        prefix = [docker, "--context", context]
        removed = _run(prefix + ["rm", "--force", name], cwd=home, env=_safe_env(home), timeout=15)
        listed = _run(
            prefix + ["ps", "--all", "--filter", f"name=^/{name}$", "--format", "{{.Names}}"],
            cwd=home,
            env=_safe_env(home),
            timeout=10,
        )
        check = {
            "name": name,
            "absent": listed.returncode == 0 and not listed.stdout.strip(),
            "remove_exit_code": removed.returncode,
        }
        checks.append(check)
    return {"passed": all(check["absent"] for check in checks), "containers": checks}


def run_case(
    case: PublicCase, *, model=DEFAULT_MODEL, python_enabled=False, timeout=180, binary=None
) -> tuple[dict, list, dict[str, bytes]]:
    binary = binary or codex_executable()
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
        "condition": case.condition,
        "documentary_context": case.context_record,
        "python_enabled": python_enabled,
        "grading_status": "pending_human_review",
        "quality_score": None,
        "cost_usd": None,
        "cost_brl": None,
        "billing_basis": "chatgpt_subscription",
        "status": "error",
        "response_text": "",
        "origin_sha256": case.origin_sha256,
        "inference_started": False,
        "tools_used": [],
        "tool_audit": [],
    }
    events, artifacts = [], {}
    try:
        with temporary_workspace("tcc-codex-attempt-") as root:
            home, work = root / "auth", root / "public"
            home.mkdir()
            work.mkdir()
            config = profile_text(work)
            artifacts["protocol.json"] = json_bytes(
                {
                    "schema_version": 1,
                    "harness": "codex_cli_restricted_mcp",
                    "disabled_features": list(DISABLED_FEATURES),
                    "web_search": "disabled",
                    "context": "fresh_ephemeral_process_per_item",
                    "python_enabled": python_enabled,
                    "timeout_seconds": timeout,
                    "required_artifacts": list(case.required_artifacts),
                    "model_requested": model,
                    "grading_status": "pending_human_review",
                }
            )
            (home / "config.toml").write_text(config, encoding="utf-8")
            record["config_sha256"] = sha(config.encode())
            record["cli_version"] = _run(
                [binary, "--version"], cwd=work, env=_safe_env(home)
            ).stdout.strip()
            report = isolation_probe(binary, home, work)
            record["isolation"] = report
            artifacts["isolation.json"] = json_bytes(report)
            events.append({"type": "harness.isolation", "report": report})
            if not report["passed"]:
                raise CodexError(
                    "Isolamento do host não comprovado; tentativa bloqueada antes da inferência."
                )
            _copy_auth(home)
            policy = SandboxPolicy.load()
            if python_enabled:
                DockerBackend(policy).locked_image()
            public = {
                "files": {k: base64.b64encode(v).decode() for k, v in case.files.items()},
                "python_enabled": python_enabled,
                "required_artifacts": list(case.required_artifacts),
                "sandbox_policy": policy.model_dump(),
            }
            (work / "public_inputs.json").write_bytes(json_bytes(public))
            prompt = candidate_prompt(case, python_enabled)
            artifacts.update(
                {"prompt.txt": prompt.encode(), "public_inputs.json": json_bytes(public)}
            )
            record["public_manifest"] = {
                k: {"sha256": sha(v), "bytes": len(v)} for k, v in artifacts.items()
            }
            record["workspace_manifest"] = record["public_manifest"]
            schema = {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            }
            schema_path = work / "answer_schema.json"
            schema_path.write_bytes(json_bytes(schema))
            output = work / "final.json"
            command = [
                binary,
                "exec",
                "--strict-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--ephemeral",
                "--json",
                "--color",
                "never",
                "--model",
                model,
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(output),
                "-",
            ]
            record["inference_started"] = True
            try:
                code, cli_events, stderr, reason = _stream_exec(
                    command, prompt, work=work, env=_safe_env(home), timeout=timeout, on_event=None
                )
            finally:
                if python_enabled:
                    try:
                        cleanup = _cleanup_containers(home)
                    except (OSError, ValueError, CodexError, subprocess.SubprocessError) as exc:
                        cleanup = {"passed": False, "error": str(exc)}
                    record["container_cleanup"] = cleanup
                    artifacts["container_cleanup.json"] = json_bytes(cleanup)
                try:
                    _collect_tool_audit(home, case, record, artifacts)
                except (OSError, ValueError, TypeError, AttributeError, CodexError) as exc:
                    record["audit_error"] = str(exc)
            events.extend(cli_events)
            artifacts["events.jsonl"] = b"".join(
                json.dumps(e, ensure_ascii=False, allow_nan=False).encode() + b"\n" for e in events
            )
            artifacts["stderr.txt"] = stderr.encode()
            record.update(exit_code=code, termination_reason=reason)
            completed = [e for e in events if e.get("type") == "turn.completed"]
            record["usage"] = completed[-1].get("usage") if completed else None
            if output.exists():
                with output.open("rb") as source:
                    raw_answer = source.read(MAX_TRANSCRIPT_BYTES + 1)
                if len(raw_answer) > MAX_TRANSCRIPT_BYTES:
                    raise CodexError("Resposta final excedeu o limite de captura.")
                artifacts["final.json"] = raw_answer
                decoded_answer = json.loads(raw_answer)
                if (
                    not isinstance(decoded_answer, dict)
                    or set(decoded_answer) != {"answer"}
                    or not isinstance(decoded_answer["answer"], str)
                ):
                    raise CodexError(
                        "Resposta final fora do esquema; audit e entregas preservados."
                    )
                record["response_text"] = decoded_answer["answer"]
            missing = set(case.required_artifacts) - set(artifacts)
            cleaned = record.get("container_cleanup", {}).get("passed", not python_enabled)
            if (
                code == 0
                and completed
                and record["response_text"]
                and not missing
                and not reason
                and cleaned
                and not record.get("audit_error")
            ):
                record["status"] = "submitted_ungraded"
            else:
                record["error"] = (
                    f"Execução incompleta: exit={code}, missing={sorted(missing)}, termination={reason}."
                )
    except (
        CodexError,
        SandboxError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        if not record["inference_started"]:
            record["status"] = "blocked"
        events.append(
            {
                "type": "harness.failure",
                "error": record["error"],
                "inference_started": record["inference_started"],
            }
        )
    record["latency_seconds"] = time.monotonic() - started
    artifacts["attempt.json"] = json_bytes(record)
    return record, events, artifacts


def run_pilot(
    cases: list[PublicCase],
    *,
    db=DEFAULT_DB,
    model=DEFAULT_MODEL,
    python_enabled=False,
    timeout=180,
    reproduction_command=None,
    runtime="native",
    experiment_id=None,
    stop_on_failure=False,
    inter_item_seconds=0,
) -> dict:
    from tcc_benchmark.agent_store import AgentStore

    if runtime not in {"native", "docker"}:
        raise CodexError("Runtime deve ser native ou docker.")
    if experiment_id is not None and not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", experiment_id):
        raise CodexError("Identificador de experimento inválido.")
    if not cases or len(cases) > 5 or not re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,120}", model):
        raise CodexError("Piloto limitado a cinco casos e identificador explícito de modelo.")
    if len({case.condition for case in cases}) != 1:
        raise CodexError("Uma rodada deve manter a mesma condição para todos os itens.")
    if not 0 <= inter_item_seconds <= 120:
        raise CodexError("Intervalo entre itens fora do limite de 0 a 120 segundos.")
    db = Path(db)
    if db.is_symlink():
        raise CodexError("O banco de agentes não pode ser um symlink.")
    if db.exists():
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        if tables and not {
            "agent_runs",
            "agent_attempts",
            "agent_events",
            "agent_artifacts",
        }.issubset(tables):
            raise CodexError(
                "Banco existente não é de agentes; resultados históricos são protegidos."
            )
    run_id = (
        "codex-dev-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    report = {
        "run_id": run_id,
        "started_at": now(),
        "status": "running",
        "model_id": model,
        "dataset_id": cases[0].dataset_id,
        "dataset_version": cases[0].dataset_version,
        "harness": "codex_cli_restricted_mcp"
        if runtime == "native"
        else "codex_cli_linux_controller_host_mcp",
        "runtime": runtime,
        "condition": cases[0].condition,
        "python_enabled": python_enabled,
        "note": "Piloto de infraestrutura; rascunhos sem aprovação ou score financeiro.",
        "cost_usd": None,
        "cost_brl": None,
        "scoring_status": "pending_human_review",
        "planned_items": [case.item_id for case in cases],
        "cli_binary": codex_executable() if runtime == "native" else "container:codex-cli",
        "reproduction_command": reproduction_command,
    }
    attempts = []
    if experiment_id is not None:
        report["experiment_id"] = experiment_id
    with AgentStore(Path(db)) as store:
        store.create_run(report)
        execute_case = run_case
        if runtime == "docker":
            from tcc_benchmark.codex_docker import run_case as execute_case
        for case_index, case in enumerate(cases):
            record, events, artifacts = execute_case(
                case, model=model, python_enabled=python_enabled, timeout=timeout
            )
            record["run_id"] = run_id
            store.save_attempt(record)
            for event in events:
                store.append_event(record["attempt_id"], event)
            for name, content in artifacts.items():
                media = "application/json" if name.endswith((".json", ".jsonl")) else "text/plain"
                store.save_artifact(record["attempt_id"], name, content, media)
            attempts.append(record)
            if stop_on_failure and record["status"] != "submitted_ungraded":
                break
            if record["status"] in {"error", "blocked"} and not record.get("isolation", {}).get(
                "passed"
            ):
                break
            if inter_item_seconds and case_index + 1 < len(cases):
                time.sleep(inter_item_seconds)
        successes = sum(a["status"] == "submitted_ungraded" for a in attempts)
        update = {
            "status": "completed" if successes == len(cases) else "failed",
            "finished_at": now(),
            "attempt_count": len(attempts),
            "submitted_count": successes,
            "planned_count": len(cases),
        }
        if runtime == "docker" and attempts:
            version = attempts[0].get("controller_image", {}).get("cli_version")
            if version:
                update["cli_binary"] = f"container:codex-cli-{version}"
        store.finish_run(run_id, update)
    return report | update | {"attempts": attempts}


def export_run(db: Path, run_id: str, destination: Path) -> Path:
    """Publish a new immutable audit bundle without copying auth or answer keys."""
    from tcc_benchmark.agent_store import AgentStore

    if destination.exists() or destination.is_symlink():
        raise CodexError("O destino da exportação deve ser uma pasta nova.")
    with AgentStore(db, read_only=True) as store:
        runs = [r for r in store.list_runs() if r["run_id"] == run_id]
        if len(runs) != 1:
            raise CodexError("Rodada de agentes ausente.")
        attempts = store.list_attempts(run_id)
        contents = {"run.json": json_bytes(runs[0]), "attempts.json": json_bytes(attempts)}
        for index, attempt in enumerate(attempts, start=1):
            key = attempt["attempt_id"]
            contents[f"attempt_{index}/events.jsonl"] = b"".join(
                json.dumps(event, ensure_ascii=False, allow_nan=False).encode() + b"\n"
                for event in store.list_events(key)
            )
            for artifact in store.list_artifacts(key):
                contents[f"attempt_{index}/artifacts/{artifact['name']}"] = store.read_artifact(
                    key, artifact["name"]
                )
    contents["manifest.json"] = json_bytes(
        {
            "run_id": run_id,
            "exported_at": now(),
            "files": {
                name: {"sha256": sha(value), "bytes": len(value)}
                for name, value in contents.items()
            },
            "note": "Respostas e ferramentas de desenvolvimento; qualidade pendente de revisão. Sem credenciais ou gabaritos.",
        }
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in contents.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return destination
