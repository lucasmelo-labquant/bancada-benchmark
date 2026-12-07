from __future__ import annotations

import base64
import copy
import json
import subprocess
import tomllib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from tcc_benchmark import fair_execution as fair


@pytest.fixture(params=[fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL, fair.REFERENCES_SOL61_LOW_PROTOCOL],
                ids=["medium", "sol61-low-dev", "references-low-dev"])
def protocol_path(request):
    return request.param


@pytest.fixture
def bundle():
    return {
        "schema_version": 1,
        "dataset_id": "public-fixture",
        "dataset_version": "1",
        "items": [
            {
                "item_id": f"I{i}",
                "version": "1",
                "question": f"Calcule juros do contrato {i}.",
                "case_data": "principal=100; taxa=0.1; prazo=1",
                "public_files": {"contrato.txt": "Dados particulares publicos: 100"},
                "c1_reference_ids": ["r1"],
            }
            for i in (1, 2)
        ],
        "references": [
            {
                "reference_id": "r1",
                "title": "Juros",
                "source_url": "https://example.org/juros",
                "text": "Juros simples do contrato: principal vezes taxa vezes prazo.",
            },
            {
                "reference_id": "r2",
                "title": "Sem vinculo",
                "source_url": "https://example.org/outra",
                "text": "Texto sem correspondencia.",
            },
        ],
    }


@pytest.fixture
def pins(monkeypatch, tmp_path):
    paths = {k: tmp_path / (k + "_image.json") for k in ("python", "codex")}
    values = {
        "python": {"image_id": "sha256:" + "1" * 64, "reference": "python:3.13-slim"},
        "codex": {"image_id": "sha256:" + "2" * 64, "cli_version": "0.163.0"},
    }
    for key, path in paths.items():
        path.write_bytes(fair.encoded(values[key]))
    monkeypatch.setattr(fair, "LOCKS", paths)
    monkeypatch.setattr(fair, "OUTPUT_ROOT", tmp_path / "fair_runs")
    return values


@pytest.fixture(autouse=True)
def no_process_or_credentials(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "No Docker/process launch, credentials or inference is permitted in these tests"
        )

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr("tcc_benchmark.secrets.get_secret", forbidden)
    monkeypatch.setattr("tcc_benchmark.codex_cli._copy_auth", forbidden)


def make_plan(bundle, **kwargs):
    return fair.prepare(bundle, round_id=kwargs.pop("round_id", "round1"), **kwargs)


def public_case(bundle, plan, condition="C0", index=0):
    return fair._case(bundle, bundle["items"][index], condition, plan["protocol"])


def rpc(name, arguments, request_id=1):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def tool_response(name, arguments):
    return {
        "id": "offline",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
    }


class FakeClient:
    def __init__(self, responses=None):
        self.responses = iter(
            responses
            if responses is not None
            else [
                tool_response("python", {"code": "print(2)"}),
                tool_response("submit_artifacts", {"files": {"response.md": "Resposta: 2."}}),
            ]
        )
        self.requests, self.options = [], []
        self.chat = SimpleNamespace(completions=self)
        self.closed = False

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        raw = next(self.responses)
        return SimpleNamespace(model_dump=lambda **kw: copy.deepcopy(raw))

    def close(self):
        self.closed = True


@pytest.fixture
def transport(monkeypatch, tmp_path, pins):
    """Run the REAL run_case functions and tool server; replace only external I/O."""
    observed = SimpleNamespace(codex=[], python=[], servers=[], modules=[])
    original_loader = fair._private_module

    class FakeBackend:
        def __init__(self, policy, audit_dir=None):
            self.policy = policy
            self.prefix = ["offline-docker"]

        def locked_image(self, **kwargs):
            return pins["python"]

        def _cli(self, args, **kwargs):
            return ""

        def execute(self, code, public, worker, files, timeout):
            observed.python.append(
                {
                    "code": code,
                    "files": {p.name: p.read_bytes() for p in public.iterdir()},
                    "policy": self.policy.model_dump(),
                    "timeout": timeout,
                    "public": public,
                    "worker": worker,
                    "snapshot": copy.deepcopy(files),
                }
            )
            return {
                "status": "ok",
                "exit_code": 0,
                "stdout": "2\n",
                "stderr": "",
                "output_truncated": False,
                "files": {},
                "python_version": "3.13.1",
                "image_id": pins["python"]["image_id"],
            }

    def loader(name):
        module = original_loader(name)
        observed.modules.append(module)
        if name == "codex_tool_server":
            module.TrackedDockerBackend = FakeBackend
            original_init = module.CodexToolServer.__init__

            def init(self, *args, **kwargs):
                original_init(self, *args, **kwargs)
                observed.servers.append(self)

            module.CodexToolServer.__init__ = init
        elif name == "fireworks_agent":
            module.cleanup_journal = lambda audit: {"confirmed": True, "containers": []}
        elif name == "codex_docker":
            module.DockerBackend = FakeBackend
            module.locked_image = lambda backend: pins["codex"]
            module.isolation_probe = lambda *args: {"passed": True}
            module.controller_trust = lambda work: {"verification_enabled": True}
            module._copy_auth = lambda home: (home / "auth.json").write_text("{}", encoding="utf-8")
            module.sync_refreshed_auth = lambda *args: "unchanged"
            module.remove_controller = lambda *args: None
            module._cleanup_containers = lambda home: {"passed": True, "containers": []}

            @contextmanager
            def workspace(prefix):
                with TemporaryDirectory(prefix=prefix, dir=tmp_path) as folder:
                    yield Path(folder)

            module.temporary_workspace = workspace
            active = []

            class Broker:
                def __init__(self, work, ipc, audit):
                    self.server = module.Bridge(work, audit_dir=audit)
                    self.errors, self.transport_retries = [], 0
                    active.append(self.server)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.server.close()

            module.FileBroker = Broker

            def stream(command, payload, *, work, timeout, **kwargs):
                transmitted = json.loads(payload)
                # Never retain even the fake private credential envelope.
                transmitted.pop("auth_json")
                observed.codex.append({**transmitted, "watchdog_timeout": timeout, "work": work})
                server = active[-1]
                server.handle_request(rpc("python", {"code": "print(2)"}))
                server.handle_request(
                    rpc("submit_artifacts", {"files": {"response.md": "Resposta: 2."}}, 2)
                )
                (work.parent / "ipc/final.json").write_text(
                    '{"answer":"Resposta: 2."}', encoding="utf-8"
                )
                return 0, [{"type": "turn.completed", "usage": {}}], "", None

            module._stream_exec = stream
        return module

    monkeypatch.setattr(fair, "_private_module", loader)
    monkeypatch.setattr(
        fair,
        "_python_preflight",
        lambda fw, plan: {
            "passed": True,
            "policy": plan["protocol"]["common"]["sandbox_policy"],
            "image": pins["python"],
        },
    )
    return observed


def test_prepare_is_read_only_deterministic_and_never_resolves_client(
    bundle, pins, monkeypatch, protocol_path
):
    monkeypatch.setattr(fair, "_bound_adapters", lambda *a: pytest.fail("adapter"))
    monkeypatch.setattr(fair, "_fireworks_client_factory", lambda: pytest.fail("credentials"))
    a = make_plan(bundle, conditions=fair.CONDITIONS, protocol_path=protocol_path)
    b = make_plan(bundle, conditions=fair.CONDITIONS, protocol_path=protocol_path)
    assert a == b
    assert len(a["cells"]) == 12
    result = fair.execute(
        a, bundle, protocol_path=protocol_path, client_factory=lambda: pytest.fail("factory")
    )
    assert result["inference_started"] is False
    assert not fair.OUTPUT_ROOT.exists()
    assert a["execution_authorized"] is False


def test_low_contract_only_changes_identity_and_codex_effort_and_preserves_defaults(bundle, pins):
    medium = fair.load_protocol()
    low = fair.load_protocol(fair.SOL61_LOW_PROTOCOL)
    assert fair.digest(medium) == fair.SUPPORTED_PROTOCOL_SHA256
    assert fair.digest(low) == fair.SUPPORTED_SOL61_LOW_PROTOCOL_SHA256
    assert len(fair.SUPPORTED_PROTOCOLS) == 3
    assert low["protocol_id"] == "fair_execution_sol61_low_development"
    assert low["native"]["codex"]["reasoning_effort"] == "low"
    normalized = copy.deepcopy(low)
    normalized["protocol_id"] = medium["protocol_id"]
    normalized["native"]["codex"]["reasoning_effort"] = "medium"
    assert normalized == medium
    default_plan = make_plan(bundle)
    low_plan = make_plan(bundle, protocol_path=fair.SOL61_LOW_PROTOCOL)
    assert default_plan["protocol"] == medium
    assert default_plan["providers"] == list(fair.PROVIDERS)
    assert default_plan["cells"] == low_plan["cells"]
    assert default_plan["runtime"] == low_plan["runtime"]
    assert default_plan["plan_sha256"] != low_plan["plan_sha256"]


@pytest.mark.parametrize("protocol_path", [fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL])
def test_conditions_vary_only_references_and_c2_queries_only_question(
    bundle, pins, monkeypatch, protocol_path
):
    from tcc_benchmark.retrieval import BM25Retriever

    queries = []
    search = BM25Retriever.search

    def capture(self, query, top_k):
        queries.append((query, top_k))
        return search(self, query, top_k)

    monkeypatch.setattr(BM25Retriever, "search", capture)
    plan = make_plan(bundle, conditions=fair.CONDITIONS, protocol_path=protocol_path)
    cases = [public_case(bundle, plan, condition) for condition in fair.CONDITIONS]
    assert len({c.origin_sha256 for c in cases}) == 1
    assert len({c.question for c in cases}) == 1
    assert len({c.global_instruction for c in cases}) == 1
    assert all(c.required_artifacts == ("response.md",) for c in cases)
    assert all(c.files["case_data.txt"] == cases[0].files["case_data.txt"] for c in cases)
    assert all(c.files["contrato.txt"] == cases[0].files["contrato.txt"] for c in cases)
    assert cases[0].files["references.json"] == b"[]"
    assert json.loads(cases[1].files["references.json"])[0]["reference_id"] == "r1"
    assert queries and all(
        q in [i["question"] for i in bundle["items"]] and k == 8 for q, k in queries
    )


@pytest.mark.parametrize(
    "private_field", ["answer", "gabarito", "rubric", "expected_evidence", "score"]
)
def test_private_material_is_rejected_not_projected_to_candidate(bundle, pins, private_field):
    bundle["items"][0][private_field] = "SECRET_GRADING_MARKER"
    with pytest.raises(fair.FairExecutionError, match="grading"):
        make_plan(bundle)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(version="2.0.0"),
        lambda p: p["common"].update(max_tool_calls=0),
        lambda p: p["native"]["fireworks"].update(max_tokens_per_turn=True),
        lambda p: p["native"]["codex"].update(model="substitute"),
        lambda p: p["native"]["codex"].update(reasoning_effort="high"),
        lambda p: p["native"]["codex"].update(
            reasoning_effort="low"
            if p["native"]["codex"]["reasoning_effort"] == "medium"
            else "medium"
        ),
        lambda p: p["native"]["codex"].update(max_tokens=65536),
        lambda p: p["native"]["codex"].update(controller_profile="other"),
        lambda p: p["native"]["codex"].update(cli_version="0.164.0"),
        lambda p: p["native"]["fireworks"].update(reasoning_effort="low"),
        lambda p: p.update(protocol_id="other"),
        lambda p: p.update(extra_setting=42),
    ],
)
def test_unsupported_version_parameter_and_limits_fail_closed(
    bundle, pins, tmp_path, change, protocol_path
):
    protocol = fair.load_protocol(protocol_path)
    change(protocol)
    path = tmp_path / "changed_protocol.json"
    path.write_bytes(fair.encoded(protocol))
    with pytest.raises(fair.FairExecutionError, match="version|parameter/limit"):
        make_plan(bundle, protocol_path=path)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(conditions=["C1"]),
        lambda p: p["cells"][0].update(condition="C2"),
        lambda p: p["protocol"]["common"].update(max_tool_calls=25),
        lambda p: p["runtime"]["sources"].update(fake="0" * 64),
    ],
)
def test_plan_changes_are_rejected_even_if_caller_rehashes(bundle, pins, change, protocol_path):
    plan = make_plan(bundle, protocol_path=protocol_path)
    change(plan)
    plan["plan_sha256"] = fair.digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair.validate_plan(plan, bundle, protocol_path=protocol_path)


def test_low_and_medium_plans_cannot_be_silently_substituted(bundle, pins):
    medium = make_plan(bundle)
    low = make_plan(bundle, protocol_path=fair.SOL61_LOW_PROTOCOL)
    fair.validate_plan(medium, bundle)
    fair.validate_plan(low, bundle, protocol_path=fair.SOL61_LOW_PROTOCOL)
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair.validate_plan(low, bundle)
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair.validate_plan(medium, bundle, protocol_path=fair.SOL61_LOW_PROTOCOL)
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair.execute(
            low,
            bundle,
            execute=True,
            authorization_sha256=low["plan_sha256"],
            output=fair.OUTPUT_ROOT / "round1",
            client_factory=lambda: pytest.fail("auth"),
        )
    with pytest.raises(fair.FairExecutionError, match="authorization"):
        fair.execute(
            low,
            bundle,
            execute=True,
            protocol_path=fair.SOL61_LOW_PROTOCOL,
            authorization_sha256=medium["plan_sha256"],
            output=fair.OUTPUT_ROOT / "round1",
            client_factory=lambda: pytest.fail("auth"),
        )
    assert not fair.OUTPUT_ROOT.exists()


def test_size_and_filename_limits_do_not_silently_clip(bundle, pins):
    bundle["items"][0]["public_files"]["oversize.txt"] = "x" * 65537
    with pytest.raises(fair.FairExecutionError, match="limit"):
        make_plan(bundle)
    bundle["items"][0]["public_files"] = {"protocol.txt": "hidden"}
    with pytest.raises(fair.FairExecutionError, match="Reserved"):
        make_plan(bundle)


def test_real_adapter_payloads_and_python_backend_are_common(
    bundle, pins, transport, tmp_path, protocol_path
):
    plan = make_plan(bundle, protocol_path=protocol_path)
    case = public_case(bundle, plan)
    client = FakeClient()
    records = []
    for provider in fair.PROVIDERS:
        cell = next(
            c for c in plan["cells"] if c["item_id"] == case.item_id and c["provider"] == provider
        )
        record, _events, artifacts = fair._dispatch(
            case, cell, plan, tmp_path / provider, client=client
        )
        assert record["status"] == "submitted_ungraded", record
        assert artifacts["response.md"] == b"Resposta: 2."
        assert fair._audit_attempt(case, cell, plan, record, artifacts)
        records.append(record)
    codex = transport.codex[0]
    request = client.requests[0]
    assert codex["prompt"] == request["messages"][0]["content"] == fair.candidate_prompt(case, True)
    assert codex["model"] == "gpt-6.1-sol"
    assert codex["timeout_seconds"] == 900
    assert (
        codex["watchdog_timeout"] == 920
    )  # Existing controller cleanup/transport grace, not equal wall time.
    config = tomllib.loads(codex["config_toml"])
    assert (
        config["model_reasoning_effort"] == plan["protocol"]["native"]["codex"]["reasoning_effort"]
    )
    assert config["forced_login_method"] == "chatgpt"
    assert config["cli_auth_credentials_store"] == "file"
    assert records[0]["billing_basis"] == "chatgpt_subscription"
    assert config["mcp_servers"]["tcc"]["enabled_tools"] == ["python", "submit_artifacts"]
    assert "code_mode = true" in codex["config_toml"]
    assert request["max_tokens"] == 65536 and request["reasoning_effort"] == "medium"
    assert request["seed"] == 42 and request["temperature"] == 0
    assert all(o["max_retries"] == 0 and 0 < o["timeout"] <= 180 for o in client.options)
    assert len(transport.python) == len(transport.servers) == 2
    for call in transport.python:
        assert call["files"] == case.files
        assert call["policy"] == plan["protocol"]["common"]["sandbox_policy"]
        assert 0 < call["timeout"] <= 10
        assert call["snapshot"] == {}
    assert transport.python[0]["public"] != transport.python[1]["public"]
    assert all("SECRET_GRADING_MARKER" not in json.dumps(r) for r in client.requests)


def test_private_low_binding_does_not_leak_into_medium_or_historical_module(
    bundle, pins, transport, tmp_path
):
    from tcc_benchmark import codex_docker

    original = codex_docker.controller_config
    baseline = original()
    configurations = []
    for path in (fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL, fair.PROTOCOL):
        plan = make_plan(bundle, providers=("codex",), protocol_path=path)
        for index, cell in enumerate(plan["cells"]):
            case = public_case(bundle, plan, index=index)
            record, _, artifacts = fair._dispatch(case, cell, plan, tmp_path)
            assert fair._audit_attempt(case, cell, plan, record, artifacts)
            assert artifacts["config.toml"].decode() == transport.codex[-1]["config_toml"]
            configurations.append(tomllib.loads(transport.codex[-1]["config_toml"]))
    assert [c["model_reasoning_effort"] for c in configurations] == [
        "medium",
        "medium",
        "low",
        "low",
        "medium",
        "medium",
    ]
    for config in configurations:
        config["model_reasoning_effort"] = "medium"
    assert all(config == tomllib.loads(baseline) for config in configurations)
    assert codex_docker.controller_config is original
    assert original() == baseline
    modules = [
        m for m in transport.modules if m.__name__.startswith("tcc_benchmark._fair_codex_docker")
    ]
    assert len({id(m) for m in modules}) == len(modules)
    assert len({c["work"] for c in transport.codex}) == 6


def test_real_fireworks_fresh_messages_sessions_and_context_per_item(
    bundle, pins, transport, tmp_path
):
    plan = make_plan(bundle, providers=("fireworks",))
    contexts, first_messages = [], []
    for index, cell in enumerate(plan["cells"]):
        client = FakeClient()
        record, _, _ = fair._dispatch(
            public_case(bundle, plan, index=index), cell, plan, tmp_path / "audit", client=client
        )
        contexts.append(record["context_id"])
        first_messages.append(client.requests[0]["messages"])
    assert len(set(contexts)) == 2
    assert all(len(messages) == 1 and messages[0]["role"] == "user" for messages in first_messages)
    assert len({id(s) for s in transport.servers}) == 2
    assert transport.python[0]["public"] != transport.python[1]["public"]
    assert transport.servers[0].public_files != transport.servers[1].public_files or (
        first_messages[0] != first_messages[1]
    )


def test_real_codex_context_and_workspace_are_fresh_per_item(bundle, pins, transport, tmp_path):
    plan = make_plan(bundle, providers=("codex",))
    names = []
    for index, cell in enumerate(plan["cells"]):
        record, _, _ = fair._dispatch(public_case(bundle, plan, index=index), cell, plan, tmp_path)
        names.append(record["controller_name"])
    assert len(set(names)) == 2
    assert transport.codex[0]["work"] != transport.codex[1]["work"]
    assert len({id(s) for s in transport.servers}) == 2


def test_server_enforces_shared_calls_bytes_and_python_limits(bundle, pins, transport, tmp_path):
    plan = make_plan(bundle)
    _, server_class, servers = fair._bindings(plan)
    case = public_case(bundle, plan)
    work = tmp_path / "public"
    work.mkdir()
    config = {
        "files": {n: base64.b64encode(b).decode() for n, b in case.files.items()},
        "python_enabled": True,
        "required_artifacts": ["response.md"],
        "sandbox_policy": plan["protocol"]["common"]["sandbox_policy"],
    }
    (work / "public_inputs.json").write_bytes(fair.encoded(config))
    server = server_class(work, audit_dir=tmp_path / "audit")
    try:
        for _ in range(7):
            server.handle_request(rpc("python", {"code": "print(2)"}))
        assert server.python_calls == len(transport.python) == 6
        assert "budget exhausted" in server.events[-1]["result"]["stderr"]
        for _ in range(17):
            server.handle_request(rpc("submit_artifacts", {"files": {"response.md": "ok"}}))
        with pytest.raises(fair.FairExecutionError, match="tool call limit"):
            server.handle_request(rpc("python", {"code": "print(3)"}))
        assert len(transport.python) == 6
        with pytest.raises(fair.FairExecutionError, match="request byte"):
            server.handle_request(rpc("python", {"code": "x" * 100000}))
        with pytest.raises(fair.FairExecutionError, match="Plain final"):
            server._submit({"files": {"response.md": "plain prose"}})
    finally:
        server.close()
    assert len(servers) == 1


def test_existing_docker_backend_builds_real_isolation_args_without_launch(bundle, pins, tmp_path):
    from tcc_benchmark.python_sandbox import DockerBackend, SandboxPolicy

    backend = object.__new__(DockerBackend)
    backend.policy = SandboxPolicy(**make_plan(bundle)["protocol"]["common"]["sandbox_policy"])
    args = backend.create_args(
        "tcc-python-" + "a" * 32,
        tmp_path / "public",
        tmp_path / "worker.py",
        pins["python"]["image_id"],
    )
    assert args[args.index("--network") + 1] == "none"
    assert args[args.index("--memory") + 1] == "512m"
    assert args[args.index("--cpus") + 1] == "1.0"
    assert args[args.index("--pull") + 1] == "never"
    assert "--read-only" in args and "ALL" in args
    assert "--env" not in args and "docker.sock" not in " ".join(args)


def test_plain_final_is_not_promoted_and_failure_is_preserved(bundle, pins, transport, tmp_path):
    plan = make_plan(bundle, providers=("fireworks",))
    client = FakeClient(
        [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Prosa sem artefato"},
                    }
                ]
            }
        ]
    )
    record, _, artifacts = fair._dispatch(
        public_case(bundle, plan), plan["cells"][0], plan, tmp_path / "audit", client=client
    )
    assert record["status"] == "error"
    assert "response.md" not in artifacts
    assert len(client.requests) == 1
    assert record["quality_score"] is None


@pytest.mark.parametrize("mutation", ["policy", "prompt", "native_request", "model"])
def test_receipt_rejects_actual_payload_or_limit_drift(bundle, pins, transport, tmp_path, mutation):
    plan = make_plan(bundle, providers=("fireworks",))
    case, cell = public_case(bundle, plan), plan["cells"][0]
    record, _, artifacts = fair._dispatch(case, cell, plan, tmp_path / "audit", client=FakeClient())
    if mutation == "policy":
        config = json.loads(artifacts["public_inputs.json"])
        config["sandbox_policy"]["max_calls"] = 20
        artifacts["public_inputs.json"] = fair.encoded(config)
    elif mutation == "prompt":
        artifacts["prompt.txt"] += b"unplanned instruction"
    elif mutation == "model":
        record["model_requested"] = "substitute"
    else:
        request = json.loads(artifacts["request_00.json"])
        request["max_tokens"] = 1024
        artifacts["request_00.json"] = fair.encoded(request)
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair._audit_attempt(case, cell, plan, record, artifacts)


@pytest.mark.parametrize("mutation", ["effort", "missing", "duplicate", "auth", "tools"])
def test_codex_receipt_checks_actual_config_not_declared_effort(
    bundle, pins, transport, tmp_path, protocol_path, mutation
):
    plan = make_plan(bundle, providers=("codex",), protocol_path=protocol_path)
    case, cell = public_case(bundle, plan), plan["cells"][0]
    record, _, artifacts = fair._dispatch(case, cell, plan, tmp_path)
    effort = plan["protocol"]["native"]["codex"]["reasoning_effort"]
    record["reasoning_effort"] = effort  # Metadata alone must never certify the actual payload.
    config = artifacts["config.toml"].decode()
    if mutation == "effort":
        other = "medium" if effort == "low" else "low"
        config = config.replace(
            f'model_reasoning_effort = "{effort}"', f'model_reasoning_effort = "{other}"'
        )
    elif mutation == "missing":
        artifacts.pop("config.toml")
    elif mutation == "duplicate":
        config = 'model_reasoning_effort = "high"\n' + config
    elif mutation == "auth":
        config = config.replace('forced_login_method = "chatgpt"', 'forced_login_method = "api"')
    else:
        config = config.replace(
            '["python", "submit_artifacts"]', '["python", "submit_artifacts", "shell"]'
        )
    if mutation != "missing":
        artifacts["config.toml"] = config.encode()
    with pytest.raises(fair.FairExecutionError, match="config/reasoning effort mismatch"):
        fair._audit_attempt(case, cell, plan, record, artifacts)


def test_image_change_blocks_before_auth_or_inference(bundle, pins):
    plan = make_plan(bundle)
    changed = {**pins["python"], "image_id": "sha256:" + "3" * 64}
    fair.LOCKS["python"].write_bytes(fair.encoded(changed))
    with pytest.raises(fair.FairExecutionError, match="mismatch"):
        fair.execute(
            plan,
            bundle,
            execute=True,
            authorization_sha256=plan["plan_sha256"],
            client_factory=lambda: pytest.fail("auth"),
            output=fair.OUTPUT_ROOT / "round1",
        )
    assert not fair.OUTPUT_ROOT.exists()


def test_execute_guards_fail_before_client_resolution_or_output(bundle, pins, monkeypatch):
    plan = make_plan(bundle)
    factory = lambda: pytest.fail("credentials")
    with pytest.raises(fair.FairExecutionError, match="authorization"):
        fair.execute(plan, bundle, execute=True, client_factory=factory)
    with pytest.raises(fair.FairExecutionError, match="new fair-run"):
        fair.execute(
            plan,
            bundle,
            execute=True,
            authorization_sha256=plan["plan_sha256"],
            output=fair.ROOT / "data/local/historical",
            client_factory=factory,
        )
    with pytest.raises(fair.FairExecutionError, match="requirement"):
        fair.execute(
            plan,
            bundle,
            execute=True,
            authorization_sha256=plan["plan_sha256"],
            output=fair.OUTPUT_ROOT / "round1",
            client_factory=factory,
            requirements=["equal_native_token_budget"],
        )
    assert not fair.OUTPUT_ROOT.exists()


def execute_fixture(bundle, plan, clients, *, protocol_path=fair.PROTOCOL):
    return fair.execute(
        plan,
        bundle,
        execute=True,
        authorization_sha256=plan["plan_sha256"],
        output=fair.OUTPUT_ROOT / plan["round_id"],
        client_factory=lambda: clients.append(FakeClient()) or clients[-1],
        protocol_path=protocol_path,
    )


def test_prospective_round_receipts_verification_and_no_resume(
    bundle, pins, transport, protocol_path
):
    plan = make_plan(bundle, protocol_path=protocol_path)
    clients = []
    result = execute_fixture(bundle, plan, clients, protocol_path=protocol_path)
    assert result["completed"] and result["attempted"] == 4
    assert all(c.closed for c in clients)
    receipts = fair.verify_run(fair.OUTPUT_ROOT / "round1")
    assert len(receipts) == 4 and all(r["procedural_verified"] for r in receipts)
    assert all(r["protocol_id"] == plan["protocol"]["protocol_id"] for r in receipts)
    assert all(r["protocol_version"] == "1.0.0" for r in receipts)
    with pytest.raises(FileExistsError):
        execute_fixture(bundle, plan, clients, protocol_path=protocol_path)
    artifact = fair.OUTPUT_ROOT / "round1/cell_0000/raw/response.md"
    artifact.write_bytes(b"tampered")
    with pytest.raises(fair.FairExecutionError, match="hash"):
        fair.verify_run(fair.OUTPUT_ROOT / "round1")


@pytest.mark.parametrize("mutation", ["effort", "protocol_id", "protocol_version"])
def test_offline_verification_rechecks_low_receipt_and_config(bundle, pins, transport, mutation):
    bundle["items"] = bundle["items"][:1]
    path = fair.SOL61_LOW_PROTOCOL
    plan = make_plan(bundle, providers=("codex",), protocol_path=path)
    assert execute_fixture(bundle, plan, [], protocol_path=path)["completed"]
    output = fair.OUTPUT_ROOT / "round1"
    folder = output / "cell_0000"
    receipt_path = folder / "receipt.json"
    receipt = fair.read_json(receipt_path)
    if mutation == "effort":
        config_path = folder / "raw/config.toml"
        config = config_path.read_bytes().replace(
            b'model_reasoning_effort = "low"', b'model_reasoning_effort = "medium"'
        )
        config_path.write_bytes(config)
        receipt["artifact_sha256"]["config.toml"] = fair._bytes_sha(config)
    elif mutation == "protocol_id":
        receipt["protocol_id"] = fair.load_protocol()["protocol_id"]
    else:
        receipt["protocol_version"] = "2.0.0"
    receipt_path.write_bytes(fair.encoded(receipt))
    with pytest.raises(fair.FairExecutionError, match="mismatch|Invalid fair receipt"):
        fair.verify_run(output)


def test_versioned_model_comparison_and_explicit_reference_contrast(bundle, pins, transport):
    bundle["items"] = bundle["items"][:1]
    for rid, provider, condition in (
        ("gpt", "codex", "C0"),
        ("ds", "fireworks", "C0"),
        ("ds_c1", "fireworks", "C1"),
    ):
        plan = make_plan(bundle, round_id=rid, providers=(provider,), conditions=(condition,))
        assert execute_fixture(bundle, plan, [])["completed"]
    result = fair.compare_runs(fair.OUTPUT_ROOT / "gpt", fair.OUTPUT_ROOT / "ds")
    assert result["procedural_equivalence"] and result["execution_verified"]
    assert not result["identical_harness"] and not result["equal_native_token_budget"]
    with pytest.raises(fair.FairExecutionError, match="Different condition"):
        fair.compare_runs(fair.OUTPUT_ROOT / "gpt", fair.OUTPUT_ROOT / "ds_c1")
    assert fair.compare_runs(
        fair.OUTPUT_ROOT / "gpt", fair.OUTPUT_ROOT / "ds_c1", reference_contrast=True
    )["reference_contrast"]
    with pytest.raises(fair.FairExecutionError, match="not enforceable"):
        fair.compare_runs(
            fair.OUTPUT_ROOT / "gpt", fair.OUTPUT_ROOT / "ds", requirements=["identical_harness"]
        )


@pytest.mark.parametrize("reference_contrast", [False, True])
def test_low_and_medium_runs_are_not_comparable_even_with_reference_contrast(
    bundle, pins, transport, reference_contrast
):
    bundle["items"] = bundle["items"][:1]
    for name, path in (("medium", fair.PROTOCOL), ("low", fair.SOL61_LOW_PROTOCOL)):
        plan = make_plan(bundle, round_id=name, providers=("codex",), protocol_path=path)
        assert execute_fixture(bundle, plan, [], protocol_path=path)["completed"]
    with pytest.raises(fair.FairExecutionError, match="Different protocol"):
        fair.compare_runs(
            fair.OUTPUT_ROOT / "medium",
            fair.OUTPUT_ROOT / "low",
            reference_contrast=reference_contrast,
        )


def test_historical_results_cannot_be_reclassified(bundle, pins, tmp_path):
    historical = {"run_id": "old", "harness": "fireworks_chat_tools_python_v1", "attempts": []}
    with pytest.raises(fair.FairExecutionError, match="Historical"):
        fair.validate_plan(historical, bundle)
    with pytest.raises(fair.FairExecutionError, match="Historical"):
        fair.equivalence_capabilities(historical)
    with pytest.raises(fair.FairExecutionError, match="historical"):
        fair.compare_runs(historical, historical)
    assert not list(tmp_path.rglob("*.sqlite3"))


@pytest.mark.parametrize("protocol_path", [None, fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL])
def test_cli_dry_run_and_authenticated_factory_only_in_execute(
    bundle, pins, tmp_path, monkeypatch, capsys, protocol_path
):
    input_path = tmp_path / "public.json"
    input_path.write_bytes(fair.encoded(bundle))
    args = ["--input", str(input_path), "--round-id", "cli"]
    if protocol_path is not None:
        args += ["--protocol", str(protocol_path)]
    monkeypatch.setattr(fair, "_fireworks_client_factory", lambda: pytest.fail("dry auth"))
    assert fair.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["schema"] == "fair_execution_plan_v1"
    assert plan["protocol"] == fair.load_protocol(protocol_path or fair.PROTOCOL)
    plan_path = tmp_path / "plan.json"
    plan_path.write_bytes(fair.encoded(plan))
    calls = []

    def authenticated():
        calls.append("factory")
        return FakeClient()

    def capture_execute(plan, bundle, **kwargs):
        assert kwargs["execute"] is True
        assert kwargs["authorization_sha256"] == plan["plan_sha256"]
        assert kwargs["client_factory"] is authenticated
        assert kwargs["protocol_path"] == (protocol_path or fair.PROTOCOL)
        return {"offline_contract_only": True}

    monkeypatch.setattr(fair, "_fireworks_client_factory", authenticated)
    monkeypatch.setattr(fair, "execute", capture_execute)
    assert (
        fair.main(
            args
            + [
                "--execute",
                "--plan",
                str(plan_path),
                "--authorize-plan-sha256",
                plan["plan_sha256"],
            ]
        )
        == 0
    )
    assert calls == []  # Only wiring is tested; no auth/client is instantiated.


def test_cli_protocol_reaches_both_real_adapters_offline(
    bundle, pins, transport, tmp_path, monkeypatch, capsys, protocol_path
):
    bundle["items"] = bundle["items"][:1]
    input_path, plan_path = tmp_path / "public.json", tmp_path / "plan.json"
    input_path.write_bytes(fair.encoded(bundle))
    args = ["--input", str(input_path), "--round-id", "cli", "--protocol", str(protocol_path)]
    assert fair.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    plan_path.write_bytes(fair.encoded(plan))
    clients = []
    monkeypatch.setattr(
        fair, "_fireworks_client_factory", lambda: clients.append(FakeClient()) or clients[-1]
    )
    output = fair.OUTPUT_ROOT / "cli"
    assert (
        fair.main(
            args
            + [
                "--plan",
                str(plan_path),
                "--execute",
                "--authorize-plan-sha256",
                plan["plan_sha256"],
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["completed"]
    assert len(fair.verify_run(output)) == 2
    assert len(transport.codex) == len(clients) == 1
    assert clients[0].closed
    assert (
        tomllib.loads(transport.codex[0]["config_toml"])["model_reasoning_effort"]
        == plan["protocol"]["native"]["codex"]["reasoning_effort"]
    )
    assert clients[0].requests[0]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("selected", [None, fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL])
def test_cli_refuses_saved_plan_from_another_protocol_before_execution(
    bundle, pins, tmp_path, monkeypatch, capsys, selected
):
    saved = fair.PROTOCOL if selected == fair.SOL61_LOW_PROTOCOL else fair.SOL61_LOW_PROTOCOL
    plan = make_plan(bundle, protocol_path=saved)
    input_path, plan_path = tmp_path / "public.json", tmp_path / "plan.json"
    input_path.write_bytes(fair.encoded(bundle))
    plan_path.write_bytes(fair.encoded(plan))
    monkeypatch.setattr(fair, "execute", lambda *a, **kw: pytest.fail("execute"))
    args = [
        "--input",
        str(input_path),
        "--round-id",
        "round1",
        "--plan",
        str(plan_path),
        "--execute",
        "--authorize-plan-sha256",
        plan["plan_sha256"],
    ]
    if selected is not None:
        args += ["--protocol", str(selected)]
    assert fair.main(args) == 2
    assert "Saved plan differs" in capsys.readouterr().err
    assert not fair.OUTPUT_ROOT.exists()


def test_factory_reuses_existing_private_provider_convention(monkeypatch):
    from tcc_benchmark.providers import fireworks_provider

    sentinel = object()
    monkeypatch.setattr(
        fireworks_provider, "FireworksProvider", lambda: SimpleNamespace(client=sentinel)
    )
    assert fair._fireworks_client_factory() is sentinel
