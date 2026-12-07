"""Prospective, fail-closed procedural controls over the existing real adapters.

Planning is read-only and offline. No historical database is accepted. Private
module instances bind the protocol without mutating imported historical globals.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import stat
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

from .codex_cli import PublicCase, candidate_prompt
from .paths import ROOT
from .python_sandbox import SandboxPolicy

PROTOCOL = ROOT / "benchmark/protocols/fair_execution_v1.json"
SUPPORTED_PROTOCOL_SHA256 = "5eb0984ce7f4094b50ea054a36d0a93f0a725c406c9b0f4caa58dbcf99ac1024"
SOL61_LOW_PROTOCOL = ROOT / "benchmark/protocols/fair_execution_sol61_low_v1.json"
SUPPORTED_SOL61_LOW_PROTOCOL_SHA256 = (
    "18ae82e9fd0dca181ef4e4731c2bd64c49bc725cc3a9281250597a8dd9d164a0"
)
REFERENCES_SOL61_LOW_PROTOCOL = (
    ROOT / "benchmark/protocols/fair_execution_references_sol61_low_v1.json"
)
SUPPORTED_REFERENCES_SOL61_LOW_PROTOCOL_SHA256 = (
    "fc01bd1da009f57366bf0477820b37b3a56014f176010ce53941a847081b3e41"
)
SUPPORTED_PROTOCOLS = {
    SUPPORTED_PROTOCOL_SHA256: PROTOCOL,
    SUPPORTED_SOL61_LOW_PROTOCOL_SHA256: SOL61_LOW_PROTOCOL,
    SUPPORTED_REFERENCES_SOL61_LOW_PROTOCOL_SHA256: REFERENCES_SOL61_LOW_PROTOCOL,
}
OUTPUT_ROOT = ROOT / "data/local/fair_execution_v1"
PROVIDERS = ("codex", "fireworks")
CONDITIONS = ("C0", "C1", "C2")
IMPLEMENTATION_FILES = (
    "src/tcc_benchmark/fair_execution.py",
    "src/tcc_benchmark/codex_cli.py",
    "src/tcc_benchmark/codex_docker.py",
    "src/tcc_benchmark/fireworks_agent.py",
    "src/tcc_benchmark/codex_tool_server.py",
    "src/tcc_benchmark/python_sandbox.py",
    "src/tcc_benchmark/sandbox_worker.py",
    "src/tcc_benchmark/artifact_tasks.py",
    "src/tcc_benchmark/retrieval.py",
    "src/tcc_benchmark/schemas.py",
    "src/tcc_benchmark/paths.py",
    "src/tcc_benchmark/providers/fireworks_provider.py",
    "src/tcc_benchmark/secrets.py",
    "src/tcc_benchmark/tls.py",
    "benchmark/harness/codex_docker/Dockerfile.0.163.0",
    "benchmark/harness/codex_docker/bootstrap.mjs",
    "benchmark/harness/codex_docker/mcp_proxy.mjs",
)
LOCKS = {
    "python": ROOT / "data/runs/python_sandbox_image.json",
    "codex": ROOT / "data/local/codex_controllers/sol61-0.163.0/image.json",
}


class FairExecutionError(ValueError):
    pass


def encoded(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def _bytes_sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _require(ok, message):
    if not ok:
        raise FairExecutionError(message)


def _keys(value, required, optional=()):
    _require(isinstance(value, dict), "Expected an object, not a historical record/path")
    _require(
        set(required) <= set(value) <= set(required) | set(optional),
        "Unknown/missing parameter (private grading fields are forbidden)",
    )


def _text(value):
    _require(
        isinstance(value, str) and bool(value.strip()) and "\0" not in value,
        "Expected nonempty public UTF-8 text",
    )
    return value


def _identifier(value):
    _require(
        isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value),
        "Invalid identifier",
    )
    return value


def _regular(path: Path) -> bytes:
    info = path.lstat()
    _require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not path.is_symlink(),
        "Expected an independent regular file",
    )
    _require(info.st_size <= 32 * 1024 * 1024, "Input exceeds byte limit")
    return path.read_bytes()


def read_json(path: Path):
    def pairs(rows):
        result = {}
        for key, value in rows:
            _require(key not in result, "Duplicate JSON parameter")
            result[key] = value
        return result

    def constant(value):
        raise FairExecutionError("Non-finite JSON number")

    return json.loads(_regular(Path(path)), object_pairs_hook=pairs, parse_constant=constant)


def load_protocol(path: Path = PROTOCOL) -> dict:
    protocol = read_json(path)
    # Closed contracts, never a permissive settings overlay.
    # Low is development-only and must be selected explicitly for execution.
    _require(
        protocol.get("schema_version") == 1 and protocol.get("version") == "1.0.0",
        "Unsupported protocol version",
    )
    _require(
        digest(protocol) in SUPPORTED_PROTOCOLS,
        "Unsupported protocol parameter/limit; introduce a new version",
    )
    SandboxPolicy.model_validate(protocol["common"]["sandbox_policy"], strict=True)
    return protocol


def _runtime_snapshot(providers) -> dict:
    locks = {}
    for name, path in LOCKS.items():
        locks[name] = read_json(path) if path.exists() else None
        if locks[name] is not None:
            _require(
                re.fullmatch(r"sha256:[0-9a-f]{64}", locks[name].get("image_id", "")),
                "Image lock is not content-addressed",
            )
    return {
        "sources": {name: _bytes_sha(_regular(ROOT / name)) for name in IMPLEMENTATION_FILES},
        "packages": {
            name: importlib.metadata.version(name) for name in ("pydantic", "openai", "numpy")
        },
        "python_version": sys.version,
        "image_locks": locks,
    }


def _public_bundle(bundle) -> dict:
    _keys(bundle, ("schema_version", "dataset_id", "dataset_version", "items", "references"))
    _require(
        type(bundle["schema_version"]) is int and bundle["schema_version"] == 1,
        "Unsupported public bundle version",
    )
    _text(bundle["dataset_id"])
    _text(bundle["dataset_version"])
    _require(isinstance(bundle["items"], list) and bundle["items"], "No public items")
    _require(isinstance(bundle["references"], list), "Expected public references list")
    ids, refs = set(), {}
    for reference in bundle["references"]:
        _keys(reference, ("reference_id", "title", "source_url", "text"))
        rid = _identifier(reference["reference_id"])
        _require(rid not in refs, "Duplicate reference")
        for key in ("title", "text", "source_url"):
            _text(reference[key])
        _require(reference["source_url"].startswith("https://"), "Public source URL required")
        refs[rid] = reference
    for item in bundle["items"]:
        _keys(
            item,
            ("item_id", "version", "question", "case_data", "public_files", "c1_reference_ids"),
        )
        iid = _identifier(item["item_id"])
        _require(iid not in ids, "Duplicate public item")
        ids.add(iid)
        _text(item["version"])
        _text(item["question"])
        # case_data is explicit public text, not an arbitrary private corpus object.
        _require(isinstance(item["case_data"], str), "case_data must be explicit public text")
        _require(isinstance(item["public_files"], dict), "Expected public files object")
        names = {"case_data.txt", "references.json", "response.md", "protocol.txt"}
        for name, content in item["public_files"].items():
            from .codex_tool_server import _filename

            _filename(name)
            _require(name.casefold() not in names, "Reserved/ambiguous public filename")
            names.add(name.casefold())
            _require(isinstance(content, str), "Public files must be UTF-8 text, not host paths")
        selected = item["c1_reference_ids"]
        _require(
            isinstance(selected, list) and all(isinstance(r, str) for r in selected),
            "Invalid C1 bindings",
        )
        _require(
            len(set(selected)) == len(selected) and set(selected) <= refs.keys(),
            "Missing/duplicate C1 reference",
        )
    return copy.deepcopy(bundle)


def retrieval_query(item, mode):
    """Deterministic public query; C1 annotations cannot affect its text."""
    _require(mode in {"question", "question_and_public_data"}, "Unsupported retrieval query contract")
    check = copy.deepcopy(item)
    selected = check.get("c1_reference_ids")
    _require(
        isinstance(selected, list)
        and all(isinstance(r, str) for r in selected)
        and len(set(selected)) == len(selected),
        "Invalid C1 bindings in query input",
    )
    check["c1_reference_ids"] = []
    checked = _public_bundle({
        "schema_version": 1, "dataset_id": "public-query", "dataset_version": "1",
        "items": [check], "references": [],
    })["items"][0]
    if mode == "question":
        return checked["question"]
    values = [checked["question"]]
    if checked["case_data"]:
        values.append(checked["case_data"])
    values.extend(name + "\n" + text for name, text in sorted(checked["public_files"].items()))
    return "\n\n".join(values)


def _reference_index(bundle, protocol):
    from .retrieval import BM25Retriever, IndexedBM25Retriever

    settings = protocol["references"]
    implementation = (
        IndexedBM25Retriever if settings["retriever"] == "indexed_bm25" else BM25Retriever
    )
    return implementation([
        {"chunk_id": r["reference_id"], "document_id": r["reference_id"],
         "document_title": r["title"], "text": r["text"]}
        for r in bundle["references"]
    ], k1=settings["k1"], b=settings["b"])


def _select_references(bundle, item, condition, protocol, *, index=None):
    by_id = {r["reference_id"]: r for r in bundle["references"]}
    if condition == "C0":
        return []
    if condition == "C1":
        return [by_id[key] for key in item["c1_reference_ids"]]
    settings = protocol["references"]
    retriever = index if index is not None else _reference_index(bundle, protocol)
    # The historical profiles remain question-only, byte-for-byte in query content.
    query = retrieval_query(item, settings["query"]) if "query" in settings else item["question"]
    return [by_id[r.chunk_id] for r in retriever.search(query, settings["top_k"])]


def _case(bundle, item, condition, protocol, *, index=None, collection_sha256=None):
    references = _select_references(bundle, item, condition, protocol, index=index)
    _require(
        sum(len(r["text"]) for r in references) <= protocol["references"]["max_chars"],
        "Reference limit exceeded; no silent truncation",
    )
    base_files = {name: text.encode("utf-8") for name, text in item["public_files"].items()}
    base_files["case_data.txt"] = item["case_data"].encode("utf-8")
    base = {
        "question": item["question"],
        "files": {n: _bytes_sha(b) for n, b in base_files.items()},
        "instruction": protocol["instruction"],
        "item_version": item["version"],
        "dataset_id": bundle["dataset_id"],
        "dataset_version": bundle["dataset_version"],
    }
    files = {**base_files, "references.json": encoded(references)}
    policy = SandboxPolicy(**protocol["common"]["sandbox_policy"])
    _require(
        len(files) <= policy.max_files
        and all(len(b) <= policy.max_file_bytes for b in files.values())
        and sum(map(len, files.values())) <= policy.max_total_bytes,
        "Public file limit exceeded",
    )
    case = PublicCase(
        item_id=item["item_id"],
        version=item["version"],
        dataset_id=bundle["dataset_id"],
        dataset_version=bundle["dataset_version"],
        question=item["question"],
        files=files,
        required_artifacts=tuple(protocol["common"]["required_artifacts"]),
        origin_sha256=digest(base),
        condition=condition,
        context_record={
            "reference_ids": [r["reference_id"] for r in references],
            "reference_sha256": digest(references),
            "grading_material_provided": False,
        },
        global_instruction=protocol["instruction"],
    )
    if condition == "C2" and "query" in protocol["references"]:
        settings = protocol["references"]
        query = retrieval_query(item, settings["query"])
        case.context_record["retrieval"] = {
            "query_mode": settings["query"], "query_sha256": _bytes_sha(query.encode("utf-8")),
            "query_characters": len(query), "retriever": settings["retriever"],
            "k1": settings["k1"], "b": settings["b"], "top_k": settings["top_k"],
            "collection_sha256": collection_sha256 or digest(bundle["references"]),
        }
    prompt = candidate_prompt(case, True).encode("utf-8")
    _require(len(prompt) <= protocol["common"]["max_prompt_bytes"], "Prompt byte limit exceeded")
    return case


def prepare(
    bundle: dict,
    *,
    round_id: str,
    conditions=("C0",),
    providers=PROVIDERS,
    protocol_path: Path = PROTOCOL,
) -> dict:
    """Build a deterministic prospective plan; never start Docker, auth or inference."""
    _identifier(round_id)
    _require(
        conditions
        and len(set(conditions)) == len(conditions)
        and set(conditions) <= set(CONDITIONS),
        "Invalid/duplicate condition",
    )
    _require(
        providers and len(set(providers)) == len(providers) and set(providers) <= set(PROVIDERS),
        "Invalid/duplicate provider",
    )
    protocol, bundle = load_protocol(protocol_path), _public_bundle(bundle)
    index = (
        _reference_index(bundle, protocol)
        if "C2" in conditions and protocol["references"]["retriever"] == "indexed_bm25"
        else None
    )
    collection_sha256 = digest(bundle["references"]) if index is not None else None
    cells = []
    for item in bundle["items"]:
        for condition in conditions:
            case = _case(bundle, item, condition, protocol, index=index,
                         collection_sha256=collection_sha256)
            for provider in providers:
                cells.append(
                    {
                        "provider": provider,
                        "item_id": case.item_id,
                        "condition": condition,
                        "base_sha256": case.origin_sha256,
                        "prompt_sha256": _bytes_sha(candidate_prompt(case, True).encode("utf-8")),
                        "files_sha256": {n: _bytes_sha(b) for n, b in case.files.items()},
                        "reference_sha256": case.context_record["reference_sha256"],
                    }
                )
                if "retrieval" in case.context_record:
                    cells[-1]["retrieval"] = case.context_record["retrieval"]
    body = {
        "schema": "fair_execution_plan_v1",
        "round_id": round_id,
        "protocol": protocol,
        "protocol_sha256": digest(protocol),
        "bundle_sha256": digest(bundle),
        "conditions": list(conditions),
        "providers": list(providers),
        "runtime": _runtime_snapshot(providers),
        "cells": cells,
        "execution_authorized": False,
        "historical_results_accepted": False,
    }
    return {**body, "plan_sha256": digest(body)}


def validate_plan(plan, bundle, *, protocol_path: Path = PROTOCOL):
    _require(
        isinstance(plan, dict) and plan.get("schema") == "fair_execution_plan_v1",
        "Historical/unversioned plans cannot be used as fair execution",
    )
    current = prepare(
        bundle,
        round_id=plan["round_id"],
        conditions=plan["conditions"],
        providers=plan["providers"],
        protocol_path=protocol_path,
    )
    _require(
        encoded(current) == encoded(plan),
        "Plan version/parameter/condition/source/image mismatch; no mixing or resume",
    )


def equivalence_capabilities(plan, *, requirements=()):
    _require(
        isinstance(plan, dict) and plan.get("schema") == "fair_execution_plan_v1",
        "Historical runs have no fair protocol receipt",
    )
    supported = {
        "common_public_inputs",
        "fresh_context",
        "isolated_python",
        "common_python_limits",
        "common_tool_limits",
        "versioned_prospective_execution",
    }
    unsupported = sorted(set(requirements) - supported)
    return {
        "procedural_scope": sorted(supported),
        "eligible": not unsupported,
        "blocked_requirements": unsupported,
        "identical_harness": False,
        "equal_native_token_budget": False,
        "execution_verified": False,
        "native_differences": copy.deepcopy(plan["protocol"]["native"]),
    }


def _private_module(name):
    # Separate globals per item, not monkeypatches to sys.modules or frozen files.
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(
        "tcc_benchmark._fair_" + name + uuid.uuid4().hex, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bindings(plan):
    """Bind the same actual server/policy/image to both unchanged run_case functions."""
    protocol = plan["protocol"]
    common = protocol["common"]
    policy = SandboxPolicy(**common["sandbox_policy"])
    pins = plan["runtime"]["image_locks"]
    server_module = _private_module("codex_tool_server")
    original_backend = server_module.TrackedDockerBackend

    class PinnedTrackedBackend(original_backend):
        def locked_image(self, **kwargs):
            lock = super().locked_image(**kwargs)
            _require(lock == pins["python"], "Python image changed after planning")
            return lock

    server_module.TrackedDockerBackend = PinnedTrackedBackend
    servers = []

    class FairToolServer(server_module.CodexToolServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _require(
                self.policy == policy and self.python_enabled, "Actual sandbox policy mismatch"
            )
            self.fair_calls = 0
            self.in_rpc = False
            servers.append(self)

        def handle_request(self, request):
            # Fireworks calls handle_request directly, bypassing MCP's line reader.
            _require(
                len(encoded(request)) + 1 <= common["max_tool_request_bytes"],
                "Common tool request byte limit exceeded",
            )
            if isinstance(request, dict) and request.get("method") == "tools/call":
                self.fair_calls += 1
                _require(
                    self.fair_calls <= common["max_tool_calls"], "Common tool call limit exceeded"
                )
            self.in_rpc = True
            try:
                reply = super().handle_request(request)
            finally:
                self.in_rpc = False
            _require(
                len(encoded(reply)) <= common["max_tool_response_bytes"],
                "Common tool response byte limit exceeded",
            )
            return reply

        def _submit(self, arguments):
            _require(self.in_rpc, "Plain final prose is not an artifact submission")
            return super()._submit(arguments)

    facade = SimpleNamespace(load=lambda: policy)
    return facade, FairToolServer, servers


class _NoRetryClient:
    def __init__(self, client):
        self.client = client

    def with_options(self, **kwargs):
        return self.client.with_options(**kwargs, max_retries=0)


def _fireworks_client_factory():
    """Existing private settings/TLS convention, resolved only after execute guards."""
    from .providers.fireworks_provider import FireworksProvider

    return FireworksProvider().client


def _codex_config(config, effort):
    marker = 'model_reasoning_effort = "medium"\n'
    _require(
        effort in ("medium", "low") and config.count(marker) == 1,
        "Unsupported Codex controller reasoning configuration",
    )
    return config.replace(marker, f'model_reasoning_effort = "{effort}"\n', 1)


def _bound_adapters(plan):
    facade, server, servers = _bindings(plan)
    codex, fireworks = _private_module("codex_docker"), _private_module("fireworks_agent")
    for module in (codex, fireworks):
        module.SandboxPolicy = facade
    codex.Bridge = server
    fireworks.CodexToolServer = server
    original_config = codex.controller_config
    native = plan["protocol"]["native"]["codex"]
    codex.controller_config = lambda: _codex_config(original_config(), native["reasoning_effort"])
    codex.image_spec = lambda: (
        LOCKS["codex"],
        "tcc-codex-pilot:0.163.0",
        "0.163.0",
        ("Dockerfile.0.163.0", "bootstrap.mjs", "mcp_proxy.mjs"),
    )
    original_locked = codex.locked_image

    def locked(backend):
        lock = original_locked(backend)
        _require(lock == plan["runtime"]["image_locks"].get("codex"), "Controller image mismatch")
        return lock

    codex.locked_image = locked
    return codex, fireworks, servers


def _python_preflight(fireworks, plan):
    probe = fireworks.preflight()
    _require(
        probe.get("passed") is True
        and probe.get("policy") == plan["protocol"]["common"]["sandbox_policy"]
        and probe.get("image") == plan["runtime"]["image_locks"]["python"],
        "Actual shared Python preflight/image failed",
    )
    return probe


def _dispatch(case, cell, plan, audit_root, *, client=None):
    codex, fireworks, servers = _bound_adapters(plan)
    probe = _python_preflight(fireworks, plan)
    native = plan["protocol"]["native"][cell["provider"]]
    if cell["provider"] == "codex":
        result = codex.run_case(
            case, model=native["model"], python_enabled=True, timeout=native["timeout_seconds"]
        )
    else:
        _require(
            client is not None,
            "Fireworks requires an explicitly supplied client (no credential lookup)",
        )
        result = fireworks.run_case(
            case,
            client=_NoRetryClient(client),
            run_id=plan["round_id"],
            audit_root=audit_root,
            model=native["model"],
            timeout=native["timeout_seconds"],
            max_tokens=native["max_tokens_per_turn"],
            request_timeout=native["request_timeout_seconds"],
            max_turns=native["max_turns"],
            reasoning_effort=native["reasoning_effort"],
        )
    record, events, artifacts = result
    artifacts["fair_python_preflight.json"] = encoded(probe)
    _require(len(servers) == 1, "Actual tool server was not independently instantiated")
    return record, events, artifacts


def _audit_attempt(case, cell, plan, record, artifacts):
    common = plan["protocol"]["common"]
    native = plan["protocol"]["native"][cell["provider"]]
    _require(
        record.get("model_requested") == native["model"] and record.get("python_enabled") is True,
        "Actual model/Python parameter mismatch",
    )
    _require(
        record.get("item_id") == cell["item_id"] and record.get("condition") == cell["condition"],
        "Adapter returned a different item/condition",
    )
    _require(
        artifacts.get("prompt.txt") == candidate_prompt(case, True).encode("utf-8"),
        "Actual transmitted prompt mismatch",
    )
    actual = json.loads(artifacts["public_inputs.json"])
    expected = {
        "files": {n: base64.b64encode(b).decode("ascii") for n, b in case.files.items()},
        "python_enabled": True,
        "required_artifacts": list(case.required_artifacts),
        "sandbox_policy": common["sandbox_policy"],
    }
    _require(actual == expected, "Actual transmitted public files/Python limits mismatch")
    probe = json.loads(artifacts["fair_python_preflight.json"])
    _require(
        probe.get("passed") is True
        and probe.get("policy") == common["sandbox_policy"]
        and probe.get("image") == plan["runtime"]["image_locks"]["python"],
        "Missing shared Python preflight evidence",
    )
    if record.get("status") == "submitted_ungraded":
        for name in case.required_artifacts:
            _require(
                name in artifacts
                and len(artifacts[name]) <= common["sandbox_policy"]["max_file_bytes"],
                "Delivery artifact byte limit",
            )
    if cell["provider"] == "codex":
        expected_config = _codex_config(
            _private_module("codex_docker").controller_config(), native["reasoning_effort"]
        )
        _require(
            artifacts.get("config.toml") == expected_config.encode("utf-8"),
            "Actual Codex controller config/reasoning effort mismatch",
        )
        _require(
            record.get("controller_image") == plan["runtime"]["image_locks"]["codex"],
            "Actual controller image mismatch",
        )
        _require(
            record.get("isolation", {}).get("passed") is True
            and record.get("controller_removed") is True
            and record.get("container_cleanup", {}).get("passed") is True,
            "Codex isolation/cleanup unconfirmed",
        )
        context = record.get("controller_name")
    else:
        for key, expected_value in (
            ("max_tokens_per_turn", native["max_tokens_per_turn"]),
            ("request_timeout_seconds", native["request_timeout_seconds"]),
            ("max_turns", native["max_turns"]),
            ("temperature", native["temperature"]),
            ("seed", native["seed"]),
            ("reasoning_effort", native["reasoning_effort"]),
        ):
            _require(record.get(key) == expected_value, "Actual Fireworks native limit mismatch")
        requests = [
            json.loads(b)
            for n, b in sorted(artifacts.items())
            if re.fullmatch(r"request_[0-9]{2}\.json", n)
        ]
        _require(requests, "No actual Fireworks request evidence")
        for request in requests:
            _require(
                request.get("model") == native["model"]
                and request.get("max_tokens") == native["max_tokens_per_turn"]
                and request.get("reasoning_effort") == native["reasoning_effort"]
                and request.get("seed") == native["seed"]
                and request.get("temperature") == native["temperature"],
                "Actual Fireworks request parameter mismatch",
            )
        _require(
            requests[0]["messages"] == [{"role": "user", "content": candidate_prompt(case, True)}],
            "Fireworks context was not fresh",
        )
        _require(
            record.get("container_cleanup", {}).get("confirmed") is True,
            "Fireworks cleanup unconfirmed",
        )
        context = record.get("context_id")
    _require(isinstance(context, str) and context, "Adapter did not report an actual fresh context")
    return context


def _write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(value)


def execute(
    plan,
    bundle,
    *,
    execute=False,
    authorization_sha256=None,
    output: Path | None = None,
    client_factory=None,
    requirements=(),
    protocol_path: Path = PROTOCOL,
):
    """One prospective round only. No resume, retries, judging or historical import.

    The hash confirmation is an operational guard, not proof of human consent.
    A caller still needs a separate, explicit future authorization to use execute.
    """
    validate_plan(plan, bundle, protocol_path=protocol_path)
    capabilities = equivalence_capabilities(plan, requirements=requirements)
    _require(
        capabilities["eligible"], "Equivalence requirement cannot be enforced by both harnesses"
    )
    if not execute:
        return {"plan": plan, "inference_started": False, "capabilities": capabilities}
    _require(
        authorization_sha256 == plan["plan_sha256"],
        "Explicit authorization must name this plan hash",
    )
    needed = {"python"} | ({"codex"} if "codex" in plan["providers"] else set())
    _require(
        all(plan["runtime"]["image_locks"][n] is not None for n in needed),
        "Missing pinned images; no acquisition/build fallback",
    )
    if "fireworks" in plan["providers"]:
        _require(
            client_factory is not None,
            "Supply a Fireworks client factory; credentials are not read here",
        )
    expected = OUTPUT_ROOT / plan["round_id"]
    _require(
        output is not None
        and Path(output).absolute() == expected.absolute()
        and Path(output).resolve() == expected.absolute(),
        "Only a new fair-run output root is allowed",
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / "plan.json", encoded(plan))
    _write_new(output / "public_bundle.json", encoded(bundle))
    receipts, contexts = [], set()
    by_id = {i["item_id"]: i for i in bundle["items"]}
    for index, cell in enumerate(plan["cells"]):
        # A changed source, protocol or image blocks the *next* candidate too.
        validate_plan(plan, bundle, protocol_path=protocol_path)
        folder = output / f"cell_{index:04d}"
        _write_new(
            folder / "started.json", encoded({"plan_sha256": plan["plan_sha256"], "cell": cell})
        )
        case = _case(bundle, by_id[cell["item_id"]], cell["condition"], plan["protocol"])
        record, events, artifacts = {}, [], {}
        try:
            client = client_factory() if cell["provider"] == "fireworks" else None
            try:
                record, events, artifacts = _dispatch(
                    case, cell, plan, folder / "private_audit", client=client
                )
            finally:
                if client is not None:
                    client.close()
            context = _audit_attempt(case, cell, plan, record, artifacts)
            _require(context not in contexts, "Context reused between cells")
            contexts.add(context)
            validate_plan(plan, bundle, protocol_path=protocol_path)
            verified = True
        except Exception as exc:  # noqa: BLE001 - preserve a started attempt, never retry it
            record["fair_failure"] = {"type": type(exc).__name__, "message": str(exc)[:1200]}
            verified = False
        receipt = {
            "schema": "fair_execution_receipt_v1",
            "plan_sha256": plan["plan_sha256"],
            "protocol_sha256": plan["protocol_sha256"],
            "protocol_id": plan["protocol"]["protocol_id"],
            "protocol_version": plan["protocol"]["version"],
            "runtime_sha256": digest(plan["runtime"]),
            "bundle_sha256": plan["bundle_sha256"],
            "round_id": plan["round_id"],
            "cell": cell,
            "harness": plan["protocol"]["native"][cell["provider"]]["harness"],
            "procedural_verified": verified,
            "identical_harness": False,
            "record": record,
        }
        for name, content in artifacts.items():
            relative = Path(name)
            _require(
                not relative.is_absolute() and ".." not in relative.parts and ":" not in name,
                "Unsafe adapter artifact path",
            )
            _write_new(folder / "raw" / relative, content)
        _write_new(folder / "events.json", encoded(events))
        receipt["artifact_sha256"] = {n: _bytes_sha(b) for n, b in artifacts.items()}
        _write_new(folder / "receipt.json", encoded(receipt))
        receipts.append(receipt)
        if not verified or record.get("status") != "submitted_ungraded":
            break
    summary = {
        "plan_sha256": plan["plan_sha256"],
        "planned": len(plan["cells"]),
        "attempted": len(receipts),
        "completed": len(receipts) == len(plan["cells"])
        and all(
            r["procedural_verified"] and r["record"].get("status") == "submitted_ungraded"
            for r in receipts
        ),
    }
    _write_new(output / "summary.json", encoded(summary))
    return summary


def verify_run(output: Path) -> list[dict]:
    """Offline verification, including actual inputs/artifacts. No SQLite or auth."""
    output = Path(output)
    plan, bundle = read_json(output / "plan.json"), read_json(output / "public_bundle.json")
    # Offline verification may identify either pinned contract, never execute it.
    protocol_path = SUPPORTED_PROTOCOLS.get(plan.get("protocol_sha256"))
    _require(protocol_path is not None, "Unsupported protocol in saved plan")
    validate_plan(plan, bundle, protocol_path=protocol_path)
    summary = read_json(output / "summary.json")
    _require(
        summary["plan_sha256"] == plan["plan_sha256"]
        and summary["completed"] is True
        and summary["attempted"] == summary["planned"] == len(plan["cells"]),
        "Incomplete fair round",
    )
    results, contexts = [], set()
    by_id = {i["item_id"]: i for i in bundle["items"]}
    for index, cell in enumerate(plan["cells"]):
        folder = output / f"cell_{index:04d}"
        receipt = read_json(folder / "receipt.json")
        _require(
            receipt.get("schema") == "fair_execution_receipt_v1"
            and receipt.get("procedural_verified") is True
            and receipt.get("cell") == cell
            and receipt.get("plan_sha256") == plan["plan_sha256"]
            and receipt.get("protocol_sha256") == plan["protocol_sha256"]
            and receipt.get("protocol_id") == plan["protocol"]["protocol_id"]
            and receipt.get("protocol_version") == plan["protocol"]["version"]
            and receipt.get("runtime_sha256") == digest(plan["runtime"])
            and receipt.get("bundle_sha256") == plan["bundle_sha256"],
            "Invalid fair receipt",
        )
        artifacts = {}
        for name, sha in receipt["artifact_sha256"].items():
            _require(
                not Path(name).is_absolute() and ".." not in Path(name).parts and ":" not in name,
                "Unsafe receipt artifact path",
            )
            artifacts[name] = _regular(folder / "raw" / name)
            _require(_bytes_sha(artifacts[name]) == sha, "Adapter artifact hash mismatch")
        case = _case(bundle, by_id[cell["item_id"]], cell["condition"], plan["protocol"])
        context = _audit_attempt(case, cell, plan, receipt["record"], artifacts)
        _require(context not in contexts, "Reused context in receipt")
        contexts.add(context)
        results.append(receipt)
    return results


def compare_runs(left: Path, right: Path, *, requirements=(), reference_contrast=False):
    _require(
        isinstance(left, Path) and isinstance(right, Path),
        "Compare verified fair-run directories, never historical records",
    )
    a, b = verify_run(left), verify_run(right)
    plan = read_json(left / "plan.json")
    capabilities = equivalence_capabilities(plan, requirements=requirements)
    _require(capabilities["eligible"], "Requested equivalence is not enforceable")
    _require(len(a) == len(b), "Different comparison universes")
    for x, y in zip(a, b, strict=True):
        for key in ("protocol_sha256", "runtime_sha256", "bundle_sha256"):
            _require(x[key] == y[key], "Different protocol/version/input/runtime")
        _require(
            x["cell"]["item_id"] == y["cell"]["item_id"]
            and x["cell"]["base_sha256"] == y["cell"]["base_sha256"],
            "Different base input",
        )
        if not reference_contrast:
            _require(
                x["cell"]["condition"] == y["cell"]["condition"]
                and x["cell"]["prompt_sha256"] == y["cell"]["prompt_sha256"],
                "Different condition; request an explicit reference contrast",
            )
    return {
        **capabilities,
        "execution_verified": True,
        "procedural_equivalence": True,
        "reference_contrast": reference_contrast,
        "identical_harness": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Explicit public-only JSON bundle"
    )
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["C0"])
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROTOCOL,
        help="Pinned protocol JSON; default v1 medium, explicit sol61 low for development only",
    )
    parser.add_argument(
        "--plan", type=Path, help="Previously reviewed plan; must match byte-for-byte canonically"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorize-plan-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-equivalence", nargs="*", default=[])
    args = parser.parse_args(argv)
    try:
        bundle = read_json(args.input)
        plan = prepare(
            bundle,
            round_id=args.round_id,
            conditions=args.conditions,
            providers=args.providers,
            protocol_path=args.protocol,
        )
        if args.plan:
            _require(
                encoded(read_json(args.plan)) == encoded(plan),
                "Saved plan differs from requested parameters",
            )
        if args.execute:
            _require(args.plan is not None, "Execution requires a previously saved/reviewed --plan")
        result = execute(
            plan,
            bundle,
            execute=args.execute,
            authorization_sha256=args.authorize_plan_sha256,
            output=args.output,
            requirements=args.require_equivalence,
            client_factory=_fireworks_client_factory if args.execute else None,
            protocol_path=args.protocol,
        )
        print(json.dumps(result if args.execute else result["plan"], ensure_ascii=True, indent=2))
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"fair-execution: blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
