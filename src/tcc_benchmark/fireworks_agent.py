"""Fireworks tool-calling harness with the existing fail-closed Python sandbox."""

from __future__ import annotations

import base64
import json
import math
import tempfile
import time
import uuid
from pathlib import Path

from .codex_cli import candidate_prompt, json_bytes, now, sha
from .codex_tool_server import CodexToolServer, TrackedDockerBackend
from .python_sandbox import DockerBackend, PythonSession, SandboxError, SandboxPolicy

HARNESS = "fireworks_chat_tools_python_v1"
MODEL = "accounts/fireworks/models/deepseek-v4p1-flash-1017"
MAX_TURNS = 8
MAX_TOKENS = 16384
PRICING = {"input": 0.30, "cached_input": 0.006, "output": 1.20}
PRICE_SOURCE = "https://app.fireworks.ai/models/fireworks/deepseek-v4p1-flash"


def usage_cost(usage):
    """Observed tokens times published rates; an estimate, not an invoice."""
    if not all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens")):
        return None
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", 0)) or 0
    if type(cached) is not int or not 0 <= cached <= prompt or min(prompt, completion) < 0:
        raise ValueError("Inconsistent API token usage")
    return (
        (prompt - cached) * PRICING["input"]
        + cached * PRICING["cached_input"]
        + completion * PRICING["output"]
    ) / 1_000_000


def cleanup_journal(audit):
    """Confirm removal even if a sandbox call failed before its own finally block."""
    path = audit / "containers.json"
    if not path.exists():
        return {"confirmed": True, "containers": []}
    journal = json.loads(path.read_text(encoding="utf-8"))
    if (
        set(journal) != {"context", "containers"}
        or not TrackedDockerBackend._valid_context(journal["context"])
        or not all(TrackedDockerBackend._valid_name(n) for n in journal["containers"])
    ):
        raise SandboxError("Invalid private container journal")
    backend = DockerBackend(SandboxPolicy.load())
    if backend.context != journal["context"]:
        raise SandboxError("Docker context changed during cleanup")
    for name in journal["containers"]:
        names = backend._cli(
            ["ps", "--all", "--filter", f"name=^/{name}$", "--format", "{{.Names}}"]
        )
        if name in names.splitlines():
            backend._cli(["rm", "--force", name])
        if name in backend._cli(["ps", "--all", "--format", "{{.Names}}"]).splitlines():
            raise SandboxError("Container cleanup could not be confirmed")
    return {"confirmed": True, "containers": journal["containers"]}


def preflight():
    """No inference: check pinned image, forbidden credentials, host and network."""
    policy = SandboxPolicy.load()
    backend = DockerBackend(policy)
    image = backend.locked_image()
    probe = """import os, socket, json
from pathlib import Path
network = False
try:
    socket.create_connection(('1.1.1.1',443),timeout=1).close()
    network = True
except OSError:
    pass
print(json.dumps({'input':Path('/input/canary.txt').read_text()=='public',
 'network':network,'secret':any(k in os.environ for k in
 ('FIREWORKS_API_KEY','OPENAI_API_KEY','GEMINI_API_KEY')),
 'repository':Path('/workspace').exists() or Path('/repo').exists(),
 'files':sorted(p.name for p in Path('/input').iterdir())}))
"""
    with PythonSession({"canary.txt": b"public"}, policy, backend) as session:
        result = session.run(probe)
    observed = json.loads(result["stdout"])
    expected = {
        "input": True,
        "network": False,
        "secret": False,
        "repository": False,
        "files": ["canary.txt"],
    }
    if result["status"] != "ok" or observed != expected:
        raise SandboxError("Python isolation preflight failed")
    return {
        "passed": True,
        "observed": observed,
        "image": image,
        "policy": policy.model_dump(),
        "checked_at": now(),
        "scope": "Operational canaries, not proof against every sandbox exploit",
    }


def run_case(
    case,
    *,
    client,
    run_id,
    audit_root,
    model=MODEL,
    timeout=600,
    max_tokens=MAX_TOKENS,
    request_timeout=180,
    max_turns=MAX_TURNS,
    reasoning_effort="medium",
    cost_checkpoint_usd=None,
):
    """A fresh messages list, tool server and sandbox session for every attempt."""
    if not 1024 <= max_tokens <= 65536 or not 30 <= request_timeout <= 600:
        raise ValueError("Invalid explicit token/time bounds")
    if type(max_turns) is not int or not 1 <= max_turns <= 64:
        raise ValueError("Invalid explicit tool-turn bound")
    if type(reasoning_effort) is int:
        if model != MODEL or not 1024 <= reasoning_effort < max_tokens:
            raise ValueError("Numeric reasoning budget requires the pinned model and answer headroom")
    elif reasoning_effort not in ("low", "medium", "high", "max"):
        raise ValueError("Unsupported explicit reasoning effort")
    if cost_checkpoint_usd is not None and (
        isinstance(cost_checkpoint_usd, bool)
        or not isinstance(cost_checkpoint_usd, (int, float))
        or not math.isfinite(cost_checkpoint_usd)
        or cost_checkpoint_usd <= 0
    ):
        raise ValueError("Cost checkpoint must be finite and positive")
    started = time.monotonic()
    attempt_id = "attempt-" + uuid.uuid4().hex
    audit = Path(audit_root) / attempt_id
    audit.mkdir(parents=True, exist_ok=False)
    prompt = candidate_prompt(case, True)
    record = {
        "attempt_id": attempt_id,
        "run_id": run_id,
        "item_id": case.item_id,
        "item_version": case.version,
        "dataset_id": case.dataset_id,
        "dataset_version": case.dataset_version,
        "question": case.question,
        "started_at": now(),
        "status": "blocked",
        "model_requested": model,
        "model_id": model,
        "provider": "fireworks",
        "harness": HARNESS,
        "runtime": "api_with_local_docker_python",
        "context_id": str(uuid.uuid4()),
        "context_isolation": "new_messages_and_python_session_per_question",
        "condition": case.condition,
        "documentary_context": case.context_record,
        "origin_sha256": case.origin_sha256,
        "prompt_sha256": sha(prompt.encode()),
        "python_enabled": True,
        "inference_started": False,
        "tools_used": [],
        "tool_audit": [],
        "response_text": "",
        "grading_status": "pending_human_review",
        "quality_score": None,
        "cost_usd": None,
        "cost_brl": None,
        "billing_basis": "observed_tokens_times_official_rates_estimate_not_invoice",
        "reasoning_effort": reasoning_effort,
        "temperature": 0,
        "seed": 42,
        "max_tokens_per_turn": max_tokens,
        "request_timeout_seconds": request_timeout,
        "max_turns": max_turns,
    }
    if cost_checkpoint_usd is not None:
        record["cost_checkpoint_usd"] = cost_checkpoint_usd
        record["invoice_hard_cap"] = False
        record["budget_guard_basis"] = "serialized_request_bytes_plus_8192_template_tokens_uncached"
    events, artifacts, usages = [], {"prompt.txt": prompt.encode()}, []
    messages = [{"role": "user", "content": prompt}]
    server = None
    try:
        with tempfile.TemporaryDirectory(prefix="tcc-fireworks-public-") as folder:
            public = Path(folder)
            config = {
                "files": {n: base64.b64encode(b).decode() for n, b in case.files.items()},
                "python_enabled": True,
                "required_artifacts": list(case.required_artifacts),
                "sandbox_policy": SandboxPolicy.load().model_dump(),
            }
            (public / "public_inputs.json").write_bytes(json_bytes(config))
            artifacts["public_inputs.json"] = json_bytes(config)
            server = CodexToolServer(public, audit_dir=audit)
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["inputSchema"],
                    },
                }
                for t in server._tools()
            ]
            for turn in range(max_turns):
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Question deadline exhausted")
                arguments = {
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": max_tokens,
                    "reasoning_effort": reasoning_effort,
                    "tool_choice": "auto",
                }
                request = json_bytes(arguments)
                if cost_checkpoint_usd is not None:
                    spent = [usage_cost(u) for u in usages]
                    if any(c is None for c in spent):
                        raise ValueError("Unknown usage cost blocks another paid call")
                    # Preventive estimate, not a provider-side cap or exact tokenizer.
                    next_exposure = ((len(request) + 8192) * PRICING["input"]
                                     + max_tokens * PRICING["output"]) / 1_000_000
                    if sum(spent) + next_exposure > cost_checkpoint_usd:
                        raise ValueError("Preventive cost checkpoint blocks another API call")
                    events.append({"type": "budget.pre_request", "turn": turn,
                                   "estimated_spent_usd": sum(spent),
                                   "estimated_next_call_exposure_usd": next_exposure,
                                   "checkpoint_usd": cost_checkpoint_usd,
                                   "invoice_hard_cap": False})
                (audit / f"request_{turn:02d}.json").write_bytes(request)
                artifacts[f"request_{turn:02d}.json"] = request
                record["inference_started"], record["status"] = True, "error"
                options = {"timeout": min(request_timeout, remaining)}
                if cost_checkpoint_usd is not None:
                    options["max_retries"] = 0
                response = client.with_options(**options).chat.completions.create(**arguments)
                raw = response.model_dump(mode="json")
                raw_bytes = json_bytes(raw)
                artifacts[f"response_{turn:02d}.json"] = raw_bytes
                (audit / f"response_{turn:02d}.json").write_bytes(raw_bytes)
                usage = raw.get("usage") or {}
                usages.append(usage)
                cost = usage_cost(usage)
                events.append(
                    {
                        "type": "api.response",
                        "turn": turn,
                        "timestamp": now(),
                        "request_id": raw.get("id"),
                        "model_returned": raw.get("model"),
                        "usage": usage,
                        "estimated_cost_usd": cost,
                    }
                )
                choices = raw.get("choices") or []
                if not choices:
                    raise ValueError("API response has no choices")
                choice = choices[0]
                message = choice["message"]
                messages.append(
                    {
                        k: message[k]
                        for k in ("role", "content", "tool_calls", "reasoning_content")
                        if message.get(k) is not None
                    }
                )
                if choice.get("finish_reason") in ("length", "content_filter"):
                    raise ValueError("Truncated/filtered response is not a complete delivery")
                calls = message.get("tool_calls") or []
                for call in calls:
                    if call.get("type") != "function":
                        raise ValueError("Unsupported tool type")
                    function = call["function"]
                    try:
                        arguments = json.loads(function["arguments"])
                        reply = server.handle_request(
                            {
                                "jsonrpc": "2.0",
                                "id": len(events),
                                "method": "tools/call",
                                "params": {"name": function["name"], "arguments": arguments},
                            }
                        )
                    except (ValueError, TypeError):
                        reply = {"error": {"message": "Invalid tool arguments"}}
                    record["tools_used"].append(function["name"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(reply, ensure_ascii=False),
                        }
                    )
                    events.append(
                        {
                            "type": "tool.result",
                            "tool": function["name"],
                            "arguments": function["arguments"],
                            "result": reply,
                            "timestamp": now(),
                        }
                    )
                if set(case.required_artifacts) <= server.artifacts.keys():
                    break
                if not calls:
                    # Equivalent API transport for a plain Markdown final response.
                    text = message.get("content") or ""
                    if not text.strip():
                        raise ValueError("Empty final response")
                    if case.required_artifacts != ("response.md",):
                        raise ValueError(
                            "Required task artifacts not delivered; final prose is not code/results"
                        )
                    server._submit({"files": {"response.md": text}})
                    record["submission_transport"] = "final_message_to_response_md"
                    break
            else:
                raise ValueError("Tool-turn budget exhausted without complete delivery")
            for name, content in server.artifacts.items():
                artifacts[name] = base64.b64decode(content, validate=True)
            record["response_text"] = artifacts[
                "response.md" if "response.md" in artifacts else "memo.md"
            ].decode("utf-8")
            record["status"] = "submitted_ungraded"
    except Exception as exc:  # noqa: BLE001 - preserve failures without retrying candidates
        record["error"] = {"type": type(exc).__name__, "message": str(exc)[:1200]}
        record["http_status"] = getattr(exc, "status_code", None)
        if record["inference_started"]:
            record["status"] = "error"
    finally:
        if server is not None:
            record["tool_audit"] = server.events
            # Partial deliveries are evidence too, including failed multi-file tasks.
            for name, content in server.artifacts.items():
                artifacts.setdefault(name, base64.b64decode(content, validate=True))
            server.close()
        try:
            record["container_cleanup"] = cleanup_journal(audit)
        except (OSError, ValueError, SandboxError) as exc:
            record["status"] = "error"
            record["cleanup_error"] = str(exc)
        costs = [usage_cost(u) for u in usages]
        record["cost_usd"] = sum(costs) if costs and all(c is not None for c in costs) else None
        record["usage"] = {
            "input_tokens": sum(u.get("prompt_tokens", 0) for u in usages),
            "output_tokens": sum(u.get("completion_tokens", 0) for u in usages),
            "api_calls": len(usages),
            "raw_per_call": usages,
        }
        record["latency_seconds"] = time.monotonic() - started
        record["finished_at"] = now()
        artifacts["attempt.json"] = json_bytes(record)
        artifacts["tool_audit.json"] = json_bytes({"events": record["tool_audit"]})
        (audit / "attempt.json").write_bytes(json_bytes(record))
    return record, events, artifacts
