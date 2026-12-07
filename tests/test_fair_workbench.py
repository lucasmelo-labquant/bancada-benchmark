"""Synthetic receipts, real offline verifier/SQLite; no candidates or credentials."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import subprocess
from pathlib import Path

import pytest

from tcc_benchmark import codex_docker
from tcc_benchmark import fair_execution as fair
from tcc_benchmark import fair_workbench as workbench
from tcc_benchmark.agent_store import AgentStore
from tcc_benchmark.api_equivalent_cost import ARTIFACT_NAME


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else fair.encoded(value))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("No Docker, process, network, credentials or inference")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("tcc_benchmark.secrets.get_secret", forbidden)
    monkeypatch.setattr("tcc_benchmark.codex_cli._copy_auth", forbidden)
    monkeypatch.setattr(codex_docker, "_copy_auth", forbidden)
    monkeypatch.setattr(workbench, "LOCAL_ROOT", tmp_path / "data/local")


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    pins = {
        "python": {"image_id": "sha256:" + "1" * 64, "reference": "python:3.13-slim"},
        "codex": {"image_id": "sha256:" + "2" * 64, "cli_version": "0.163.0"},
    }
    paths = {key: tmp_path / f"{key}.json" for key in pins}
    for key, path in paths.items():
        put(path, pins[key])
    monkeypatch.setattr(fair, "LOCKS", paths)

    def create(providers=("codex",), protocol_path=fair.SOL61_LOW_PROTOCOL):
        run = tmp_path / "source"
        bundle = {
            "schema_version": 1,
            "dataset_id": "synthetic-public",
            "dataset_version": "1",
            "items": [
                {
                    "item_id": f"I{i}",
                    "version": "1",
                    "question": "Some 1 e 1.",
                    "case_data": "1;1",
                    "public_files": {},
                    "c1_reference_ids": [],
                }
                for i in (1, 2)
            ],
            "references": [],
        }
        plan = fair.prepare(
            bundle, round_id="offline-fixture", providers=providers, protocol_path=protocol_path
        )
        put(run / "plan.json", plan)
        put(run / "public_bundle.json", bundle)
        usage = {
            "input_tokens": 1000,
            "cached_input_tokens": 400,
            "cache_write_input_tokens": 0,
            "output_tokens": 200,
            "reasoning_output_tokens": 50,
        }
        for index, cell in enumerate(plan["cells"]):
            folder = run / f"cell_{index:04d}"
            item = next(i for i in bundle["items"] if i["item_id"] == cell["item_id"])
            case = fair._case(bundle, item, cell["condition"], plan["protocol"])
            native = plan["protocol"]["native"][cell["provider"]]
            record = {
                "attempt_id": f"original-{index}",
                "item_id": cell["item_id"],
                "condition": cell["condition"],
                "started_at": "2026-11-05T12:00:00+00:00",
                "status": "submitted_ungraded",
                "model_requested": native["model"],
                "model_id": native["model"],
                "python_enabled": True,
                "response_text": "2",
                "quality_score": None,
                "grading_status": "pending_human_review",
                "cost_usd": None,
                "cost_brl": None,
                "usage": usage,
                "billing_basis": "chatgpt_subscription",
            }
            events = [
                {"type": "thread.started", "thread_id": f"thread-{index}"},
                {"type": "turn.started"},
                {"type": "turn.completed", "usage": usage},
            ]
            artifacts = {
                "prompt.txt": fair.candidate_prompt(case, True).encode(),
                "response.md": b"2",
                "public_inputs.json": fair.encoded(
                    {
                        "files": {n: base64.b64encode(b).decode() for n, b in case.files.items()},
                        "python_enabled": True,
                        "required_artifacts": ["response.md"],
                        "sandbox_policy": plan["protocol"]["common"]["sandbox_policy"],
                    }
                ),
                "fair_python_preflight.json": fair.encoded(
                    {
                        "passed": True,
                        "policy": plan["protocol"]["common"]["sandbox_policy"],
                        "image": pins["python"],
                    }
                ),
            }
            if cell["provider"] == "codex":
                record.update(
                    controller_image=pins["codex"],
                    controller_name=f"controller-{index}",
                    isolation={"passed": True},
                    controller_removed=True,
                    container_cleanup={"passed": True},
                )
                artifacts["config.toml"] = fair._codex_config(
                    codex_docker.controller_config(), native["reasoning_effort"]
                ).encode()
                artifacts["events.jsonl"] = b"".join(fair.encoded(e) + b"\n" for e in events)
            else:
                record.update(
                    {
                        key: native[key]
                        for key in (
                            "max_tokens_per_turn",
                            "request_timeout_seconds",
                            "max_turns",
                            "temperature",
                            "seed",
                            "reasoning_effort",
                        )
                    }
                )
                record.update(
                    run_id=plan["round_id"],
                    context_id=f"context-{index}",
                    container_cleanup={"confirmed": True},
                    billing_basis="fireworks_api",
                    cost_usd="0.001234",
                )
                artifacts["request_00.json"] = fair.encoded(
                    {
                        "model": native["model"],
                        "max_tokens": native["max_tokens_per_turn"],
                        "reasoning_effort": native["reasoning_effort"],
                        "seed": native["seed"],
                        "temperature": native["temperature"],
                        "messages": [
                            {"role": "user", "content": fair.candidate_prompt(case, True)}
                        ],
                    }
                )
            artifacts["attempt.json"] = fair.encoded(record)
            for name, content in artifacts.items():
                put(folder / "raw" / name, content)
            receipt = {
                "schema": "fair_execution_receipt_v1",
                "plan_sha256": plan["plan_sha256"],
                "protocol_sha256": plan["protocol_sha256"],
                "protocol_id": plan["protocol"]["protocol_id"],
                "protocol_version": "1.0.0",
                "runtime_sha256": fair.digest(plan["runtime"]),
                "bundle_sha256": plan["bundle_sha256"],
                "round_id": plan["round_id"],
                "cell": cell,
                "harness": native["harness"],
                "procedural_verified": True,
                "identical_harness": False,
                "record": record,
                "artifact_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in artifacts.items()},
            }
            put(folder / "receipt.json", receipt)
            put(folder / "events.json", events)
        put(
            run / "summary.json",
            {
                "plan_sha256": plan["plan_sha256"],
                "completed": True,
                "planned": len(plan["cells"]),
                "attempted": len(plan["cells"]),
            },
        )
        return run, plan

    return create


def database():
    return workbench.LOCAL_ROOT / "new.sqlite3"


@pytest.mark.parametrize("providers", [("codex",), ("fireworks",), fair.PROVIDERS])
@pytest.mark.parametrize("protocol_path", [fair.PROTOCOL, fair.SOL61_LOW_PROTOCOL])
def test_import_preserves_ids_records_events_raw_and_automatic_costs(
    make_run, providers, protocol_path
):
    run, plan = make_run(providers, protocol_path)
    receipts = fair.verify_run(run)
    original = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    report = workbench.import_run(run, database())
    assert report["status"] == "completed" and report["attempts"] == len(receipts)
    with AgentStore(database(), read_only=True) as store:
        metadata = store.list_runs()[0]
        assert metadata["run_id"] == plan["round_id"] and metadata["status"] == "completed"
        assert metadata["development"] is True
        assert metadata["protocol_sha256"] == plan["protocol_sha256"]
        assert metadata["bundle_sha256"] == plan["bundle_sha256"]
        assert metadata["native"] == {p: plan["protocol"]["native"][p] for p in providers}
        if len(providers) == 1:
            assert metadata["model_requested"] == plan["protocol"]["native"][providers[0]]["model"]
            assert (
                metadata["reasoning_effort"]
                == plan["protocol"]["native"][providers[0]]["reasoning_effort"]
            )
        for receipt in receipts:
            record = receipt["record"]
            aid = record["attempt_id"]
            saved = next(a for a in store.list_attempts(plan["round_id"]) if a["attempt_id"] == aid)
            assert {k: v for k, v in saved.items() if k != "api_equivalent_cost"} == {
                **record,
                "run_id": plan["round_id"],
            }
            assert saved["quality_score"] is None and saved["cost_usd"] == record["cost_usd"]
            index = next(i for i, c in enumerate(plan["cells"]) if c == receipt["cell"])
            folder = run / f"cell_{index:04d}"
            events = fair.read_json(folder / "events.json")
            assert store.list_events(aid) == [
                {**event, "sequence": i + 1} for i, event in enumerate(events)
            ]
            for name in receipt["artifact_sha256"]:
                assert store.read_artifact(aid, name) == (folder / "raw" / name).read_bytes()
            assert (
                store.read_artifact(aid, workbench.RECEIPT_ARTIFACT)
                == (folder / "receipt.json").read_bytes()
            )
            projection = json.loads(store.read_artifact(aid, ARTIFACT_NAME))
            assert projection == store.get_api_equivalent_cost(aid)
            if receipt["cell"]["provider"] == "codex":
                assert projection["status"] == "estimated"
                assert projection["scenarios"]["observed_cache"] == "0.00324"
            else:
                assert projection["status"] == "unavailable"
        assert all(
            e["receipt_bound"] == (receipts[i]["cell"]["provider"] == "codex")
            for i, e in enumerate(metadata["event_sources"])
        )
    assert original == {
        str(p.relative_to(run)): p.read_bytes() for p in run.rglob("*") if p.is_file()
    }
    assert not list(database().parent.glob(".fair-workbench-*"))
    assert database().stat().st_nlink == 1


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_existing_database_or_sidecar_is_never_touched_or_verified(monkeypatch, suffix):
    target = Path(str(database()) + suffix)
    put(target, b"PRESERVE")
    monkeypatch.setattr(fair, "verify_run", lambda *a: pytest.fail("verification"))
    with pytest.raises(FileExistsError):
        workbench.import_run(Path("unused"), database())
    assert target.read_bytes() == b"PRESERVE"


def test_destination_must_be_inside_local_before_any_import(tmp_path, monkeypatch):
    monkeypatch.setattr(fair, "verify_run", lambda *a: pytest.fail("verification"))
    with pytest.raises(ValueError, match="data/local"):
        workbench.import_run(Path("unused"), tmp_path / "historical.sqlite3")
    assert not workbench.LOCAL_ROOT.exists()


@pytest.mark.parametrize("mutation", ["incomplete", "missing_receipt", "hash"])
def test_real_verifier_rejects_bad_round_before_any_writes(make_run, mutation):
    run, _ = make_run()
    if mutation == "incomplete":
        summary = fair.read_json(run / "summary.json")
        summary["completed"] = False
        put(run / "summary.json", summary)
    elif mutation == "missing_receipt":
        (run / "cell_0001/receipt.json").unlink()
    else:
        put(run / "cell_0001/raw/response.md", b"tampered")
    with pytest.raises((ValueError, OSError)):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


def test_verifies_all_cells_before_store_creation_and_rechecks_artifact_race(make_run, monkeypatch):
    run, _ = make_run()
    verify = fair.verify_run

    def verified_then_changed(path):
        receipts = verify(path)
        put(path / "cell_0001/raw/response.md", b"changed after verify")
        return receipts

    monkeypatch.setattr(fair, "verify_run", verified_then_changed)
    monkeypatch.setattr(workbench, "AgentStore", lambda *a, **kw: pytest.fail("database write"))
    with pytest.raises(ValueError, match="changed after verification"):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


@pytest.mark.parametrize("mutation", ["duplicate_id", "run_id", "supplied_cost"])
def test_original_identity_and_generated_cost_cannot_be_rebound(make_run, mutation):
    run, plan = make_run()
    folder = run / "cell_0001"
    receipt = fair.read_json(folder / "receipt.json")
    record = receipt["record"]
    if mutation == "duplicate_id":
        record["attempt_id"] = "original-0"
    elif mutation == "run_id":
        record["run_id"] = "other-run"
    else:
        record["api_equivalent_cost"] = {"status": "estimated"}
    content = fair.encoded(record)
    put(folder / "raw/attempt.json", content)
    receipt["artifact_sha256"]["attempt.json"] = hashlib.sha256(content).hexdigest()
    put(folder / "receipt.json", receipt)
    assert len(fair.verify_run(run)) == len(plan["cells"])
    with pytest.raises(ValueError, match="attempt_id|run_id|api_equivalent_cost"):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


def test_events_used_for_cost_must_match_verified_codex_stream(make_run):
    run, _ = make_run()
    events = fair.read_json(run / "cell_0000/events.json")
    events[-1]["usage"]["input_tokens"] = 2000
    put(run / "cell_0000/events.json", events)
    assert fair.verify_run(run)
    with pytest.raises(ValueError, match="receipt-bound Codex"):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


@pytest.mark.parametrize("sequence", [True, 0, "1", 1])
def test_invalid_or_duplicate_event_order_fails_before_writes(make_run, sequence):
    run, _ = make_run(("fireworks",))
    path = run / "cell_0000/events.json"
    events = fair.read_json(path)
    events[0]["sequence"] = 1
    events[1]["sequence"] = sequence
    put(path, events)
    with pytest.raises(ValueError, match="event sequence"):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


@pytest.mark.parametrize("extra", ["private_artifact", "private_receipt", "attempt_drift"])
def test_extra_private_material_or_attempt_drift_is_rejected(make_run, extra):
    run, _ = make_run()
    folder = run / "cell_0000"
    receipt = fair.read_json(folder / "receipt.json")
    if extra == "private_artifact":
        put(folder / "raw/rubric.json", b"private")
        receipt["artifact_sha256"]["rubric.json"] = hashlib.sha256(b"private").hexdigest()
    elif extra == "private_receipt":
        receipt["private_evaluation"] = {"rubric": "private"}
    else:
        receipt["record"]["response_text"] = "not the original attempt.json"
    put(folder / "receipt.json", receipt)
    assert fair.verify_run(run)
    with pytest.raises(ValueError, match="artifacts|metadata|attempt.json"):
        workbench.import_run(run, database())
    assert not workbench.LOCAL_ROOT.exists()


def test_private_sidecars_are_neither_read_nor_imported(make_run, monkeypatch):
    run, _ = make_run()
    for name in ("private_evaluation.json", "raw/rubric.json", "private_audit/auth.json"):
        put(run / "cell_0000" / name, b"PRIVATE_MARKER")
    original = fair._regular

    def guarded(path):
        assert path.name not in {"private_evaluation.json", "rubric.json", "auth.json"}
        return original(path)

    monkeypatch.setattr(fair, "_regular", guarded)
    workbench.import_run(run, database())
    with AgentStore(database(), read_only=True) as store:
        for attempt in store.list_attempts("offline-fixture"):
            for artifact in store.list_artifacts(attempt["attempt_id"]):
                assert b"PRIVATE_MARKER" not in store.read_artifact(
                    attempt["attempt_id"], artifact["name"]
                )


@pytest.mark.parametrize("stage", ["save_attempt", "save_artifact", "finish_run"])
def test_store_failure_never_publishes_partial_database(make_run, monkeypatch, stage):
    run, _ = make_run()

    def fail(*args, **kwargs):
        assert not database().exists()
        raise RuntimeError("injected store failure")

    monkeypatch.setattr(AgentStore, stage, fail)
    with pytest.raises(RuntimeError, match="injected"):
        workbench.import_run(run, database())
    assert not database().exists()
    assert list(workbench.LOCAL_ROOT.iterdir()) == []


@pytest.mark.parametrize("race", [False, True])
def test_publication_failure_is_exclusive_and_has_no_nonatomic_fallback(
    make_run, monkeypatch, race
):
    run, _ = make_run()
    link = workbench.os.link

    def fail(source, target):
        with AgentStore(source, read_only=True) as store:
            assert store.list_runs()[0]["status"] == "completed"
            assert store.read_artifact("original-0", ARTIFACT_NAME)
        if race:
            put(target, b"OTHER_WRITER")
            return link(source, target)
        raise OSError("hard links unsupported")

    monkeypatch.setattr(workbench.os, "link", fail)
    with pytest.raises(OSError):
        workbench.import_run(run, database())
    assert not list(workbench.LOCAL_ROOT.glob(".fair-workbench-*"))
    assert database().read_bytes() == b"OTHER_WRITER" if race else not database().exists()


def test_cli_import_and_refusal_to_overwrite(make_run, capsys):
    run, _ = make_run()
    args = ["--run", str(run), "--db", str(database())]
    assert workbench.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    before = database().read_bytes()
    assert workbench.main(args) == 2
    assert "already exists" in capsys.readouterr().err
    assert database().read_bytes() == before
