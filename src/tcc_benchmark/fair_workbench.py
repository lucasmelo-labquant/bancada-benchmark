"""Import a completed fair run offline into a new, exclusive local AgentStore.

Usage: python -B -m tcc_benchmark.fair_workbench --run <directory> --db <data/local/new.sqlite3>
Only receipt-listed adapter artifacts are copied; private sidecars are never read.
Verification and snapshotting precede writes. A staged database is published with
an exclusive hard link after finish_run, since AgentStore commits each mutation.
No resume, inference, grading, credential lookup or caller-supplied cost estimate.
Fireworks events.json has no receipt-bound stream; its import hash is recorded,
but cannot retroactively authenticate that stream. Codex events must match JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import fair_execution as fair
from .agent_store import DEFAULT_MAX_ARTIFACT_BYTES, AgentStore, _validate_artifact_name
from .api_equivalent_cost import ARTIFACT_NAME
from .paths import ROOT

LOCAL_ROOT = ROOT / "data/local"
RECEIPT_ARTIFACT = "fair_execution_receipt.json"
EVENTS_ARTIFACT = "fair_execution_events.json"
_RAW_NAMES = frozenset(
    {
        "prompt.txt",
        "public_inputs.json",
        "config.toml",
        "isolation.json",
        "stderr.txt",
        "final.json",
        "events.jsonl",
        "attempt.json",
        "tool_audit.json",
        "fair_python_preflight.json",
    }
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _new_database(path: Path) -> Path:
    path = Path(path).absolute()
    root = LOCAL_ROOT.absolute()
    _require(
        root.resolve() == root
        and path.resolve() == path
        and path.is_relative_to(root)
        and path != root,
        "Database must be a new, unaliased path under data/local",
    )
    for candidate in (path, *(Path(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal"))):
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(f"Database or SQLite sidecar already exists: {candidate}")
    return path


def _media_type(name):
    return {
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".toml": "application/toml",
        ".md": "text/markdown",
        ".txt": "text/plain",
    }.get(Path(name).suffix.lower(), "application/octet-stream")


def _snapshot(run: Path, *, contract="response"):
    plan = fair.read_json(run / "plan.json")
    bundle = fair.read_json(run / "public_bundle.json")
    if contract == "response":
        receipts = fair.verify_run(run)
    elif contract == "artifacts":
        from .artifact_execution import verify_run

        receipts = verify_run(run)
    else:
        raise ValueError("Unknown fair execution contract")
    _require(receipts and len(receipts) == len(plan["cells"]), "Incomplete fair round")
    _require(
        fair.digest({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"]
        and fair.digest(plan["protocol"]) == plan["protocol_sha256"]
        and fair.digest(bundle) == plan["bundle_sha256"],
        "Plan/bundle changed during verification",
    )
    attempts, ids, event_sources = [], set(), []
    for index, receipt in enumerate(receipts):
        folder = run / f"cell_{index:04d}"
        _require(
            receipt["plan_sha256"] == plan["plan_sha256"]
            and receipt["protocol_sha256"] == plan["protocol_sha256"]
            and receipt["bundle_sha256"] == plan["bundle_sha256"]
            and receipt["cell"] == plan["cells"][index]
            and receipt["record"].get("status") == "submitted_ungraded",
            "Receipt does not match the completed snapshot",
        )
        record = dict(receipt["record"])
        attempt_id = record.get("attempt_id")
        _require(
            isinstance(attempt_id, str) and attempt_id.strip() and attempt_id not in ids,
            "Missing/duplicate original attempt_id",
        )
        ids.add(attempt_id)
        _require(
            record.get("run_id", plan["round_id"]) == plan["round_id"],
            "Original attempt run_id does not match the fair round",
        )
        _require(
            "api_equivalent_cost" not in record, "Caller-supplied api_equivalent_cost is forbidden"
        )
        _require(
            isinstance(record.get("started_at"), str) and record["started_at"].strip(),
            "Missing original attempt start time",
        )
        raw = {}
        for name, sha in receipt["artifact_sha256"].items():
            _validate_artifact_name(name)
            _require(
                name not in (ARTIFACT_NAME, RECEIPT_ARTIFACT, EVENTS_ARTIFACT)
                and (
                    name in _RAW_NAMES
                    or name in plan["protocol"]["common"]["required_artifacts"]
                    or re.fullmatch(r"(?:request|response)_[0-9]{2}\.json", name)
                ),
                "Only original public adapter artifacts may be imported",
            )
            content = fair._regular(folder / "raw" / name)
            _require(
                hashlib.sha256(content).hexdigest() == sha, "Artifact changed after verification"
            )
            raw[name] = content
        _require(
            json.loads(raw["attempt.json"]) == receipt["record"],
            "Original attempt.json differs from receipt record",
        )
        events_raw = fair._regular(folder / "events.json")
        events = json.loads(events_raw)
        _require(
            isinstance(events, list) and all(isinstance(e, dict) for e in events),
            "Expected original event objects",
        )
        fair.encoded(events)
        if receipt["cell"]["provider"] == "codex":
            _require("events.jsonl" in raw, "Missing receipt-bound Codex events")
            _require(
                [json.loads(line) for line in raw["events.jsonl"].splitlines()] == events,
                "Events differ from receipt-bound Codex stream",
            )
        next_sequence = 1
        for event in events:
            sequence = event.get("sequence", next_sequence)
            _require(
                type(sequence) is int and sequence >= next_sequence,
                "Invalid/duplicate/out-of-order event sequence",
            )
            next_sequence = sequence + 1
        receipt_raw = fair._regular(folder / "receipt.json")
        _require(json.loads(receipt_raw) == receipt, "Receipt changed after verification")
        _require(
            set(receipt)
            == {
                "schema",
                "plan_sha256",
                "protocol_sha256",
                "protocol_id",
                "protocol_version",
                "runtime_sha256",
                "bundle_sha256",
                "round_id",
                "cell",
                "harness",
                "procedural_verified",
                "identical_harness",
                "record",
                "artifact_sha256",
            },
            "Receipt contains non-adapter metadata",
        )
        record.setdefault("run_id", plan["round_id"])
        raw[RECEIPT_ARTIFACT] = receipt_raw
        raw[EVENTS_ARTIFACT] = events_raw
        attempts.append((record, events, raw))
        event_sources.append(
            {
                "attempt_id": attempt_id,
                "sha256": hashlib.sha256(events_raw).hexdigest(),
                "receipt_bound": receipt["cell"]["provider"] == "codex",
            }
        )
    native = {p: plan["protocol"]["native"][p] for p in plan["providers"]}
    single = next(iter(native.values())) if len(native) == 1 else None
    metadata = {
        "run_id": plan["round_id"],
        "status": "importing",
        "started_at": min(record["started_at"] for record, _, _ in attempts),
        "harness": "fair_execution_v1",
        "development": True,
        "model_requested": single["model"] if single else None,
        "reasoning_effort": single["reasoning_effort"] if single else None,
        "native": native,
        "providers": plan["providers"],
        "conditions": plan["conditions"],
        "condition": plan["conditions"][0] if len(plan["conditions"]) == 1 else None,
        "dataset_id": bundle["dataset_id"],
        "dataset_version": bundle["dataset_version"],
        "protocol_id": plan["protocol"]["protocol_id"],
        "protocol_version": plan["protocol"]["version"],
        "protocol_sha256": plan["protocol_sha256"],
        "bundle_sha256": plan["bundle_sha256"],
        "plan_sha256": plan["plan_sha256"],
        "runtime_sha256": fair.digest(plan["runtime"]),
        "event_sources": event_sources,
    }
    return metadata, attempts


def import_run(run: Path, db: Path, *, contract="response") -> dict:
    """Verify everything before writing; publish only a completed new database.

    Destination must be under data/local with no SQLite sidecars. Publication
    requires same-filesystem hard links; unsupported filesystems fail closed.
    Original IDs/records are retained, adding only the missing Codex run linkage.
    All fair runs keep development labeling; no corpus approval is inferred.
    """
    db = _new_database(db)
    metadata, attempts = _snapshot(Path(run), contract=contract)
    largest = max(len(content) for _, _, raw in attempts for content in raw.values())
    db.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fair-workbench-", dir=db.parent) as temporary:
        staged = Path(temporary) / "import.sqlite3"
        with AgentStore(
            staged, max_artifact_bytes=max(DEFAULT_MAX_ARTIFACT_BYTES, largest)
        ) as store:
            store.create_run(metadata)
            for record, events, artifacts in attempts:
                store.save_attempt(record)
                for event in events:
                    store.append_event(record["attempt_id"], event)
                for name, content in artifacts.items():
                    store.save_artifact(record["attempt_id"], name, content, _media_type(name))
            store.finish_run(
                metadata["run_id"], {"status": "completed", "attempted": len(attempts)}
            )
        _new_database(db)
        os.link(staged, db)
    return {
        "run_id": metadata["run_id"],
        "status": "completed",
        "attempts": len(attempts),
        "db": str(db),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--contract", choices=("response", "artifacts"), default="response")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(import_run(args.run, args.db, contract=args.contract), ensure_ascii=True, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, sqlite3.Error) as exc:
        print(f"fair-workbench: blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
