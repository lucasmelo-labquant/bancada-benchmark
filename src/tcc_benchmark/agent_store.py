"""Offline agent results, independent of the legacy result database.

Records and artifact content are stored verbatim: callers must exclude secrets,
answer keys and any other material that must not be persisted here.
New harness attempts additionally receive separate API-equivalent metadata;
observed billing fields are never changed and old records are never backfilled.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from tcc_benchmark.api_equivalent_cost import ARTIFACT_NAME, estimate_attempt

DEFAULT_DB_PATH = Path("data/agent_runs/agent_runs.sqlite3")
DEFAULT_MAX_ARTIFACT_BYTES = 5 * 1024 * 1024
SCHEMA_VERSION = 1
TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})

_SCHEMA = (
    """CREATE TABLE agent_runs (
        run_id TEXT PRIMARY KEY NOT NULL,
        started_at TEXT NOT NULL,
        status TEXT NOT NULL,
        record_json TEXT NOT NULL
    )""",
    """CREATE TABLE agent_attempts (
        attempt_id TEXT PRIMARY KEY NOT NULL,
        run_id TEXT NOT NULL REFERENCES agent_runs(run_id),
        status TEXT NOT NULL,
        record_json TEXT NOT NULL
    )""",
    """CREATE TABLE agent_events (
        attempt_id TEXT NOT NULL REFERENCES agent_attempts(attempt_id),
        sequence INTEGER NOT NULL CHECK (sequence > 0),
        event_json TEXT NOT NULL,
        PRIMARY KEY (attempt_id, sequence)
    )""",
    """CREATE TABLE agent_artifacts (
        attempt_id TEXT NOT NULL REFERENCES agent_attempts(attempt_id),
        name TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
        media_type TEXT NOT NULL,
        content BLOB NOT NULL,
        PRIMARY KEY (attempt_id, name)
    )""",
)
_MEDIA_TYPE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+/[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_RESERVED_NAME = re.compile(
    r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9\u00b9\u00b2\u00b3])",
    re.IGNORECASE,
)


def _json_text(record: dict[str, Any]) -> str:
    if not isinstance(record, dict):
        raise TypeError("record must be a dict")
    text = json.dumps(record, ensure_ascii=False, allow_nan=False)
    _validate_json_value(record)
    return text


def _validate_json_value(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            _validate_json_value(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json_value(item)
    elif not isinstance(value, (str, int, float, bool, type(None))):
        raise TypeError("metadata must contain only JSON values")


def _required_text(record: dict[str, Any], *fields: str) -> None:
    for field in fields:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a nonempty string")


def _validate_artifact_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or any(character in '<>:"/\\|?*' or ord(character) < 32 for character in name)
        or "\x7f" in name
        or name.endswith((".", " "))
        or _RESERVED_NAME.fullmatch(name.partition(".")[0].rstrip(" ")) is not None
    ):
        raise ValueError("artifact name must be a safe relative filename without separators")


class AgentStore:
    """Persist runs and immutable attempts, events and artifacts.

    Only an empty database is initialized; unknown schema versions are rejected,
    never migrated. ``read_only=True`` uses SQLite ``mode=ro`` and executes no
    schema writes. Each mutation commits independently and rolls back on error.
    Duplicate primary keys raise ``sqlite3.IntegrityError``. Missing runs during
    finalization and missing artifact content raise ``KeyError``.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_DB_PATH,
        *,
        read_only: bool = False,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> None:
        if (
            isinstance(max_artifact_bytes, bool)
            or not isinstance(max_artifact_bytes, int)
            or max_artifact_bytes < 0
        ):
            raise ValueError("max_artifact_bytes must be a nonnegative integer")
        self.path = Path(path)
        self.read_only = read_only
        self.max_artifact_bytes = max_artifact_bytes
        if read_only:
            self.connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        try:
            if read_only:
                self._check_version()
            else:
                self.connection.execute("PRAGMA foreign_keys = ON")
                with self.connection:
                    self.connection.execute("BEGIN IMMEDIATE")
                    version = self.connection.execute("PRAGMA user_version").fetchone()[0]
                    if version == 0:
                        if self.connection.execute(
                            "SELECT 1 FROM sqlite_master LIMIT 1"
                        ).fetchone():
                            raise ValueError(
                                "Refusing to initialize a nonempty unversioned database"
                            )
                        for statement in _SCHEMA:
                            self.connection.execute(statement)
                        self.connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    self._check_version()
        except BaseException:
            self.connection.close()
            raise

    def _check_version(self) -> None:
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported agent schema version: {version}; expected {SCHEMA_VERSION}"
            )

    def _require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("AgentStore is read-only")

    def create_run(self, record: dict[str, Any]) -> None:
        self._require_writable()
        record_json = _json_text(record)
        _required_text(record, "run_id", "started_at", "status")
        with self.connection:
            self.connection.execute(
                "INSERT INTO agent_runs (run_id, started_at, status, record_json) VALUES (?, ?, ?, ?)",
                (record["run_id"], record["started_at"], record["status"], record_json),
            )

    def finish_run(self, run_id: str, updates: dict[str, Any]) -> None:
        """Merge run metadata once, requiring a terminal status.

        Run identity and start time cannot change. Terminal runs cannot be
        rewritten, and attempt records (including answers) are never updated.
        """
        self._require_writable()
        _json_text(updates)
        _required_text(updates, "status")
        if updates["status"] not in TERMINAL_RUN_STATUSES:
            raise ValueError("finish_run requires a terminal status")
        if {"run_id", "started_at"}.intersection(updates):
            raise ValueError("run_id and started_at are immutable")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT record_json FROM agent_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            record = json.loads(row["record_json"])
            if record["status"] in TERMINAL_RUN_STATUSES:
                raise ValueError("run is already terminal")
            # Only attempts opted in by the new save path carry this metadata.
            # Reopening/finalizing an older run never backfills its attempts.
            for attempt in self.list_attempts(run_id):
                if "api_equivalent_cost" not in attempt:
                    continue
                projection = self._api_equivalent_projection(attempt)
                content = (_json_text(projection) + "\n").encode("utf-8")
                if len(content) > self.max_artifact_bytes:
                    raise ValueError("API-equivalent artifact exceeds the artifact byte limit")
                self.connection.execute(
                    """INSERT INTO agent_artifacts
                       (attempt_id, name, sha256, size_bytes, media_type, content)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        attempt["attempt_id"], ARTIFACT_NAME, hashlib.sha256(content).hexdigest(),
                        len(content), "application/json", content,
                    ),
                )
            record.update(updates)
            self.connection.execute(
                "UPDATE agent_runs SET status = ?, record_json = ? WHERE run_id = ?",
                (record["status"], _json_text(record), run_id),
            )

    def save_attempt(self, record: dict[str, Any]) -> None:
        self._require_writable()
        record_json = _json_text(record)
        _required_text(record, "attempt_id", "run_id", "status")
        if "api_equivalent_cost" in record:
            raise ValueError("api_equivalent_cost is generated by AgentStore, not caller supplied")
        # Generic store records retain their verbatim contract; harness records
        # identify themselves by model or billing (even when usage is missing).
        if any(key in record for key in ("model_id", "model_requested", "billing_basis")):
            record_json = _json_text(record | {"api_equivalent_cost": estimate_attempt(record)})
        with self.connection:
            self.connection.execute(
                """INSERT INTO agent_attempts (attempt_id, run_id, status, record_json)
                   VALUES (?, ?, ?, ?)""",
                (record["attempt_id"], record["run_id"], record["status"], record_json),
            )

    def append_event(self, attempt_id: str, event: dict[str, Any]) -> int:
        """Append an event and return its sequence, starting at 1 per attempt.

        An explicit positive integer ``event['sequence']`` is honored, with
        duplicates rejected. Otherwise the next sequence is assigned atomically.
        ``list_events`` includes this sequence alongside the original metadata.
        """
        self._require_writable()
        _json_text(event)
        sequence = event.get("sequence")
        if "sequence" in event and (type(sequence) is not int or sequence < 1):
            raise ValueError("event sequence must be a positive integer")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            if sequence is None:
                sequence = self.connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM agent_events WHERE attempt_id = ?",
                    (attempt_id,),
                ).fetchone()[0]
            self.connection.execute(
                "INSERT INTO agent_events (attempt_id, sequence, event_json) VALUES (?, ?, ?)",
                (attempt_id, sequence, _json_text(event | {"sequence": sequence})),
            )
        return sequence

    def save_artifact(self, attempt_id: str, name: str, content: bytes, media_type: str) -> None:
        """Store bytes with their hash; MIME labels are plain type/subtype strings."""
        self._require_writable()
        _validate_artifact_name(name)
        if name == ARTIFACT_NAME:
            raise ValueError("API-equivalent cost artifact is generated by AgentStore")
        if not isinstance(content, bytes):
            raise TypeError("artifact content must be bytes")
        if len(content) > self.max_artifact_bytes:
            raise ValueError(f"artifact exceeds the {self.max_artifact_bytes}-byte limit")
        if not isinstance(media_type, str) or _MEDIA_TYPE.fullmatch(media_type) is None:
            raise ValueError("media_type must be a plain MIME type/subtype")
        with self.connection:
            self.connection.execute(
                """INSERT INTO agent_artifacts
                   (attempt_id, name, sha256, size_bytes, media_type, content)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    name,
                    hashlib.sha256(content).hexdigest(),
                    len(content),
                    media_type,
                    content,
                ),
            )

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT record_json FROM agent_runs ORDER BY started_at, run_id"
        ).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    def list_attempts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT record_json FROM agent_attempts WHERE run_id = ? ORDER BY attempt_id", (run_id,)
        ).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    def _api_equivalent_projection(self, attempt: dict[str, Any]) -> dict[str, Any]:
        metadata = attempt.get("api_equivalent_cost", {})
        tariff = metadata.get("pricing") if isinstance(metadata, dict) else None
        if "api_equivalent_cost" in attempt and not isinstance(tariff, dict):
            return {"attempt_id": attempt["attempt_id"], **metadata}
        pricing = tariff.get("snapshot") if isinstance(tariff, dict) else None
        projection = estimate_attempt(
            attempt, self.list_events(attempt["attempt_id"]), pricing=pricing,
        )
        return {"attempt_id": attempt["attempt_id"], **projection}

    def get_api_equivalent_cost(self, attempt_id: str) -> dict[str, Any]:
        """Derive cost from recorded usage/events; SELECT only, including history.

        This is separate from ``list_attempts`` and observed ``cost_usd``. New
        attempts pin their tariff at insertion; historical projections use the
        fixed versioned default. No result, event or artifact is backfilled.
        """
        row = self.connection.execute(
            "SELECT record_json FROM agent_attempts WHERE attempt_id = ?", (attempt_id,),
        ).fetchone()
        if row is None:
            raise KeyError(attempt_id)
        return self._api_equivalent_projection(json.loads(row["record_json"]))

    def list_api_equivalent_costs(self, run_id: str) -> list[dict[str, Any]]:
        """Independent per-attempt projections, without implicit sums or selection."""
        return [self._api_equivalent_projection(a) for a in self.list_attempts(run_id)]

    def list_events(self, attempt_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT event_json FROM agent_events WHERE attempt_id = ? ORDER BY sequence",
            (attempt_id,),
        ).fetchall()
        return [json.loads(row["event_json"]) for row in rows]

    def list_artifacts(self, attempt_id: str) -> list[dict[str, Any]]:
        """Return metadata only, without loading artifact BLOBs."""
        rows = self.connection.execute(
            """SELECT attempt_id, name, sha256, size_bytes, media_type FROM agent_artifacts
               WHERE attempt_id = ? ORDER BY name""",
            (attempt_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def read_artifact(self, attempt_id: str, name: str) -> bytes:
        _validate_artifact_name(name)
        row = self.connection.execute(
            "SELECT content FROM agent_artifacts WHERE attempt_id = ? AND name = ?",
            (attempt_id, name),
        ).fetchone()
        if row is None:
            raise KeyError((attempt_id, name))
        return bytes(row["content"])

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
