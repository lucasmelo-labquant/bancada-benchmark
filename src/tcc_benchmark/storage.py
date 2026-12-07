from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from tcc_benchmark.schemas import EvaluationResult, RunResult, RunSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    spec_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS responses (
    response_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    repetition INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_seconds REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    generation_cost_usd REAL,
    retrieval_input_tokens INTEGER NOT NULL,
    retrieval_cost_usd REAL NOT NULL,
    cost_usd REAL,
    cost_brl REAL,
    payload_json TEXT,
    retrieved_json TEXT NOT NULL,
    raw_response_json TEXT,
    error TEXT,
    result_json TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
CREATE TABLE IF NOT EXISTS evaluations (
    response_id TEXT PRIMARY KEY,
    evaluator TEXT NOT NULL,
    content_correct INTEGER,
    evidence_valid INTEGER,
    verified_correct INTEGER,
    numeric_error REAL,
    notes TEXT,
    evaluation_json TEXT NOT NULL,
    FOREIGN KEY(response_id) REFERENCES responses(response_id)
);
CREATE TABLE IF NOT EXISTS run_identities (
    run_id TEXT PRIMARY KEY,
    identity_json TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
CREATE INDEX IF NOT EXISTS responses_slot
    ON responses(run_id, item_id, mode, repetition, provider, model_key, model_id);
CREATE VIEW IF NOT EXISTS latest_responses AS
    SELECT r.* FROM responses r
    WHERE NOT EXISTS (
        SELECT 1 FROM responses newer
        WHERE newer.run_id = r.run_id AND newer.item_id = r.item_id
          AND newer.mode = r.mode AND newer.repetition = r.repetition
          AND newer.provider = r.provider AND newer.model_key = r.model_key
          AND newer.model_id = r.model_id AND newer.rowid > r.rowid
    );
CREATE TRIGGER IF NOT EXISTS responses_append_only_insert
    BEFORE INSERT ON responses
    WHEN EXISTS (SELECT 1 FROM responses WHERE response_id = NEW.response_id)
    BEGIN SELECT RAISE(ABORT, 'response attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS responses_append_only_update
    BEFORE UPDATE ON responses
    BEGIN SELECT RAISE(ABORT, 'response attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS responses_append_only_delete
    BEFORE DELETE ON responses
    BEGIN SELECT RAISE(ABORT, 'response attempts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS run_identities_append_only_insert
    BEFORE INSERT ON run_identities
    WHEN EXISTS (SELECT 1 FROM run_identities WHERE run_id = NEW.run_id)
    BEGIN SELECT RAISE(ABORT, 'run identities are immutable'); END;
CREATE TRIGGER IF NOT EXISTS run_identities_append_only_update
    BEFORE UPDATE ON run_identities
    BEGIN SELECT RAISE(ABORT, 'run identities are immutable'); END;
CREATE TRIGGER IF NOT EXISTS run_identities_append_only_delete
    BEFORE DELETE ON run_identities
    BEGIN SELECT RAISE(ABORT, 'run identities are immutable'); END;
"""

LEGACY_CONDITION_REPLACEMENTS = {
    "c1_web_only": "c3_web_search",
    "c1_web_search": "c3_web_search",
    "c2_oracle_context": "c1_oracle_context",
    "c3_corpus_retrieval": "c2_corpus_retrieval",
}


def migrate_condition_numbering(connection: sqlite3.Connection) -> int:
    """Historical, explicit migration; never called when opening an append-only store.

    Stores with append-only guards reject rewriting responses. Legacy condition names
    are instead normalized in memory by load_run; original rows and IDs stay intact.
    """
    if connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'trigger' "
        "AND name = 'responses_append_only_update'"
    ).fetchone():
        raise ValueError("Condition migration cannot rewrite an append-only store.")
    columns = {
        "runs": ("spec_json",),
        "responses": ("response_id", "mode", "result_json"),
        "evaluations": ("response_id", "evaluation_json"),
    }
    replacements = [
        (legacy, f"__legacy_condition_{index}__", current)
        for index, (legacy, current) in enumerate(LEGACY_CONDITION_REPLACEMENTS.items(), start=1)
    ]
    changed = 0
    for table, table_columns in columns.items():
        for column in table_columns:
            for legacy, sentinel, _ in replacements:
                cursor = connection.execute(
                    f"UPDATE {table} SET {column} = replace({column}, ?, ?) "
                    f"WHERE instr({column}, ?) > 0",
                    (legacy, sentinel, legacy),
                )
                changed += max(cursor.rowcount, 0)
            for _, sentinel, current in replacements:
                connection.execute(
                    f"UPDATE {table} SET {column} = replace({column}, ?, ?) "
                    f"WHERE instr({column}, ?) > 0",
                    (sentinel, current, sentinel),
                )
    connection.commit()
    return changed


def _bool_to_int(value: bool | None) -> int | None:
    return None if value is None else int(value)


def _legacy_spec(value: Any) -> Any:
    if isinstance(value, str):
        return LEGACY_CONDITION_REPLACEMENTS.get(value, value)
    if isinstance(value, list):
        return [_legacy_spec(entry) for entry in value]
    if isinstance(value, dict):
        return {key: _legacy_spec(entry) for key, entry in value.items()}
    return value


class ResultStore:
    """Append-only response attempts, with optional explicit latest-slot projections.

    Existing response rows/IDs are retained byte-for-byte. New schema objects are
    additive. Evaluations remain the legacy per-response assessment table, not an
    append-only adjudication ledger; independent re-evaluations belong elsewhere.
    """

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def create_run(
        self,
        run_id: str,
        created_at: str,
        dataset_id: str,
        dataset_version: str,
        spec: RunSpec,
        *,
        identity: dict[str, Any] | None = None,
    ) -> None:
        """Create a run and its optional resume identity atomically; never upsert."""
        identity_json = (
            json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False)
            if identity is not None
            else None
        )
        with self.connection:
            self.connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                (run_id, created_at, dataset_id, dataset_version, spec.model_dump_json()),
            )
            if identity_json is not None:
                self.connection.execute(
                    "INSERT INTO run_identities VALUES (?, ?)", (run_id, identity_json)
                )

    def load_run(self, run_id: str) -> tuple[str, str, RunSpec]:
        row = self.connection.execute(
            "SELECT dataset_id, dataset_version, spec_json FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown run_id: {run_id}")
        dataset_id, dataset_version, spec_json = row
        return (
            str(dataset_id),
            str(dataset_version),
            RunSpec.model_validate(_legacy_spec(json.loads(spec_json))),
        )

    def load_run_identity(self, run_id: str) -> dict[str, Any] | None:
        """Return the stored resume contract, or None for an unverified legacy run."""
        row = self.connection.execute(
            "SELECT identity_json FROM run_identities WHERE run_id = ?", (run_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def slot_succeeded(self, run_id: str, item_id: str, mode: str, repetition: int) -> bool:
        """Any saved success completes this slot; a later error cannot undo it."""
        return (
            self.connection.execute(
                "SELECT 1 FROM responses WHERE run_id = ? AND item_id = ? AND mode = ? "
                "AND repetition = ? AND status = 'success' LIMIT 1",
                (run_id, item_id, mode, repetition),
            ).fetchone()
            is not None
        )

    def response_status(self, response_id: str) -> str | None:
        row = self.connection.execute(
            "SELECT status FROM responses WHERE response_id = ?", (response_id,)
        ).fetchone()
        return str(row[0]) if row else None

    def save_result(self, result: RunResult) -> None:
        """Insert exactly one immutable attempt; duplicate IDs raise IntegrityError.

        A retry must have a fresh response_id. No existing payload, error, cost,
        timestamp or response-bound evaluation is replaced, even for identical data.
        """
        self.connection.execute(
            """INSERT INTO responses VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )""",
            (
                result.response_id,
                result.run_id,
                result.item_id,
                result.mode.value,
                result.repetition,
                result.provider,
                result.model_key,
                result.model_id,
                result.status,
                result.latency_seconds,
                result.usage.input_tokens,
                result.usage.output_tokens,
                result.usage.total_tokens,
                result.generation_cost_usd,
                result.retrieval_input_tokens,
                result.retrieval_cost_usd,
                result.cost_usd,
                result.cost_brl,
                result.payload.model_dump_json() if result.payload else None,
                json.dumps(
                    [chunk.model_dump(mode="json") for chunk in result.retrieved_chunks],
                    ensure_ascii=False,
                ),
                json.dumps(result.raw_response, ensure_ascii=False)
                if result.raw_response is not None
                else None,
                result.error,
                result.model_dump_json(),
            ),
        )
        self.connection.commit()

    def save_evaluation(self, evaluation: EvaluationResult) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO evaluations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                evaluation.response_id,
                evaluation.evaluator,
                _bool_to_int(evaluation.content_correct),
                _bool_to_int(evaluation.evidence_valid),
                _bool_to_int(evaluation.verified_correct),
                evaluation.numeric_error,
                evaluation.notes,
                evaluation.model_dump_json(),
            ),
        )
        self.connection.commit()

    def response_frame(self, *, latest_only: bool = False) -> pd.DataFrame:
        """Return every attempt by default, ordered by insertion, with its evaluation.

        latest_only=True explicitly selects the last persisted attempt for each
        (run, item, condition, repetition, provider, model key, model ID) slot.
        This projection is for summaries, never the audit/cost history. Old IDs
        and JSON remain unchanged; callers must not infer slots by parsing IDs.
        """
        table = "latest_responses" if latest_only else "responses"
        order = "r.run_id, r.item_id, r.mode, r.repetition" if latest_only else "r.rowid"
        return pd.read_sql_query(
            f"""SELECT r.*, e.evaluator, e.content_correct, e.evidence_valid,
                      e.verified_correct, e.numeric_error, e.notes AS evaluation_notes
               FROM {table} r LEFT JOIN evaluations e USING(response_id) ORDER BY {order}""",
            self.connection,
        )

    def run_status_counts(self, run_id: str, *, latest_only: bool = True) -> dict[str, int]:
        """Slot status by default (legacy CLI); False counts all technical attempts."""
        table = "latest_responses" if latest_only else "responses"
        rows = self.connection.execute(
            f"SELECT status, COUNT(*) FROM {table} WHERE run_id = ? GROUP BY status",
            (run_id,),
        ).fetchall()
        return {str(status): int(count) for status, count in rows}

    def run_error_categories(self, run_id: str, *, latest_only: bool = False) -> dict[str, int]:
        """Historical failures by default; latest_only=True limits to current slots."""
        table = "latest_responses" if latest_only else "responses"
        rows = self.connection.execute(
            f"SELECT error FROM {table} WHERE run_id = ? AND status = 'error'", (run_id,)
        ).fetchall()
        categories: dict[str, int] = {}
        for (error,) in rows:
            message = str(error or "")
            if "PerDay" in message:
                category = "daily_quota"
            elif "429 RESOURCE_EXHAUSTED" in message:
                category = "rate_limit"
            elif "503 UNAVAILABLE" in message:
                category = "provider_unavailable"
            elif "ValidationError" in message:
                category = "invalid_response"
            else:
                category = "other"
            categories[category] = categories.get(category, 0) + 1
        return categories

    def export_csv(self, output_path: Path) -> None:
        """Export all attempts, including failures superseded in a slot projection."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.response_frame().to_csv(output_path, index=False)
