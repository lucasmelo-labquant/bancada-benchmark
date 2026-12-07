from __future__ import annotations

import hashlib
import inspect
import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tcc_benchmark.config import ModelConfig, calculate_cost
from tcc_benchmark.evaluation import evaluate_deterministic
from tcc_benchmark.providers.base import GenerationProvider, system_instruction, user_prompt
from tcc_benchmark.retrieval import (
    BM25Retriever,
    DenseRetriever,
    ReciprocalRankFusionRetriever,
    Retriever,
)
from tcc_benchmark.schemas import (
    AnswerPayload,
    BenchmarkDataset,
    BenchmarkItem,
    ExecutionMode,
    RetrievedChunk,
    ReviewStatus,
    RunResult,
    RunSpec,
    Usage,
)
from tcc_benchmark.storage import ResultStore

ContextResolver = Callable[[BenchmarkItem, ExecutionMode, RunSpec], list[RetrievedChunk]]


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _class_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _implementation_hash(value: Any) -> str | None:
    try:
        path = inspect.getsourcefile(value if inspect.isfunction(value) else type(value))
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except (TypeError, OSError):
        return None


def _retriever_identity(retriever: Retriever | None) -> dict[str, Any] | None:
    """Fingerprint public retrieval inputs, never clients, credentials or query caches."""
    if retriever is None:
        return None
    identity: dict[str, Any] = {"class": _class_name(retriever)}
    if type(retriever) is BM25Retriever:
        identity.update(
            chunks_sha256=_fingerprint(retriever.chunks), k1=retriever.k1, b=retriever.b
        )
    elif type(retriever) is ReciprocalRankFusionRetriever:
        identity.update(
            rank_constant=retriever.rank_constant,
            children=[_retriever_identity(child) for child in retriever.retrievers],
        )
    elif type(retriever) is DenseRetriever:
        vectors = retriever.embeddings
        identity.update(
            chunks_sha256=_fingerprint(retriever.chunks),
            vectors_sha256=hashlib.sha256(vectors.tobytes()).hexdigest(),
            vector_shape=list(vectors.shape),
            vector_dtype=str(vectors.dtype),
            embedder_class=_class_name(retriever.embedder),
            embedding_model_id=retriever.embedder.model_id,
            embedding_price=retriever.embedder.usd_per_million_tokens,
            embedding_dimensions=getattr(retriever.embedder, "output_dimensionality", None),
        )
    else:
        raise ValueError(
            "Custom retrievers require context_resolver and an explicit context_identity."
        )
    return identity


def load_dataset(path: Path) -> BenchmarkDataset:
    return BenchmarkDataset.model_validate_json(path.read_text(encoding="utf-8"))


def _format_context(chunks: list[RetrievedChunk]) -> str:
    sections = []
    for chunk in chunks:
        page = (
            f"paginas {chunk.page_start}-{chunk.page_end}"
            if chunk.page_start and chunk.page_end and chunk.page_start != chunk.page_end
            else f"pagina {chunk.page_start}"
            if chunk.page_start
            else "pagina nao identificada"
        )
        sections.append(f"[{chunk.document_id}; {page}; trecho {chunk.chunk_id}]\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


def _oracle_chunks(
    item: BenchmarkItem, all_chunks: list[dict], top_k: int, *, require_complete: bool = False
) -> list[RetrievedChunk]:
    """Retain legacy diagnostics; execution uses the strict oracle_context entry point."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Oracle chunk budget must be a positive integer")
    expected = {(source.document_id, source.page) for source in item.evidence}
    covered = set()
    selected = []
    for chunk in all_chunks:
        matches = set()
        for document_id, page in expected:
            page_match = page is None or (
                chunk.get("page_start") is not None
                and chunk["page_start"] <= page <= (chunk.get("page_end") or chunk["page_start"])
            )
            if not require_complete and chunk.get("page_start") is None:
                page_match = True
            if chunk["document_id"] == document_id and page_match:
                matches.add((document_id, page))
        if matches:
            selected.append(chunk)
            covered.update(matches)
    if require_complete and expected - covered:
        raise ValueError(
            "Oracle context is missing annotated document/page evidence; prepare the packet first"
        )
    if require_complete and len(selected) > top_k:
        raise ValueError(
            "Oracle context exceeds the declared chunk budget; silent evidence truncation is forbidden"
        )
    return [
        RetrievedChunk(
            chunk_id=chunk["chunk_id"],
            document_id=chunk["document_id"],
            document_title=chunk["document_title"],
            page_start=chunk.get("page_start"),
            page_end=chunk.get("page_end"),
            text=chunk["text"],
            score=1.0,
            rank=rank,
            retriever="oracle",
        )
        for rank, chunk in enumerate(selected[:top_k], start=1)
    ]


def oracle_context(item: BenchmarkItem, all_chunks: list[dict], top_k: int) -> list[RetrievedChunk]:
    """Block incomplete packets before generation; page coverage is not semantic sufficiency."""
    return _oracle_chunks(item, all_chunks, top_k, require_complete=True)


class BenchmarkRunner:
    """Independent calls with immutable attempt IDs and a fail-closed resume contract.

    run() still returns the run_id string. response_id identifies an individual
    attempt, not a slot: retries append a UUID suffix and never replace failures.
    A slot is identified by run_id, item_id, mode and repetition; the run pins its
    provider/model/configuration. Legacy runs without fingerprints remain readable
    but cannot be resumed safely: create a new run rather than blessing old data.

    context_resolver, when supplied, owns C0/C1/C2 context preparation and must
    return public RetrievedChunk objects only (never answer keys or rubrics).
    context_identity is a nonempty JSON object describing its audited snapshot,
    budgets and configuration; changing it prevents resume. Include a version or
    code hash there when the resolver implementation changes. Resolver-side costs
    are not measured by this hook and must be recorded by the integrating layer.
    """

    def __init__(
        self,
        *,
        provider: GenerationProvider,
        model: ModelConfig,
        store: ResultStore,
        retriever: Retriever | None = None,
        all_chunks: list[dict] | None = None,
        context_resolver: ContextResolver | None = None,
        context_identity: dict[str, Any] | None = None,
    ):
        self.provider = provider
        self.model = model
        self.store = store
        self.retriever = retriever
        self.all_chunks = all_chunks or []
        if context_identity is not None and not isinstance(context_identity, dict):
            raise ValueError("context_identity must be a JSON object.")
        if context_resolver is not None and not context_identity:
            raise ValueError("context_resolver requires a nonempty context_identity.")
        if context_resolver is None and context_identity is not None:
            raise ValueError("context_identity requires context_resolver.")
        self.context_resolver = context_resolver
        self.context_identity = (
            json.loads(json.dumps(context_identity, allow_nan=False))
            if context_identity is not None
            else None
        )

    def _run_identity(self, dataset: BenchmarkDataset, spec: RunSpec) -> dict[str, Any]:
        documentary = any(
            mode in {ExecutionMode.ORACLE_CONTEXT, ExecutionMode.CORPUS_RETRIEVAL}
            for mode in spec.modes
        )
        prompts = [
            (item.item_id, mode.value, system_instruction(item, mode), user_prompt(item, None))
            for item in dataset.items
            for mode in spec.modes
        ]
        return {
            "contract": "legacy-runner-append-only-v1",
            "dataset_sha256": _fingerprint(dataset.model_dump(mode="json")),
            "model": self.model.model_dump(mode="json"),
            "provider_class": _class_name(self.provider),
            "provider_name": self.provider.name,
            "provider_implementation_sha256": _implementation_hash(self.provider),
            "runner_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "spec": spec.model_dump(mode="json"),
            "prompts_sha256": _fingerprint(prompts),
            "answer_schema_sha256": _fingerprint(AnswerPayload.model_json_schema()),
            "context_resolver": (
                {
                    "callable": (
                        f"{getattr(self.context_resolver, '__module__', '')}."
                        f"{getattr(self.context_resolver, '__qualname__', type(self.context_resolver).__qualname__)}"
                    ),
                    "identity_sha256": _fingerprint(self.context_identity),
                    "identity": self.context_identity,
                    "implementation_sha256": _implementation_hash(self.context_resolver),
                }
                if self.context_resolver is not None
                else None
            ),
            "chunks_sha256": (
                _fingerprint(self.all_chunks)
                if documentary and self.context_resolver is None
                else None
            ),
            "retriever": (
                _retriever_identity(self.retriever)
                if ExecutionMode.CORPUS_RETRIEVAL in spec.modes and self.context_resolver is None
                else None
            ),
        }

    def run(
        self,
        dataset: BenchmarkDataset,
        spec: RunSpec,
        *,
        allow_draft: bool = False,
        resume_run_id: str | None = None,
    ) -> str:
        """Return run_id; resume retries only unfinished slots after identity checks.

        Each saved response/evaluation keeps its unique attempt ID. No gabarito or
        private evaluation is needed for contextual resolution. Calls made inside
        a provider's own retry loop are outside this runner-level attempt ledger.
        """
        if self.provider.name != spec.provider or self.model.provider != spec.provider:
            raise ValueError("Provider, model and RunSpec provider identities must match.")
        if self.model.key != spec.model_key:
            raise ValueError("Model key does not match the experimental specification.")
        if not spec.modes or len(spec.modes) != len(set(spec.modes)):
            raise ValueError("Experimental modes must be nonempty and unique.")
        if dataset.status == ReviewStatus.DRAFT and not allow_draft:
            raise ValueError(
                "Draft datasets require --allow-draft and cannot support final claims."
            )
        identity = self._run_identity(dataset, spec)
        if resume_run_id:
            stored_dataset_id, stored_dataset_version, stored_spec = self.store.load_run(
                resume_run_id
            )
            if (stored_dataset_id, stored_dataset_version) != (
                dataset.dataset_id,
                dataset.version,
            ):
                raise ValueError("The dataset id or version does not match the run being resumed.")
            if stored_spec != spec:
                raise ValueError(
                    "The experimental specification does not match the run being resumed."
                )
            stored_identity = self.store.load_run_identity(resume_run_id)
            if stored_identity is None:
                raise ValueError(
                    "Legacy run has no verified execution identity and cannot be resumed; "
                    "preserve it and create a new run."
                )
            if stored_identity != identity:
                raise ValueError(
                    "Execution identity changed (dataset content, model/config, prompts or "
                    "context/retrieval snapshot); create a new run."
                )
            run_id = resume_run_id
        else:
            run_id = datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
            created_at = datetime.now(UTC).isoformat()
            self.store.create_run(
                run_id, created_at, dataset.dataset_id, dataset.version, spec, identity=identity
            )

        for item in dataset.items:
            for mode in spec.modes:
                for repetition in range(1, spec.repetitions + 1):
                    if self.store.slot_succeeded(run_id, item.item_id, mode.value, repetition):
                        continue
                    result = self._run_one(run_id, dataset, item, mode, repetition, spec)
                    self.store.save_result(result)
                    self.store.save_evaluation(evaluate_deterministic(item, result))
                    if result.error and "PerDay" in result.error:
                        return run_id
        return run_id

    def _run_one(
        self,
        run_id: str,
        dataset: BenchmarkDataset,
        item: BenchmarkItem,
        mode: ExecutionMode,
        repetition: int,
        spec: RunSpec,
    ) -> RunResult:
        response_id = f"{run_id}::{item.item_id}::{mode.value}::r{repetition}::a{uuid.uuid4().hex}"
        retrieved: list[RetrievedChunk] = []
        retrieval_input_tokens = 0
        retrieval_cost_usd = 0.0
        started_at = datetime.now(UTC).isoformat()
        started = time.perf_counter()
        try:
            if self.context_resolver is not None and mode in {
                ExecutionMode.CLOSED_BOOK,
                ExecutionMode.ORACLE_CONTEXT,
                ExecutionMode.CORPUS_RETRIEVAL,
            }:
                resolved = self.context_resolver(item, mode, spec)
                if not isinstance(resolved, list):
                    raise ValueError("context_resolver must return a list of RetrievedChunk.")
                retrieved = [RetrievedChunk.model_validate(chunk) for chunk in resolved]
                if mode == ExecutionMode.CLOSED_BOOK and retrieved:
                    raise ValueError("C0 cannot receive documentary context from a resolver.")
                if len(retrieved) > spec.retrieval_top_k:
                    raise ValueError("Resolved context exceeds the declared chunk budget.")
            elif mode == ExecutionMode.ORACLE_CONTEXT:
                retrieved = oracle_context(item, self.all_chunks, spec.retrieval_top_k)
            elif mode == ExecutionMode.CORPUS_RETRIEVAL:
                if self.retriever is None:
                    raise ValueError("Corpus retrieval mode requires a retriever.")
                retrieved = self.retriever.search(item.question, spec.retrieval_top_k)
                retrieval_input_tokens = self.retriever.last_query_tokens
                retrieval_cost_usd = self.retriever.last_query_cost_usd
            context = _format_context(retrieved) if retrieved else None
            response = self.provider.generate(
                model=self.model,
                item=item,
                mode=mode,
                context=context,
                max_output_tokens=spec.max_output_tokens,
                temperature=spec.temperature,
                seed=spec.seed,
            )
            latency = time.perf_counter() - started
            generation_cost_usd = (
                calculate_cost(
                    self.model.pricing,
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                    response.usage.web_search_calls,
                )
                if response.usage_observed
                else None
            )
            cost_usd = (
                generation_cost_usd + retrieval_cost_usd
                if generation_cost_usd is not None
                else None
            )
            cost_brl = (
                cost_usd * spec.usd_brl_rate
                if cost_usd is not None and spec.usd_brl_rate is not None
                else None
            )
            return RunResult(
                run_id=run_id,
                response_id=response_id,
                dataset_id=dataset.dataset_id,
                dataset_version=dataset.version,
                item_id=item.item_id,
                mode=mode,
                repetition=repetition,
                provider=self.provider.name,
                model_key=self.model.key,
                model_id=self.model.model_id,
                started_at=started_at,
                latency_seconds=latency,
                status="success",
                payload=response.payload,
                retrieved_chunks=retrieved,
                usage=response.usage,
                generation_cost_usd=generation_cost_usd,
                retrieval_input_tokens=retrieval_input_tokens,
                retrieval_cost_usd=retrieval_cost_usd,
                cost_usd=cost_usd,
                cost_brl=cost_brl,
                raw_response=response.raw_response,
            )
        except Exception as exc:  # noqa: BLE001 - API failures are experimental observations.
            raw_response = getattr(exc, "raw_response", None)
            if raw_response is None:
                body = getattr(exc, "body", None) or getattr(exc, "details", None)
                if isinstance(body, dict):
                    raw_response = {"provider_error_body": body}
            reported_usage = getattr(exc, "usage", None)
            try:
                usage = (
                    Usage.model_validate(reported_usage) if reported_usage is not None else Usage()
                )
            except (TypeError, ValueError):
                # A malformed usage field must not erase the original failed response.
                usage = Usage()
                reported_usage = None
            generation_cost_usd = (
                calculate_cost(
                    self.model.pricing,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.web_search_calls,
                )
                if reported_usage is not None
                else None
            )
            cost_usd = (
                generation_cost_usd + retrieval_cost_usd
                if generation_cost_usd is not None
                else None
            )
            return RunResult(
                run_id=run_id,
                response_id=response_id,
                dataset_id=dataset.dataset_id,
                dataset_version=dataset.version,
                item_id=item.item_id,
                mode=mode,
                repetition=repetition,
                provider=self.provider.name,
                model_key=self.model.key,
                model_id=self.model.model_id,
                started_at=started_at,
                latency_seconds=time.perf_counter() - started,
                status="error",
                retrieved_chunks=retrieved,
                raw_response=raw_response,
                usage=usage,
                generation_cost_usd=generation_cost_usd,
                retrieval_input_tokens=retrieval_input_tokens,
                retrieval_cost_usd=retrieval_cost_usd,
                cost_usd=cost_usd,
                cost_brl=(
                    cost_usd * spec.usd_brl_rate
                    if cost_usd is not None and spec.usd_brl_rate is not None
                    else None
                ),
                error=f"{type(exc).__name__}: {exc}",
            )
