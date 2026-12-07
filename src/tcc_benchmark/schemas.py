from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecutionMode(StrEnum):
    CLOSED_BOOK = "c0_closed_book"
    ORACLE_CONTEXT = "c1_oracle_context"
    CORPUS_RETRIEVAL = "c2_corpus_retrieval"
    WEB_SEARCH = "c3_web_search"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    FROZEN = "frozen"


class TaskFamily(StrEnum):
    MARKET_KNOWLEDGE = "market_knowledge"
    DOCUMENT_LOOKUP = "document_lookup"
    REGULATORY = "regulatory"
    QUANTITATIVE = "quantitative"
    MULTI_DOCUMENT = "multi_document"
    ABSTENTION = "abstention"


class EvaluationMethod(StrEnum):
    EXACT = "exact"
    NUMERIC = "numeric"
    CRITERIA = "criteria"
    ABSTENTION = "abstention"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SourceReference(StrictModel):
    document_id: str
    document_title: str
    page: int | None = Field(default=None, ge=1)
    url: str | None = None
    accessed_at: str | None = None
    expected_excerpt: str | None = None


class Criterion(StrictModel):
    criterion_id: str
    description: str
    required: bool = True
    weight: float = Field(default=1.0, gt=0)


class NumericAnswer(StrictModel):
    value: float
    unit: str | None = None
    absolute_tolerance: float = Field(default=0.0, ge=0)
    relative_tolerance: float = Field(default=0.0, ge=0)


class ItemOrigin(StrictModel):
    source_type: Literal[
        "official_document", "certification_question", "scraped_candidate", "synthetic"
    ]
    source_name: str
    url: str | None = None
    accessed_at: str | None = None
    raw_record_id: str | None = None
    license_notes: str | None = None


class BenchmarkItem(StrictModel):
    item_id: str
    version: str = "1.0"
    status: ReviewStatus = ReviewStatus.DRAFT
    task_family: TaskFamily
    question: str
    reference_answer: str
    answerable: bool = True
    risk_level: RiskLevel
    evaluation_method: EvaluationMethod
    criteria: list[Criterion] = Field(default_factory=list)
    numeric_answer: NumericAnswer | None = None
    evidence: list[SourceReference] = Field(default_factory=list)
    global_instruction: str | None = None
    source_provenance: list[ItemOrigin] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_method_payload(self) -> BenchmarkItem:
        if self.evaluation_method == EvaluationMethod.NUMERIC and self.numeric_answer is None:
            raise ValueError("numeric_answer is required for numeric evaluation")
        if self.evaluation_method == EvaluationMethod.ABSTENTION and self.answerable:
            raise ValueError("abstention items must have answerable=false")
        if self.status in {ReviewStatus.REVIEWED, ReviewStatus.FROZEN}:
            if self.evaluation_method == EvaluationMethod.CRITERIA and not self.criteria:
                raise ValueError("criteria are required for criteria-based evaluation")
            pending_tags = {
                "needs_authoring",
                "needs_human_review",
                "needs_answerability_review",
                "needs_source_scope_review",
                "needs_evidence_ingestion",
                "provenance_incomplete",
            }.intersection(self.tags)
            if pending_tags:
                raise ValueError(
                    "reviewed and frozen items cannot carry pending tags: "
                    + ", ".join(sorted(pending_tags))
                )
            if self.question.lstrip().startswith(
                "TODO"
            ) or self.reference_answer.lstrip().startswith("TODO"):
                raise ValueError("reviewed and frozen items cannot contain authoring placeholders")
            if not self.source_provenance:
                raise ValueError("reviewed and frozen items require source provenance")
            for origin in self.source_provenance:
                if origin.source_type != "synthetic" and (not origin.url or not origin.accessed_at):
                    raise ValueError("non-synthetic provenance requires an URL and an access date")
            if self.answerable and not any(
                origin.source_type == "synthetic" for origin in self.source_provenance
            ):
                if not self.evidence:
                    raise ValueError("answerable sourced items require expected evidence")
                for source in self.evidence:
                    if (
                        source.page is None
                        or not source.url
                        or not source.accessed_at
                        or not source.expected_excerpt
                    ):
                        raise ValueError(
                            "expected evidence requires page, URL, access date and excerpt"
                        )
        return self


class DatasetSplit(StrEnum):
    DEVELOPMENT = "development"
    HOLDOUT = "holdout"


class BenchmarkDataset(StrictModel):
    dataset_id: str
    title: str
    version: str
    language: str = "pt-BR"
    status: ReviewStatus = ReviewStatus.DRAFT
    created_at: str
    description: str
    split: DatasetSplit | None = None
    split_seed: int | None = None
    items: list[BenchmarkItem]

    @model_validator(mode="after")
    def unique_item_ids(self) -> BenchmarkDataset:
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("item_id values must be unique")
        if self.status == ReviewStatus.REVIEWED and any(
            item.status != ReviewStatus.REVIEWED for item in self.items
        ):
            raise ValueError("a reviewed dataset can contain only reviewed items")
        if self.status == ReviewStatus.FROZEN and any(
            item.status != ReviewStatus.FROZEN for item in self.items
        ):
            raise ValueError("a frozen dataset can contain only frozen items")
        return self


class Citation(StrictModel):
    document_id: str | None
    page: int | None = Field(ge=1)
    url: str | None
    quote: str | None


class AnswerPayload(StrictModel):
    answer: str
    abstained: bool
    citations: list[Citation]
    calculation: str | None
    confidence: float | None = Field(ge=0, le=1)


class RetrievedChunk(StrictModel):
    chunk_id: str
    document_id: str
    document_title: str
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    text: str
    score: float
    rank: int = Field(ge=1)
    retriever: str


class Usage(StrictModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    web_search_calls: int = Field(default=0, ge=0)


class RunSpec(StrictModel):
    provider: Literal["openai", "gemini", "fireworks", "offline"]
    model_key: str
    modes: list[ExecutionMode]
    repetitions: int = Field(default=1, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0, le=2)
    seed: int | None = None
    max_output_tokens: int = Field(default=4096, ge=64)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    retrieval_method: Literal["bm25", "dense", "hybrid"] = "bm25"
    embedding_provider: Literal["gemini", "openai"] | None = None
    embedding_model_id: str | None = None
    usd_brl_rate: float | None = Field(default=None, gt=0)


class RunResult(StrictModel):
    run_id: str
    response_id: str
    dataset_id: str
    dataset_version: str
    item_id: str
    mode: ExecutionMode
    repetition: int
    provider: str
    model_key: str
    model_id: str
    started_at: str
    latency_seconds: float = Field(ge=0)
    status: Literal["success", "error"]
    payload: AnswerPayload | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    generation_cost_usd: float | None = Field(default=None, ge=0)
    retrieval_input_tokens: int = Field(default=0, ge=0)
    retrieval_cost_usd: float = Field(default=0.0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    cost_brl: float | None = Field(default=None, ge=0)
    error: str | None = None
    raw_response: dict[str, Any] | None = None


class CriterionScore(StrictModel):
    criterion_id: str
    met: bool | None
    score: float | None = Field(default=None, ge=0, le=1)
    rationale: str


class EvaluationResult(StrictModel):
    response_id: str
    evaluated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    evaluator: str
    content_correct: bool | None
    evidence_valid: bool | None
    verified_correct: bool | None
    numeric_error: float | None = None
    criterion_scores: list[CriterionScore] = Field(default_factory=list)
    notes: str | None = None
