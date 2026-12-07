"""Generic, strictly bound offline rubric aggregation; no text judge or financial policy."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation, localcontext
from itertools import product
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

D = Decimal
FORMAT_VERSION = "1.0"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _nonblank(value: str) -> str:
    _require(bool(value.strip()), "Nonblank text required")
    return value


def _identifier(value: str) -> str:
    _require(bool(value) and value == value.strip(), "Nonempty, trimmed identifier required")
    return value


def _decimal_text(value: str) -> str:
    _require(len(value) <= 128, "Decimal string too long")
    try:
        amount = D(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal string") from exc
    _require(amount.is_finite(), "Finite decimal required")
    _require(abs(amount.adjusted()) <= 1000, "Decimal magnitude outside supported range")
    return value


def _digest(value: str) -> str:
    _require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), "Invalid SHA-256")
    return value


ID = Annotated[str, AfterValidator(_identifier)]
Text = Annotated[str, AfterValidator(_nonblank)]
DecimalText = Annotated[str, AfterValidator(_decimal_text)]
Digest = Annotated[str, AfterValidator(_digest)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Series(_Strict):
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    scope: ID


class _ManifestEntry(_Strict):
    item_id: ID
    version: ID
    item_sha256: Digest
    rubric_sha256: Digest


class _Protocol(_Strict):
    protocol_id: ID
    version: ID
    models: list[ID] = Field(min_length=1)
    conditions: list[ID] = Field(min_length=1)
    repetitions: int = Field(gt=0)
    label_dimensions: dict[ID, list[ID]]
    allow_criterion_weights: bool
    cost_series: list[_Series]
    item_manifest: list[_ManifestEntry] = Field(min_length=1)


class _Anchors(_Strict):
    met: Text
    not_met: Text
    partial: Text | None = None


class _Criterion(_Strict):
    criterion_id: ID
    description: Text
    anchors: _Anchors
    weight: DecimalText | None = None

    @model_validator(mode="after")
    def positive_weight(self):
        _require(self.weight is None or D(self.weight) > 0, "Criterion weight must be positive")
        return self


class _CriticalDefinition(_Strict):
    error_id: ID
    description: Text


class _Rubric(_Strict):
    version: ID
    criteria: list[_Criterion] = Field(min_length=1)
    critical_errors: list[_CriticalDefinition]


class _Item(_Strict):
    item_id: ID
    version: ID
    prompt: Text
    labels: dict[ID, ID]
    rubric: _Rubric


class _Binding(_Strict):
    protocol_sha256: Digest
    item_id: ID
    item_version: ID
    item_sha256: Digest
    rubric_sha256: Digest


class _Response(_Strict):
    response_id: ID
    model_id: ID
    condition_id: ID
    repetition: int = Field(gt=0)
    binding: _Binding
    status: Literal["success", "api_error"]
    text: str | None
    response_sha256: Digest | None
    error: Text | None

    @model_validator(mode="after")
    def status_payload(self):
        if self.status == "success":
            _require(self.text is not None and self.error is None, "Invalid success payload")
            _require(self.response_sha256 == text_sha256(self.text), "Response text hash mismatch")
        else:
            _require(
                self.text is None and self.response_sha256 is None and self.error is not None,
                "API errors require error and no content/hash",
            )
        return self


class _Decision(_Strict):
    criterion_id: ID
    state: Literal["met", "partial", "not_met", "pending", "undetermined"]
    anchor: Literal["met", "partial", "not_met"] | None = None
    reviewer: Text | None = None
    rationale: Text | None = None
    excerpt: str | None = None

    @model_validator(mode="after")
    def evidence_fields(self):
        metadata = (self.reviewer, self.rationale, self.excerpt)
        if self.state == "pending" and all(value is None for value in metadata):
            _require(self.anchor is None, "Pending decision cannot have a resolved anchor")
            return self
        _require(
            all(value is not None for value in metadata), "Reviewed decisions require evidence"
        )
        if self.state in ("pending", "undetermined"):
            _require(self.anchor is None, "Unresolved decision cannot have a resolved anchor")
        else:
            _require(self.anchor == self.state, "Decision must identify its matching anchor")
        return self


class _CriticalFinding(_Strict):
    error_id: ID
    reviewer: Text
    rationale: Text
    excerpt: str


class _Review(_Strict):
    review_id: ID
    kind: Literal["human", "llm_proposal", "synthetic"]
    response_id: ID
    response_sha256: Digest
    binding: _Binding
    decisions: list[_Decision]
    critical_errors_checked: bool
    critical_errors: list[_CriticalFinding]


class _Cost(_Strict):
    response_id: ID
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    scope: ID
    amount: DecimalText | None

    @model_validator(mode="after")
    def nonnegative_amount(self):
        _require(self.amount is None or D(self.amount) >= 0, "Cost cannot be negative")
        return self


class _Bundle(_Strict):
    format_version: Literal["1.0"]
    purpose: Literal["experiment", "synthetic_example"]
    protocol: _Protocol
    items: list[_Item] = Field(min_length=1)
    responses: list[_Response]
    reviews: list[_Review]
    cost_ledger: list[_Cost]


def canonical_sha256(value) -> str:
    """Hash exact JSON structure, without inserting defaults or normalizing text."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def text_sha256(text: str) -> str:
    """Hash exact response text, including whitespace and line endings."""
    _require(isinstance(text, str), "Response text must be a string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_item_manifest(items: list[dict]) -> list[dict]:
    """Build explicit protocol identities without modifying or silently accepting a bundle."""
    _require(type(items) is list and bool(items), "Nonempty item list required")
    manifest = []
    for raw in items:
        item = _Item.model_validate(raw)
        manifest.append(
            {
                "item_id": item.item_id,
                "version": item.version,
                "item_sha256": canonical_sha256({k: v for k, v in raw.items() if k != "rubric"}),
                "rubric_sha256": canonical_sha256(raw["rubric"]),
            }
        )
    _unique([entry["item_id"] for entry in manifest], "Duplicate item")
    return manifest


def _unique(values, message: str) -> None:
    _require(len(values) == len(set(values)), message)


def _quote(excerpt: str, text: str) -> None:
    _require(excerpt in text, "Evidence excerpt does not occur in the response")
    _require(bool(excerpt) or not text, "Empty excerpt is only allowed for an empty response")


def _validate(bundle: dict):
    _require(type(bundle) is dict, "Bundle must be a dictionary")
    b = _Bundle.model_validate(bundle)
    p = b.protocol
    _unique(p.models, "Duplicate model")
    _unique(p.conditions, "Duplicate condition")
    for labels in p.label_dimensions.values():
        _require(bool(labels), "Label vocabularies cannot be empty")
        _unique(labels, "Duplicate label")
    series = [(s.currency, s.scope) for s in p.cost_series]
    _unique(series, "Duplicate cost series")
    protocol_hash = canonical_sha256(bundle["protocol"])
    _unique([item.item_id for item in b.items], "Duplicate item")
    items = {item.item_id: item for item in b.items}
    _unique([entry.item_id for entry in p.item_manifest], "Duplicate manifest item")
    declared_manifest = {entry.item_id: entry.model_dump() for entry in p.item_manifest}
    actual_manifest = {entry["item_id"]: entry for entry in build_item_manifest(bundle["items"])}
    _require(declared_manifest == actual_manifest, "Protocol item manifest mismatch")
    bindings = {}
    for raw, item in zip(bundle["items"], b.items, strict=True):
        _require(set(item.labels) == set(p.label_dimensions), "Item label dimensions mismatch")
        for dimension, label in item.labels.items():
            _require(label in p.label_dimensions[dimension], "Unknown item label")
        _unique([c.criterion_id for c in item.rubric.criteria], "Duplicate criterion")
        _unique([c.error_id for c in item.rubric.critical_errors], "Duplicate critical error")
        _require(
            p.allow_criterion_weights or all(c.weight is None for c in item.rubric.criteria),
            "Explicit criterion weights are disabled by protocol",
        )
        bindings[item.item_id] = {
            "protocol_sha256": protocol_hash,
            "item_id": item.item_id,
            "item_version": item.version,
            "item_sha256": canonical_sha256({k: v for k, v in raw.items() if k != "rubric"}),
            "rubric_sha256": canonical_sha256(raw["rubric"]),
        }
    responses, slots = {}, {}
    for r in b.responses:
        _require(r.response_id not in responses, "Duplicate response ID")
        _require(r.binding.item_id in items, "Unknown response item")
        _require(r.binding.model_dump() == bindings[r.binding.item_id], "Response binding mismatch")
        _require(
            r.model_id in p.models and r.condition_id in p.conditions, "Unknown execution cell"
        )
        _require(r.repetition <= p.repetitions, "Repetition outside protocol universe")
        key = (r.model_id, r.condition_id, r.binding.item_id, r.repetition)
        _require(key not in slots, "Duplicate response slot")
        responses[r.response_id], slots[key] = r, r
    reviews = {}
    _unique([review.review_id for review in b.reviews], "Duplicate review ID")
    for review in b.reviews:
        _require(review.response_id not in reviews, "Duplicate active review for response")
        _require(review.response_id in responses, "Review refers to an unknown response")
        response = responses[review.response_id]
        _require(response.status == "success", "API errors cannot receive content reviews")
        _require(review.binding == response.binding, "Review item/rubric/protocol binding mismatch")
        _require(review.response_sha256 == response.response_sha256, "Stale review text hash")
        _require(
            review.kind != "synthetic" or b.purpose == "synthetic_example",
            "Synthetic reviews are forbidden in real experiments",
        )
        rubric = items[response.binding.item_id].rubric
        criteria = {c.criterion_id: c for c in rubric.criteria}
        _unique([d.criterion_id for d in review.decisions], "Duplicate decision")
        for decision in review.decisions:
            _require(decision.criterion_id in criteria, "Unknown reviewed criterion")
            if decision.anchor is not None:
                _require(
                    getattr(criteria[decision.criterion_id].anchors, decision.anchor) is not None,
                    "Decision requires a specific rubric anchor",
                )
            if decision.excerpt is not None:
                _quote(decision.excerpt, response.text)
        critical_ids = {entry.error_id for entry in rubric.critical_errors}
        _unique([entry.error_id for entry in review.critical_errors], "Duplicate critical finding")
        for entry in review.critical_errors:
            _require(entry.error_id in critical_ids, "Unknown critical finding")
            _quote(entry.excerpt, response.text)
        reviews[review.response_id] = review
    ledger = {}
    for cost in b.cost_ledger:
        _require(cost.response_id in responses, "Cost refers to an unknown response")
        _require((cost.currency, cost.scope) in series, "Undeclared currency/scope")
        key = (cost.response_id, cost.currency, cost.scope)
        _require(key not in ledger, "Duplicate cost ledger entry")
        ledger[key] = None if cost.amount is None else D(cost.amount)
    return b, bindings, items, slots, reviews, ledger


def _quality(rows: list[dict]) -> dict:
    if not rows:
        return {"score": None, "lower": None, "upper": None}
    count = D(len(rows))
    lower = sum((r["lower"] for r in rows), D(0)) / count
    upper = sum((r["upper"] for r in rows), D(0)) / count
    resolved = all(r["score"] is not None for r in rows)
    return {"score": lower if resolved else None, "lower": lower, "upper": upper}


def _response_quality(item: _Item, response, review) -> dict:
    trusted = review is not None and review.kind in ("human", "synthetic")
    decisions = {d.criterion_id: d for d in review.decisions} if trusted else {}
    total = sum((D(c.weight or "1") for c in item.rubric.criteria), D(0))
    lower, unresolved_weight = D(0), D(0)
    unresolved = []
    for criterion in item.rubric.criteria:
        weight = D(criterion.weight or "1")
        decision = decisions.get(criterion.criterion_id)
        if decision is None or decision.state in ("pending", "undetermined"):
            unresolved.append(criterion.criterion_id)
            unresolved_weight += weight
        else:
            lower += weight * {"met": D(1), "partial": D("0.5"), "not_met": D(0)}[decision.state]
    quality = {
        "score": lower / total if not unresolved else None,
        "lower": lower / total,
        "upper": (lower + unresolved_weight) / total,
    }
    critical = [finding.model_dump() for finding in review.critical_errors] if trusted else []
    screened = bool(trusted and review.critical_errors_checked)
    complete = quality["score"] is not None and screened
    has_content_error = any(d.state in ("partial", "not_met") for d in decisions.values())
    all_met = trusted and all(
        c.criterion_id in decisions and decisions[c.criterion_id].state == "met"
        for c in item.rubric.criteria
    )
    if critical or has_content_error:
        fully_correct = False
    elif complete and all_met:
        fully_correct = True
    else:
        fully_correct = None
    return {
        "item_id": item.item_id,
        "quality": quality,
        "unresolved_criteria": unresolved,
        "resolved_weight_fraction": (total - unresolved_weight) / total,
        "review_authority": review.kind
        if trusted
        else ("unconfirmed_proposal" if review is not None else "none"),
        "critical_errors_checked": screened,
        "critical_errors": critical,
        "fully_correct": fully_correct,
        "adjudication_complete": complete,
    }


def _costs(rows: list[dict], series: list[_Series], ledger: dict) -> list[dict]:
    result = []
    for s in series:
        amounts = [ledger.get((r["response_id"], s.currency, s.scope)) for r in rows]
        known = [a for a in amounts if a is not None]
        observed_total = sum(known, D(0))
        expected = len(rows)
        attempts_complete = all(r["status"] != "missing" for r in rows)
        ledger_complete = bool(expected) and len(known) == expected and attempts_complete
        adjudication_complete = all(
            r["status"] == "api_error" or r["adjudication_complete"] for r in rows
        )
        correct = sum(r["fully_correct"] is True for r in rows)
        reasons = []
        if not attempts_complete:
            reasons.append("missing_responses")
        if len(known) != expected:
            reasons.append("incomplete_cost_ledger")
        if not adjudication_complete:
            reasons.append("incomplete_adjudication")
        if not correct:
            reasons.append("no_fully_correct_responses")
        result.append(
            {
                "currency": s.currency,
                "scope": s.scope,
                "observed_cost": str(observed_total),
                "total_cost": str(observed_total) if ledger_complete else None,
                "expected_responses": expected,
                "costed_responses": len(known),
                "cost_coverage": D(len(known)) / expected if expected else None,
                "fully_correct_responses": correct,
                "cost_per_response_total": str(observed_total / expected)
                if ledger_complete
                else None,
                "cost_per_fully_correct_response": (
                    str(observed_total / correct)
                    if ledger_complete and adjudication_complete and correct
                    else None
                ),
                "unavailable_reasons": reasons,
            }
        )
    return result


def _json_numbers(value):
    if isinstance(value, D):
        return float(value)
    if isinstance(value, dict):
        return {key: _json_numbers(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_json_numbers(entry) for entry in value]
    return value


def score_experiment(bundle: dict) -> dict:
    """Validate identity/evidence and aggregate explicit reviews, never infer content quality."""
    b, bindings, items, slots, reviews, ledger = _validate(bundle)
    with localcontext() as context:
        context.prec = 50
        cells = []
        for model, condition in product(b.protocol.models, b.protocol.conditions):
            rows = []
            item_rows = []
            for item_id, item in items.items():
                repeats = []
                for repetition in range(1, b.protocol.repetitions + 1):
                    response = slots.get((model, condition, item_id, repetition))
                    review = reviews.get(response.response_id) if response else None
                    scored = _response_quality(item, response, review)
                    scored.update(
                        {
                            "response_id": response.response_id if response else None,
                            "response_sha256": response.response_sha256 if response else None,
                            "binding": dict(bindings[item_id]),
                            "review_id": review.review_id if review else None,
                            "repetition": repetition,
                            "status": response.status if response else "missing",
                            "error": response.error if response else None,
                        }
                    )
                    rows.append(scored)
                    repeats.append(scored["quality"])
                item_rows.append(
                    {"item_id": item_id, "labels": item.labels, "quality": _quality(repeats)}
                )
            groups, macros = [], {}
            for dimension, labels in b.protocol.label_dimensions.items():
                dimension_rows = []
                for label in labels:
                    members = [r for r in item_rows if r["labels"][dimension] == label]
                    ids = [r["item_id"] for r in members]
                    quality = _quality([r["quality"] for r in members])
                    if members:
                        dimension_rows.append(quality)
                    groups.append(
                        {
                            "dimension": dimension,
                            "label": label,
                            "item_ids": ids,
                            "quality": quality,
                            "costs": _costs(
                                [r for r in rows if r["item_id"] in ids],
                                b.protocol.cost_series,
                                ledger,
                            ),
                        }
                    )
                macros[dimension] = _quality(dimension_rows)
            cells.append(
                {
                    "model_id": model,
                    "condition_id": condition,
                    "responses": rows,
                    "items": item_rows,
                    "quality": _quality([r["quality"] for r in item_rows]),
                    "groups": groups,
                    "macro_by_dimension": macros,
                    "coverage": {
                        "expected_responses": len(rows),
                        "observed_responses": sum(r["status"] != "missing" for r in rows),
                        "missing_responses": sum(r["status"] == "missing" for r in rows),
                        "api_errors": sum(r["status"] == "api_error" for r in rows),
                        "successful_responses": sum(r["status"] == "success" for r in rows),
                        "fully_adjudicated_successes": sum(
                            r["adjudication_complete"] for r in rows
                        ),
                        "human_adjudicated_successes": sum(
                            r["adjudication_complete"] and r["review_authority"] == "human"
                            for r in rows
                        ),
                        "fully_correct_responses": sum(r["fully_correct"] is True for r in rows),
                    },
                    "costs": _costs(rows, b.protocol.cost_series, ledger),
                }
            )
        return _json_numbers(
            {
                "format_version": FORMAT_VERSION,
                "purpose": b.purpose,
                "protocol_sha256": next(iter(bindings.values()))["protocol_sha256"],
                "default_aggregation": "uniform_item",
                "cells": cells,
            }
        )


def prepare_reviews(bundle: dict) -> dict:
    """Return pending templates without editing reviews or issuing quality judgments."""
    b, bindings, items, slots, _, _ = _validate(bundle)
    templates = []
    for response in slots.values():
        if response.status != "success":
            continue
        templates.append(
            {
                "review_id": f"review:{response.response_id}",
                "kind": "synthetic" if b.purpose == "synthetic_example" else "human",
                "response_id": response.response_id,
                "response_sha256": response.response_sha256,
                "binding": dict(bindings[response.binding.item_id]),
                "decisions": [
                    {
                        "criterion_id": criterion.criterion_id,
                        "state": "pending",
                        "anchor": None,
                        "reviewer": None,
                        "rationale": None,
                        "excerpt": None,
                    }
                    for criterion in items[response.binding.item_id].rubric.criteria
                ],
                "critical_errors_checked": False,
                "critical_errors": [],
            }
        )
    return {
        "format_version": FORMAT_VERSION,
        "protocol_sha256": next(iter(bindings.values()))["protocol_sha256"],
        "identities": list(bindings.values()),
        "review_templates": templates,
    }
