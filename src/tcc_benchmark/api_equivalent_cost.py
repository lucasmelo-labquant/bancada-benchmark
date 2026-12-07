"""Deterministic pricing of recorded tokens, never an observed bill.

``estimate`` raises on insufficient evidence. ``estimate_attempt`` is the JSON
contract: estimated/unavailable, decimal USD strings or None, no billing edits.
No network, SQLite, model execution, timestamps or implicit model aliases.
"""

from __future__ import annotations

import hashlib
import json
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from itertools import pairwise
from pathlib import Path

MODEL = "gpt-6.1-sol"
PRICING = (
    Path(__file__).resolve().parents[2] / "data/api_pricing/gpt_6_1_sol_standard_2026-10-26.json"
)
TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)
MILLION = Decimal(1_000_000)
ARTIFACT_NAME = "api_equivalent_cost.json"


def nonnegative_int(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a recorded nonnegative integer, never missing")
    return value


def validate_tokens(usage):
    if not isinstance(usage, dict) or any(key not in usage for key in TOKEN_FIELDS):
        raise ValueError("Token usage is incomplete; missing usage cannot become zero")
    values = {key: nonnegative_int(usage[key], key) for key in TOKEN_FIELDS}
    if values["cached_input_tokens"] + values["cache_write_input_tokens"] > values["input_tokens"]:
        raise ValueError("Cache counters exceed total input")
    if values["reasoning_output_tokens"] > values["output_tokens"]:
        raise ValueError("Reasoning counter exceeds total output")
    return values


def validate_pricing(pricing):
    if not isinstance(pricing, dict):
        raise TypeError("Tariff snapshot must be an object")
    if type(pricing.get("schema_version")) is not int or pricing["schema_version"] != 1:
        raise ValueError("Unsupported tariff schema version")
    for field in ("rates", "long_context", "accounting", "provenance"):
        if not isinstance(pricing.get(field), dict):
            raise TypeError("Tariff field must be an object: " + field)
    if (
        pricing.get("model"),
        pricing.get("service_tier"),
        pricing.get("currency"),
        pricing.get("unit"),
    ) != (MODEL, "Standard", "USD", "per_1000000_tokens"):
        raise ValueError("Wrong model, service tier, currency or pricing unit")
    for name in ("input", "cached_input", "cache_write_30min", "output"):
        value = pricing.get("rates", {}).get(name)
        if value is None:
            raise ValueError("Missing decimal tariff " + name)
        if not isinstance(value, str):
            raise TypeError("Tariff must be an exact decimal string: " + name)
        try:
            number = Decimal(value)
        except ArithmeticError as error:
            raise ValueError("Invalid tariff " + name) from error
        if not number.is_finite() or number < 0:
            raise ValueError("Invalid tariff " + name)
    long_context = pricing.get("long_context", {})
    if (
        nonnegative_int(long_context.get("input_threshold_tokens"), "long-context threshold")
        != 272000
    ):
        raise ValueError("Unrecognized long-context threshold")
    if any(
        long_context.get(key) != value
        for key, value in (
            ("input_multiplier", "2"),
            ("cached_input_multiplier", "2"),
            ("output_multiplier", "1.5"),
        )
    ):
        raise ValueError("Unknown long-context multipliers")
    accounting = pricing.get("accounting", {})
    if any(
        accounting.get(key) is not True
        for key in (
            "cached_input_is_subset_of_input",
            "cache_write_is_subset_of_input",
            "reasoning_output_is_subset_of_output",
        )
    ):
        raise ValueError("Unknown token accounting convention")
    provenance = pricing.get("provenance", {})
    if (
        provenance.get("source_url") != "https://developers.openai.com/api/docs/models/gpt-6.1-sol"
        or provenance.get("source_type") != "official_model_documentation"
        or provenance.get("access_date") != "2026-10-26"
        or not provenance.get("verification_basis")
    ):
        raise ValueError("Missing official tariff provenance")
    return pricing


def load_pricing():
    return validate_pricing(json.loads(PRICING.read_bytes()))


def decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def estimate(usage, pricing):
    """Price an evidenced cumulative usage upper bound at ordinary-context rates.

    Cache-write is blocked: the frozen snapshot expressly limits its application
    to zero writes. Aggregates above 272k cannot identify per-request surcharges.
    Reasoning is a subset of output, never a second output charge.
    """
    usage = validate_tokens(usage)
    validate_pricing(pricing)
    if usage["cache_write_input_tokens"]:
        raise ValueError("Nonzero cache-write usage needs a separate verified billing convention")
    if usage["input_tokens"] > pricing["long_context"]["input_threshold_tokens"]:
        raise ValueError("Cannot guarantee ordinary-context tariff; estimate blocked")
    uncached = usage["input_tokens"] - usage["cached_input_tokens"]
    with localcontext() as context:
        context.prec = 40
        context.rounding = ROUND_HALF_EVEN
        rate = {key: Decimal(value) for key, value in pricing["rates"].items()}
        output = Decimal(usage["output_tokens"]) * rate["output"]
        observed = (
            Decimal(uncached) * rate["input"]
            + Decimal(usage["cached_input_tokens"]) * rate["cached_input"]
            + output
        )
        no_cache = Decimal(usage["input_tokens"]) * rate["input"] + output
        return {
            "uncached_input_tokens": uncached,
            "observed_cache_usd": decimal_text(observed / MILLION),
            "no_cache_discount_usd": decimal_text(no_cache / MILLION),
        }


def _fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def estimate_attempt(record, events=None, *, pricing=None):
    """Return an independent JSON projection, without mutating any input.

    Multiple completions are accepted only with ``usage_semantics='cumulative'``
    explicitly recorded on the attempt. Validate monotonic snapshots and use
    ONLY the last snapshot, never their sum. Missing/partial events fail closed.
    """
    result = {
        "schema_version": 1,
        "estimate_type": "counterfactual_api_equivalent",
        "status": "unavailable",
        "reason": None,
        "model": record.get("model_id"),
        "currency": "USD",
        "pricing": None,
        "tokens": None,
        "scenarios": {"observed_cache": None, "no_cache_discount": None},
        "usage_basis": None,
        "completed_turns": None,
        "reasoning_tokens_already_in_output": True,
        "observed_api_invoice": False,
        "billing_completeness_guaranteed": False,
        "limitations": [
            "Not an observed API invoice or the cost of a ChatGPT subscription.",
            "Recorded usage only; retries without separate usage are not priced.",
            "Excludes judging, authoring, tools and infrastructure; not a quality score.",
            "Cache scenarios are not statistical intervals or invoice bounds.",
        ],
    }
    try:
        pricing = load_pricing() if pricing is None else validate_pricing(pricing)
        # Detach the snapshot from caller-owned data and pin its complete provenance.
        result["pricing"] = {
            "snapshot_id": PRICING.name,
            "snapshot_sha256": _fingerprint(pricing),
            "sha256_basis": "canonical_json_utf8_sorted_keys_compact",
            "access_date": pricing["provenance"]["access_date"],
            "snapshot": json.loads(json.dumps(pricing)),
        }
        if record.get("model_id") != pricing["model"]:
            raise ValueError("Unknown or missing exact model_id; no tariff alias is inferred")
        requested = record.get("model_requested")
        if requested is not None and requested != record["model_id"]:
            raise ValueError("Requested and recorded model disagree")
        if record.get("billing_basis") != "chatgpt_subscription":
            raise ValueError("Unsupported usage accounting; requires Codex subscription counters")
        result["tokens"] = validate_tokens(record.get("usage"))
        if events is None:
            raise ValueError("Events not yet supplied; completed-turn evidence is required")
        if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
            raise ValueError("Malformed event evidence")
        complete = [e for e in events if e.get("type") == "turn.completed"]
        threads = [e for e in events if e.get("type") == "thread.started"]
        starts = sum(e.get("type") == "turn.started" for e in events)
        result["completed_turns"] = len(complete)
        if not complete or starts != len(complete) or len(threads) != 1:
            raise ValueError("Incomplete or ambiguous turn/thread evidence")
        if not isinstance(threads[0].get("thread_id"), str) or not threads[0]["thread_id"].strip():
            raise ValueError("Missing thread identity")
        thread_seen, active = False, False
        for event in events:
            kind = event.get("type")
            if kind == "thread.started":
                thread_seen = True
            elif kind == "turn.started":
                if not thread_seen or active:
                    raise ValueError("Ambiguous event order or overlapping turns")
                active = True
            elif kind == "turn.completed":
                if not active:
                    raise ValueError("Completed turn has no matching ordered start")
                active = False
            elif kind == "turn.failed":
                raise ValueError("Failed turn has no complete usage evidence")
        snapshots = [validate_tokens(e.get("usage")) for e in complete]
        if result["tokens"] != snapshots[-1]:
            raise ValueError("Attempt usage disagrees with final completed-turn counters")
        if len(snapshots) > 1:
            if record.get("usage_semantics") != "cumulative":
                raise ValueError("Multiple completions require explicit cumulative usage_semantics")
            if any(b[key] < a[key] for a, b in pairwise(snapshots) for key in TOKEN_FIELDS):
                raise ValueError("Cumulative usage counters decrease")
            for before, after in pairwise(snapshots):
                validate_tokens({key: after[key] - before[key] for key in TOKEN_FIELDS})
            result["usage_basis"] = "final_cumulative_snapshot_not_sum"
        else:
            result["usage_basis"] = "single_completed_turn_upper_bound"
        costs = estimate(result["tokens"], pricing)
        result["scenarios"] = {
            "observed_cache": costs["observed_cache_usd"],
            "no_cache_discount": costs["no_cache_discount_usd"],
        }
        result["status"] = "estimated"
        result["reason"] = (
            "Recorded cumulative input bounds every metered request at <=272000 tokens"
        )
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        result["reason"] = str(error)
    return result
