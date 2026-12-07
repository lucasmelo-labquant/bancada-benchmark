from __future__ import annotations

import json
import socket
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from tcc_benchmark.rubric_scoring import (
    build_item_manifest,
    canonical_sha256,
    prepare_reviews,
    score_experiment,
    text_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "benchmark/scoring/examples/toy_bundle.json"
D = Decimal


@pytest.fixture
def bundle():
    return json.loads(TOY.read_text(encoding="utf-8"))


def cell(bundle):
    return score_experiment(bundle)["cells"][0]


def rebind(bundle):
    """Rebind intentional test mutations, never silently repair inputs in the public engine."""
    bundle["protocol"]["item_manifest"] = build_item_manifest(bundle["items"])
    definitions = deepcopy(bundle)
    definitions.update(responses=[], reviews=[], cost_ledger=[])
    identities = {b["item_id"]: b for b in prepare_reviews(definitions)["identities"]}
    responses = {}
    for response in bundle["responses"]:
        response["binding"] = deepcopy(identities[response["binding"]["item_id"]])
        response["response_sha256"] = (
            text_sha256(response["text"]) if response["status"] == "success" else None
        )
        responses[response["response_id"]] = response
    for review in bundle["reviews"]:
        response = responses[review["response_id"]]
        review["binding"] = deepcopy(response["binding"])
        review["response_sha256"] = response["response_sha256"]


def set_states(review, state):
    for decision in review["decisions"]:
        decision["state"] = decision["anchor"] = state


def test_executable_synthetic_example_and_cost_denominator_not_macro(bundle):
    result = score_experiment(bundle)
    c = result["cells"][0]
    assert result["default_aggregation"] == "uniform_item"
    assert result["purpose"] == "synthetic_example"
    assert c["quality"] == {"score": 0.875, "lower": 0.875, "upper": 0.875}
    assert [i["quality"]["score"] for i in c["items"]] == [1, 0.75]
    assert c["coverage"]["human_adjudicated_successes"] == 0
    assert c["coverage"]["fully_correct_responses"] == 1
    assert c["responses"][0]["binding"] == bundle["responses"][0]["binding"]
    assert c["responses"][0]["review_id"] == bundle["reviews"][0]["review_id"]
    assert c["responses"][0]["response_sha256"] == bundle["responses"][0]["response_sha256"]
    cost = c["costs"][0]
    assert D(cost["total_cost"]) == D(".05")
    assert D(cost["cost_per_response_total"]) == D(".025")
    assert D(cost["cost_per_fully_correct_response"]) == D(".05")
    assert D(cost["cost_per_fully_correct_response"]) != D(".05") / D(".875")
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_pending_template_never_assigns_grades_or_mutates(bundle):
    original = deepcopy(bundle)
    templates = prepare_reviews(bundle)
    assert bundle == original
    assert len(templates["review_templates"]) == 2
    for review in templates["review_templates"]:
        assert review["kind"] == "synthetic"
        assert review["critical_errors_checked"] is False
        assert review["critical_errors"] == []
        for decision in review["decisions"]:
            assert decision["state"] == "pending"
            assert all(decision[k] is None for k in ("anchor", "reviewer", "rationale", "excerpt"))
    bundle["reviews"] = templates["review_templates"]
    c = cell(bundle)
    assert c["quality"] == {"score": None, "lower": 0, "upper": 1}
    assert c["coverage"]["fully_adjudicated_successes"] == 0


def test_missing_reviews_pending_and_undetermined_keep_bounds_not_zero(bundle):
    bundle["reviews"] = bundle["reviews"][:1]
    c = cell(bundle)
    assert c["quality"] == {"score": None, "lower": 0.5, "upper": 1}
    assert c["costs"][0]["cost_per_fully_correct_response"] is None
    decision = bundle["reviews"][0]["decisions"][0]
    decision.update(state="undetermined", anchor=None)
    c = cell(bundle)
    assert c["items"][0]["quality"] == {"score": None, "lower": 0.5, "upper": 1}
    assert c["quality"]["lower"] == 0.25
    decision.update(state="pending", reviewer=None, rationale=None, excerpt=None)
    assert cell(bundle)["quality"]["lower"] == 0.25


def test_cartesian_universe_missing_repetitions_and_empty_groups_remain(bundle):
    bundle["protocol"]["models"].append("unobserved-model")
    bundle["protocol"]["conditions"].append("unobserved-condition")
    bundle["protocol"]["repetitions"] = 2
    bundle["protocol"]["label_dimensions"]["competency"].append("empty-group")
    rebind(bundle)
    cells = score_experiment(bundle)["cells"]
    assert len(cells) == 4
    assert cells[0]["coverage"]["expected_responses"] == 4
    assert cells[0]["coverage"]["missing_responses"] == 2
    assert cells[0]["quality"] == {"score": None, "lower": 0.4375, "upper": 0.9375}
    for c in cells[1:]:
        assert c["coverage"]["missing_responses"] == 4
        assert c["quality"] == {"score": None, "lower": 0, "upper": 1}
    empty = next(g for g in cells[0]["groups"] if g["label"] == "empty-group")
    assert empty["item_ids"] == []
    assert empty["quality"] == {"score": None, "lower": None, "upper": None}
    assert empty["costs"][0]["total_cost"] is None


def test_api_failure_is_not_a_content_zero_but_its_cost_is_counted(bundle):
    response = bundle["responses"][1]
    response.update(status="api_error", text=None, response_sha256=None, error="synthetic timeout")
    bundle["reviews"] = bundle["reviews"][:1]
    c = cell(bundle)
    assert c["coverage"]["api_errors"] == 1
    assert c["coverage"]["missing_responses"] == 0
    assert c["quality"] == {"score": None, "lower": 0.5, "upper": 1}
    assert c["responses"][1]["quality"]["score"] is None
    assert c["costs"][0]["fully_correct_responses"] == 1
    assert D(c["costs"][0]["cost_per_fully_correct_response"]) == D(".05")
    assert D(c["costs"][0]["cost_per_response_total"]) == D(".025")


def test_duplicate_ids_slots_reviews_decisions_and_costs_rejected(bundle):
    mutations = []
    b = deepcopy(bundle)
    b["items"].append(deepcopy(b["items"][0]))
    mutations.append(b)
    for field in ("responses", "reviews", "cost_ledger"):
        b = deepcopy(bundle)
        b[field].append(deepcopy(b[field][0]))
        mutations.append(b)
    b = deepcopy(bundle)
    duplicate = deepcopy(b["responses"][0])
    duplicate["response_id"] = "new-id-same-slot"
    b["responses"].append(duplicate)
    mutations.append(b)
    b = deepcopy(bundle)
    b["reviews"][0]["decisions"].append(deepcopy(b["reviews"][0]["decisions"][0]))
    mutations.append(b)
    for b in mutations:
        with pytest.raises(ValueError):
            score_experiment(b)


def test_strict_universe_types_unknown_items_and_extra_fields(bundle):
    for key, value in (
        ("repetition", 0),
        ("repetition", 2),
        ("repetition", True),
        ("repetition", 1.0),
        ("model_id", "unknown"),
        ("condition_id", "unknown"),
    ):
        b = deepcopy(bundle)
        b["responses"][0][key] = value
        with pytest.raises(ValueError):
            score_experiment(b)
    for field in ("item_id", "item_version"):
        b = deepcopy(bundle)
        b["responses"][0]["binding"][field] = "wrong"
        with pytest.raises(ValueError):
            score_experiment(b)
    b = deepcopy(bundle)
    b["reviews"][0]["decisions"][0]["verified_correct"] = True
    with pytest.raises(ValueError):
        score_experiment(b)
    for bad in ([], {**bundle, "financial_weight": 3}):
        with pytest.raises(ValueError):
            score_experiment(bad)


def test_protocol_item_classification_rubric_and_text_hashes_fail_closed(bundle):
    for mutator in (
        lambda b: b["protocol"].update(version="changed"),
        lambda b: b["items"][0].update(version="changed"),
        lambda b: b["items"][0].update(prompt="Changed prompt"),
        lambda b: b["items"][0]["labels"].update(competency="classificacao"),
        lambda b: b["items"][0]["rubric"].update(version="changed"),
        lambda b: b["responses"][0].update(text="São cinco livros. "),
        lambda b: b["reviews"][0].update(response_sha256="0" * 64),
        lambda b: b["reviews"][0]["binding"].update(rubric_sha256="0" * 64),
    ):
        b = deepcopy(bundle)
        mutator(b)
        with pytest.raises(ValueError):
            score_experiment(b)
    assert text_sha256("a\n") != text_sha256("a\r\n")
    assert canonical_sha256({"b": 2, "a": "á"}) == canonical_sha256({"a": "á", "b": 2})


def test_specific_partial_anchor_and_review_evidence_are_mandatory(bundle):
    for update in (
        {"reviewer": None},
        {"rationale": " "},
        {"excerpt": "página 12"},
        {"excerpt": ""},
        {"anchor": None},
        {"anchor": "not_met"},
        {"criterion_id": "unknown"},
    ):
        b = deepcopy(bundle)
        b["reviews"][0]["decisions"][0].update(update)
        with pytest.raises(ValueError):
            score_experiment(b)
    b = deepcopy(bundle)
    decision = b["reviews"][0]["decisions"][1]
    decision.update(state="partial", anchor="partial")
    with pytest.raises(ValueError, match="specific rubric anchor"):
        score_experiment(b)
    b = deepcopy(bundle)
    b["items"][0]["rubric"]["criteria"][0]["anchors"]["partial"] = " "
    with pytest.raises(ValueError):
        prepare_reviews(b)


def test_llm_proposal_without_human_confirmation_never_scores(bundle):
    for review in bundle["reviews"]:
        review["kind"] = "llm_proposal"
    c = cell(bundle)
    assert c["quality"] == {"score": None, "lower": 0, "upper": 1}
    assert c["coverage"]["human_adjudicated_successes"] == 0
    assert c["coverage"]["fully_correct_responses"] == 0
    assert all(r["review_authority"] == "unconfirmed_proposal" for r in c["responses"])
    assert c["costs"][0]["cost_per_fully_correct_response"] is None
    bundle["purpose"] = "experiment"
    for review in bundle["reviews"]:
        review["kind"] = "human"
    assert cell(bundle)["coverage"]["human_adjudicated_successes"] == 2
    bundle["reviews"][0]["kind"] = "synthetic"
    with pytest.raises(ValueError, match="Synthetic reviews"):
        score_experiment(bundle)


def test_critical_error_blocks_fully_correct_without_zeroing_other_credit(bundle):
    response = bundle["responses"][0]
    response["text"] += " Há ainda uma caixa inventada."
    review = bundle["reviews"][0]
    review["critical_errors"] = [
        {
            "error_id": "invented_box",
            "reviewer": "synthetic-reviewer",
            "rationale": "Synthetic critical finding, not real validation.",
            "excerpt": "uma caixa inventada",
        }
    ]
    rebind(bundle)
    c = cell(bundle)
    assert c["responses"][0]["quality"]["score"] == 1
    assert c["quality"]["score"] == 0.875
    assert c["responses"][0]["fully_correct"] is False
    assert c["coverage"]["fully_correct_responses"] == 0
    assert c["costs"][0]["cost_per_fully_correct_response"] is None
    review["critical_errors"][0]["error_id"] = "unknown"
    with pytest.raises(ValueError, match="Unknown critical finding"):
        score_experiment(bundle)


def test_critical_screening_pending_prevents_unjustified_correct_label(bundle):
    bundle["reviews"][0]["critical_errors_checked"] = False
    c = cell(bundle)
    assert c["responses"][0]["quality"]["score"] == 1
    assert c["responses"][0]["fully_correct"] is None
    assert c["coverage"]["fully_adjudicated_successes"] == 1
    assert c["costs"][0]["cost_per_fully_correct_response"] is None
    assert "incomplete_adjudication" in c["costs"][0]["unavailable_reasons"]


def test_item_normalization_not_length_or_number_of_criteria(bundle):
    baseline = cell(bundle)["quality"]
    item, review = bundle["items"][0], bundle["reviews"][0]
    item["prompt"] += " " + "Contexto adicional sintético. " * 200
    for n in range(12):
        criterion = deepcopy(item["rubric"]["criteria"][0])
        criterion["criterion_id"] = f"extra-{n}"
        item["rubric"]["criteria"].append(criterion)
        decision = deepcopy(review["decisions"][0])
        decision["criterion_id"] = criterion["criterion_id"]
        review["decisions"].append(decision)
    rebind(bundle)
    assert cell(bundle)["quality"] == baseline


def test_repetitions_averaged_per_item_and_not_treated_as_new_items(bundle):
    bundle["protocol"]["repetitions"] = 2
    original_responses, original_reviews = (
        deepcopy(bundle["responses"]),
        deepcopy(bundle["reviews"]),
    )
    for response, review in zip(original_responses, original_reviews, strict=True):
        response["response_id"] += "-repeat2"
        response["repetition"] = 2
        review["review_id"] += "-repeat2"
        review["response_id"] = response["response_id"]
        set_states(review, "not_met" if response["binding"]["item_id"] == "toy-books" else "met")
        bundle["responses"].append(response)
        bundle["reviews"].append(review)
    rebind(bundle)
    c = cell(bundle)
    assert [r["quality"]["score"] for r in c["items"]] == [0.5, 0.875]
    assert c["quality"]["score"] == 0.6875
    assert len(c["items"]) == 2 and c["coverage"]["expected_responses"] == 4
    assert c["costs"][0]["total_cost"] is None


def test_uniform_item_global_differs_from_complementary_group_macro(bundle):
    item = deepcopy(bundle["items"][0])
    item["item_id"] = "third-item"
    bundle["items"].append(item)
    response, review = deepcopy(bundle["responses"][0]), deepcopy(bundle["reviews"][0])
    response["response_id"] = "third-response"
    response["binding"]["item_id"] = "third-item"
    review.update(review_id="third-review", response_id="third-response")
    bundle["responses"].append(response)
    bundle["reviews"].append(review)
    rebind(bundle)
    c = cell(bundle)
    assert c["quality"]["score"] == pytest.approx((1 + 1 + 0.75) / 3)
    assert c["macro_by_dimension"]["competency"]["score"] == 0.875
    assert c["quality"]["score"] != c["macro_by_dimension"]["competency"]["score"]


def test_weights_explicit_positive_finite_opt_in_and_no_rounding_correctness(bundle):
    b = deepcopy(bundle)
    b["items"][1]["rubric"]["criteria"][0]["weight"] = "3"
    with pytest.raises(ValueError, match="weights are disabled"):
        rebind(b)
    b["protocol"]["allow_criterion_weights"] = True
    rebind(b)
    assert cell(b)["items"][1]["quality"]["score"] == 0.875
    for invalid in ("0", "-1", "NaN", "Infinity", "-Infinity", 1, True):
        bad = deepcopy(b)
        bad["items"][1]["rubric"]["criteria"][0]["weight"] = invalid
        with pytest.raises(ValueError):
            score_experiment(bad)
    b["items"][1]["rubric"]["criteria"][0]["weight"] = "1e100"
    rebind(b)
    r = cell(b)["responses"][1]
    assert r["quality"]["score"] == 1.0
    assert r["fully_correct"] is False  # Explicit partial cannot round into all-met.


def test_currency_and_scope_separation_never_sums_or_converts(bundle):
    bundle["protocol"]["cost_series"] += [
        {"currency": "BRL", "scope": "generation"},
        {"currency": "USD", "scope": "review"},
    ]
    for cost in deepcopy(bundle["cost_ledger"]):
        cost["currency"] = "BRL"
        cost["amount"] = str(D(cost["amount"]) * 5)
        bundle["cost_ledger"].append(cost)
    bundle["cost_ledger"].append(
        {"response_id": "toy-response-books", "currency": "USD", "scope": "review", "amount": "1"}
    )
    rebind(bundle)
    costs = {(c["currency"], c["scope"]): c for c in cell(bundle)["costs"]}
    assert D(costs["USD", "generation"]["total_cost"]) == D(".05")
    assert D(costs["BRL", "generation"]["total_cost"]) == D(".25")
    assert costs["USD", "review"]["total_cost"] is None
    assert D(costs["USD", "review"]["observed_cost"]) == 1
    bundle["cost_ledger"][0]["currency"] = "EUR"
    with pytest.raises(ValueError, match="Undeclared currency/scope"):
        score_experiment(bundle)


def test_missing_cost_not_zero_and_incomplete_correction_blocks_efficiency(bundle):
    for missing in ("absent", "null"):
        b = deepcopy(bundle)
        if missing == "absent":
            b["cost_ledger"].pop()
        else:
            b["cost_ledger"][1]["amount"] = None
        c = cell(b)
        assert c["quality"]["score"] == 0.875
        assert c["costs"][0]["cost_coverage"] == 0.5
        assert c["costs"][0]["total_cost"] is None
        assert c["costs"][0]["cost_per_fully_correct_response"] is None
    for invalid in ("NaN", "Infinity", "-1", 0, True):
        b = deepcopy(bundle)
        b["cost_ledger"][0]["amount"] = invalid
        with pytest.raises(ValueError):
            score_experiment(b)
    for c in bundle["cost_ledger"]:
        c["amount"] = "0"
    assert D(cell(bundle)["costs"][0]["total_cost"]) == 0
    bundle["reviews"].pop()
    assert cell(bundle)["costs"][0]["cost_per_fully_correct_response"] is None


def test_empty_success_and_unknown_or_failed_review_not_silently_accepted(bundle):
    response, review = bundle["responses"][0], bundle["reviews"][0]
    response["text"] = ""
    set_states(review, "not_met")
    for decision in review["decisions"]:
        decision["excerpt"] = ""
    rebind(bundle)
    assert cell(bundle)["responses"][0]["quality"]["score"] == 0
    review["response_id"] = "unknown"
    with pytest.raises(ValueError):
        score_experiment(bundle)


def test_no_network_no_mutation_and_no_cost_in_quality(bundle, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("No network, model judges or API calls allowed")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    original = deepcopy(bundle)
    scored = score_experiment(bundle)
    prepare_reviews(bundle)
    assert bundle == original
    assert score_experiment(bundle) == scored
    bundle["cost_ledger"][0]["amount"] = "999999999"
    c = cell(bundle)
    assert c["quality"] == scored["cells"][0]["quality"]
    assert c["items"] == scored["cells"][0]["items"]


def test_protocol_manifest_freezes_exact_item_universe_and_rubric_identity(bundle):
    original_hash = canonical_sha256(bundle["protocol"])
    removed = deepcopy(bundle)
    removed["items"].pop()
    removed["responses"] = removed["responses"][:1]
    removed["reviews"] = removed["reviews"][:1]
    removed["cost_ledger"] = removed["cost_ledger"][:1]
    assert canonical_sha256(removed["protocol"]) == original_hash
    with pytest.raises(ValueError, match="manifest mismatch"):
        score_experiment(removed)
    added = deepcopy(bundle)
    extra = deepcopy(added["items"][0])
    extra["item_id"] = "unmanifested-item"
    added["items"].append(extra)
    with pytest.raises(ValueError, match="manifest mismatch"):
        score_experiment(added)
    for field in ("prompt", "labels", "rubric", "version"):
        changed = deepcopy(bundle)
        if field == "labels":
            changed["items"][0][field]["competency"] = "classificacao"
        elif field == "rubric":
            changed["items"][0][field]["version"] = "2.0.0"
        else:
            changed["items"][0][field] = "changed"
        with pytest.raises(ValueError, match="manifest mismatch"):
            score_experiment(changed)
        rebind(changed)
        assert canonical_sha256(changed["protocol"]) != original_hash
    rebind(removed)
    new = score_experiment(removed)
    assert new["protocol_sha256"] != original_hash
    assert new["cells"][0]["coverage"]["expected_responses"] == 1
    duplicate = deepcopy(bundle)
    duplicate["protocol"]["item_manifest"].append(
        deepcopy(duplicate["protocol"]["item_manifest"][0])
    )
    with pytest.raises(ValueError, match="Duplicate manifest item"):
        score_experiment(duplicate)
