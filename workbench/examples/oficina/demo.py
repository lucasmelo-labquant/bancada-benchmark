"""Run the generic workshop example with scripted responses, never a live model."""

import argparse
import json
from pathlib import Path

from tcc_benchmark.retrieval import BM25Retriever
from tcc_benchmark.rubric_scoring import (
    build_item_manifest,
    canonical_sha256,
    score_experiment,
    text_sha256,
)

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def override_or_default(values, condition):
    return values[condition] if condition in values else values["*"]


def capture(dataset, answers):
    """Prepare public inputs and replay one fixture response per isolated input."""
    references = {ref["chunk_id"]: ref for ref in dataset["references"]}
    retriever = BM25Retriever(dataset["references"])
    calls = []
    for item in dataset["items"]:
        for condition in dataset["conditions"]:
            match condition:
                case "C0":
                    ids = []
                case "C1":
                    ids = item["selected_reference_ids"]
                case "C2":
                    query = f'{item["prompt"]}\n{item["case_data"]}'
                    ids = [chunk.chunk_id for chunk in retriever.search(query, top_k=1)]
                case _:
                    raise ValueError(f"Unknown condition: {condition}")
            inputs = {
                "question": item["prompt"], "case_data": item["case_data"],
                "references": [references[key] for key in ids],
            }
            answer = override_or_default(answers[item["item_id"]], condition)
            calls.append({"item_id": item["item_id"], "condition": condition, "input": inputs,
                          "input_sha256": canonical_sha256(inputs), "response": answer})
    return calls


def scoring_bundle(dataset, calls, instruments):
    items = [
        {"item_id": item["item_id"], "version": item["version"], "labels": item["labels"],
         "prompt": f'{item["prompt"]}\n{item["case_data"]}',
         "rubric": {"version": "1", "criteria": instruments[item["item_id"]]["criteria"],
                    "critical_errors": []}}
        for item in dataset["items"]
    ]
    manifest = build_item_manifest(items)
    protocol = {
        "protocol_id": "oficina-simulada", "version": canonical_sha256(dataset),
        "models": ["respostas-simuladas"], "conditions": dataset["conditions"], "repetitions": 1,
        "label_dimensions": {"competencia": sorted({i["labels"]["competencia"] for i in items})},
        "allow_criterion_weights": False, "cost_series": [], "item_manifest": manifest,
    }
    by_item = {entry["item_id"]: entry for entry in manifest}
    fingerprint = canonical_sha256(protocol)
    responses, reviews = [], []
    for call in calls:
        item_id, condition, text = call["item_id"], call["condition"], call["response"]
        entry = by_item[item_id]
        binding = {
            "protocol_sha256": fingerprint, "item_id": item_id, "item_version": entry["version"],
            "item_sha256": entry["item_sha256"], "rubric_sha256": entry["rubric_sha256"],
        }
        response_id = f"{item_id}-{condition}"
        response_hash = text_sha256(text)
        responses.append({
            "response_id": response_id, "model_id": "respostas-simuladas", "condition_id": condition,
            "repetition": 1, "binding": binding, "status": "success", "text": text,
            "response_sha256": response_hash, "error": None,
        })
        instrument = instruments[item_id]
        states = override_or_default(instrument["decisions"], condition)
        decisions = []
        for criterion, (state, excerpt) in zip(instrument["criteria"], states, strict=True):
            if state not in {"met", "not_met"}:
                raise ValueError("The demo uses binary criteria only.")
            decisions.append({
                "criterion_id": criterion["criterion_id"], "state": state, "anchor": state,
                "excerpt": excerpt, "reviewer": "demonstracao-sintetica",
                "rationale": criterion["anchors"][state],
            })
        reviews.append({
            "review_id": f"review-{response_id}", "kind": "synthetic", "response_id": response_id,
            "binding": binding, "response_sha256": response_hash, "decisions": decisions,
            "critical_errors_checked": True, "critical_errors": [],
        })
    return {"format_version": "1.0", "purpose": "synthetic_example", "protocol": protocol,
            "items": items, "responses": responses, "reviews": reviews, "cost_ledger": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()

    dataset = load("benchmark.json")
    calls = capture(dataset, load("respostas_simuladas.json"))
    bundle = scoring_bundle(dataset, calls, load("avaliacao.json"))
    result = score_experiment(bundle)
    args.output.mkdir()
    for name, data in {"tentativas": calls, "correcao": bundle, "resultado": result}.items():
        with (args.output / f"{name}.json").open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
    for cell in result["cells"]:
        coverage = cell["coverage"]
        print(f'{cell["condition_id"]}: {coverage["fully_correct_responses"]}/'
              f'{coverage["expected_responses"]} respostas integrais')
    print(f"Demonstracao sintetica; nenhuma API: {args.output.resolve()}")


if __name__ == "__main__":
    main()
