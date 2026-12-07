from __future__ import annotations

import json
import random
from pathlib import Path

from tcc_benchmark.corpus import OCR_PATTERNS

AUTHORING_PLACEHOLDER = "TODO: redigir durante a revisao humana."
AUTHORING_TAG = "needs_authoring"
FAMILY_SLUG = {
    "market_knowledge": "mk",
    "document_lookup": "lookup",
    "regulatory": "reg",
    "quantitative": "qnt",
}
MIN_EXCERPT_CHARS = 400
MAX_EXCERPT_CHARS = 1200


def chunk_rejections(chunk: dict, min_chars: int = MIN_EXCERPT_CHARS) -> list[str]:
    """List why a chunk cannot anchor an evaluation item, per the corpus audit rules."""
    reasons: list[str] = []
    text = chunk.get("text", "")
    if chunk.get("page_start") is None:
        reasons.append("sem marcador de pagina")
    if chunk.get("page_start") != chunk.get("page_end"):
        reasons.append("trecho atravessa mais de uma pagina")
    if len(text) < min_chars:
        reasons.append(f"trecho com menos de {min_chars} caracteres")
    if any(pattern.search(text) for pattern in OCR_PATTERNS):
        reasons.append("sinal de defeito de extracao no proprio trecho")
    return reasons


def select_candidate_chunks(
    chunks: list[dict],
    *,
    per_collection: int,
    document_index: dict[str, dict],
    min_chars: int = MIN_EXCERPT_CHARS,
    seed: int = 20260908,
    salt: str = "",
) -> tuple[list[dict], dict[str, int]]:
    """Draw a reproducible, collection-balanced sample of chunks fit to seed items.

    The salt separates draws that share a seed, so each task family gets its own chunks.
    """
    eligible: dict[str, list[dict]] = {}
    rejected: dict[str, int] = {}
    for chunk in chunks:
        document = document_index.get(chunk["document_id"])
        if document is None:
            rejected["documento ausente do manifesto"] = (
                rejected.get("documento ausente do manifesto", 0) + 1
            )
            continue
        reasons = chunk_rejections(chunk, min_chars)
        if reasons:
            for reason in reasons:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue
        eligible.setdefault(document["collection"], []).append(chunk)

    selected: list[dict] = []
    for collection in sorted(eligible):
        pool = sorted(eligible[collection], key=lambda chunk: chunk["chunk_id"])
        rng = random.Random(f"{seed}:{salt}:{collection}")
        selected.extend(rng.sample(pool, min(per_collection, len(pool))))
    return sorted(selected, key=lambda chunk: chunk["chunk_id"]), rejected


def _excerpt(text: str) -> str:
    if len(text) <= MAX_EXCERPT_CHARS:
        return text
    return text[:MAX_EXCERPT_CHARS].rsplit(" ", 1)[0] + "..."


def build_candidate_items(
    selected: list[dict],
    document_index: dict[str, dict],
    *,
    task_family: str,
    require_provenance: bool = False,
) -> list[dict]:
    """Wire audited evidence and document provenance into draft item skeletons."""
    if task_family not in FAMILY_SLUG:
        raise ValueError(
            f"Familia invalida para semeadura: {task_family!r}. "
            f"Use uma de {', '.join(sorted(FAMILY_SLUG))}. "
            "Itens multidocumentais e de abstencao exigem selecao deliberada "
            "de evidencias e devem ser redigidos a mao."
        )
    items: list[dict] = []
    for chunk in selected:
        document = document_index[chunk["document_id"]]
        complete = document.get("provenance_status") == "complete"
        if require_provenance and not complete:
            continue
        items.append(
            {
                "item_id": f"cand-{FAMILY_SLUG[task_family]}-"
                + chunk["chunk_id"].replace("::", "-"),
                "status": "draft",
                "task_family": task_family,
                "question": AUTHORING_PLACEHOLDER,
                "reference_answer": AUTHORING_PLACEHOLDER,
                "answerable": True,
                "risk_level": "medium",
                "evaluation_method": "criteria",
                "criteria": [],
                "evidence": [
                    {
                        "document_id": chunk["document_id"],
                        "document_title": chunk["document_title"],
                        "page": chunk["page_start"],
                        "url": document.get("source_url"),
                        "accessed_at": document.get("accessed_at"),
                        "expected_excerpt": _excerpt(chunk["text"]),
                    }
                ],
                "source_provenance": [
                    {
                        "source_type": "official_document",
                        "source_name": document.get("publisher") or document["collection"].upper(),
                        "url": document.get("source_url"),
                        "accessed_at": document.get("accessed_at"),
                        "raw_record_id": chunk["chunk_id"],
                    }
                ],
                "tags": [
                    AUTHORING_TAG,
                    f"collection:{document['collection']}",
                    *([] if complete else ["provenance_incomplete"]),
                ],
            }
        )
    return items


def write_candidates(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
