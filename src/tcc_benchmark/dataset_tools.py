from __future__ import annotations

import json
import random
from pathlib import Path

from tcc_benchmark.schemas import (
    BenchmarkDataset,
    BenchmarkItem,
    DatasetSplit,
    EvaluationMethod,
    ReviewStatus,
)


def check_execution_partition(
    dataset: BenchmarkDataset,
    *,
    holdout_ids: set[str],
    quarantine_ids: set[str],
    allow_holdout: bool = False,
) -> None:
    """Protect item identity even when a catalog or renamed subset is passed to the CLI."""
    ids = {item.item_id for item in dataset.items}
    exposed = ids & quarantine_ids
    if exposed:
        raise ValueError("Conjunto contém itens em quarentena: " + ", ".join(sorted(exposed)))
    if not allow_holdout and (dataset.split == DatasetSplit.HOLDOUT or ids & holdout_ids):
        raise ValueError(
            "Conjunto contém itens reservados; libere a reserva somente na avaliação final"
        )


def import_candidate_items(
    base_dataset_path: Path, candidates_jsonl: Path, output_path: Path
) -> BenchmarkDataset:
    """Merge scraper output through the canonical item contract, always as draft."""
    dataset = BenchmarkDataset.model_validate_json(base_dataset_path.read_text(encoding="utf-8"))
    existing = {item.item_id for item in dataset.items}
    imported: list[BenchmarkItem] = []
    with candidates_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            raw["status"] = ReviewStatus.DRAFT.value
            item = BenchmarkItem.model_validate(raw)
            if item.item_id in existing:
                raise ValueError(f"Duplicate item_id at line {line_number}: {item.item_id}")
            existing.add(item.item_id)
            imported.append(item)
    updated = dataset.model_copy(
        update={"status": ReviewStatus.DRAFT, "items": [*dataset.items, *imported]}
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return updated


def freeze_dataset(dataset_path: Path, output_path: Path) -> BenchmarkDataset:
    dataset = BenchmarkDataset.model_validate_json(dataset_path.read_text(encoding="utf-8"))
    invalid = [item.item_id for item in dataset.items if item.status != ReviewStatus.REVIEWED]
    if invalid:
        raise ValueError(f"All items must be reviewed before freeze: {', '.join(invalid)}")
    frozen_items = [
        item.model_copy(update={"status": ReviewStatus.FROZEN}) for item in dataset.items
    ]
    frozen = BenchmarkDataset.model_validate(
        dataset.model_copy(
            update={"status": ReviewStatus.FROZEN, "items": frozen_items}
        ).model_dump()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(frozen.model_dump_json(indent=2), encoding="utf-8")
    return frozen


def authoring_gaps(dataset: BenchmarkDataset) -> list[dict]:
    """Report what each item still needs before a human can mark it reviewed."""
    placeholder = "TODO"
    gaps: list[dict] = []
    for item in dataset.items:
        missing: list[str] = []
        if not item.question.strip() or item.question.startswith(placeholder):
            missing.append("question")
        if not item.reference_answer.strip() or item.reference_answer.startswith(placeholder):
            missing.append("reference_answer")
        if item.evaluation_method == EvaluationMethod.CRITERIA and not item.criteria:
            missing.append("criteria")
        if item.evaluation_method == EvaluationMethod.NUMERIC and item.numeric_answer is None:
            missing.append("numeric_answer")
        if not item.source_provenance:
            missing.append("source_provenance")
        for index, origin in enumerate(item.source_provenance, start=1):
            if origin.source_type != "synthetic" and (not origin.url or not origin.accessed_at):
                missing.append(f"source_provenance[{index}].url_or_accessed_at")
        if item.answerable and not any(
            origin.source_type == "synthetic" for origin in item.source_provenance
        ):
            if not item.evidence:
                missing.append("evidence")
            for index, source in enumerate(item.evidence, start=1):
                if (
                    source.page is None
                    or not source.url
                    or not source.accessed_at
                    or not source.expected_excerpt
                ):
                    missing.append(f"evidence[{index}].provenance")
        if missing:
            gaps.append(
                {
                    "item_id": item.item_id,
                    "task_family": item.task_family.value,
                    "missing": missing,
                }
            )
    return gaps


def stratified_split(
    dataset: BenchmarkDataset,
    *,
    holdout_size: int,
    seed: int,
) -> tuple[BenchmarkDataset, BenchmarkDataset]:
    """Split a dataset into development and holdout, preserving the task-family mix.

    The draw is reproducible from the recorded seed, and the holdout size is honoured
    exactly by distributing rounding leftovers to the families with the largest remainder.
    """
    if not 0 < holdout_size < len(dataset.items):
        raise ValueError(f"holdout_size must be between 1 and {len(dataset.items) - 1}")

    by_family: dict[str, list[BenchmarkItem]] = {}
    for item in dataset.items:
        by_family.setdefault(item.task_family.value, []).append(item)

    ratio = holdout_size / len(dataset.items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for family, members in by_family.items():
        exact = len(members) * ratio
        quotas[family] = int(exact)
        remainders.append((exact - int(exact), family))

    for _, family in sorted(remainders, reverse=True):
        if sum(quotas.values()) >= holdout_size:
            break
        quotas[family] += 1

    holdout_ids: set[str] = set()
    for family, members in sorted(by_family.items()):
        pool = sorted(members, key=lambda item: item.item_id)
        rng = random.Random(f"{seed}:{family}")
        holdout_ids.update(item.item_id for item in rng.sample(pool, quotas[family]))

    def subset(keep_holdout: bool, split: DatasetSplit) -> BenchmarkDataset:
        items = [i for i in dataset.items if (i.item_id in holdout_ids) == keep_holdout]
        return dataset.model_copy(update={"items": items, "split": split, "split_seed": seed})

    return (
        subset(False, DatasetSplit.DEVELOPMENT),
        subset(True, DatasetSplit.HOLDOUT),
    )
