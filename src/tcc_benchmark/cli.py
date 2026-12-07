from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import typer

from tcc_benchmark.candidates import (
    build_candidate_items,
    select_candidate_chunks,
    write_candidates,
)
from tcc_benchmark.config import load_models
from tcc_benchmark.corpus import (
    audit_corpus,
    build_chunks,
    load_chunks,
    load_provenance,
    missing_provenance,
    provenance_template,
    write_corpus_manifest,
    write_provenance,
)
from tcc_benchmark.dataset_tools import (
    authoring_gaps,
    check_execution_partition,
    freeze_dataset,
    import_candidate_items,
    stratified_split,
)
from tcc_benchmark.paths import BENCHMARK_DIR, CORPUS_DIR, ROOT
from tcc_benchmark.providers import FireworksProvider, GeminiProvider, OpenAIProvider
from tcc_benchmark.retrieval import (
    BM25Retriever,
    DenseRetriever,
    GeminiEmbedder,
    OpenAIEmbedder,
    ReciprocalRankFusionRetriever,
    build_dense_index,
)
from tcc_benchmark.runner import BenchmarkRunner, load_dataset
from tcc_benchmark.schemas import (
    BenchmarkDataset,
    BenchmarkItem,
    ExecutionMode,
    ReviewStatus,
    RunSpec,
)
from tcc_benchmark.scoring_cli import app as scoring_app
from tcc_benchmark.secrets import get_secret
from tcc_benchmark.storage import ResultStore

app = typer.Typer(
    no_args_is_help=True,
    help="Bancada de execução e pontuação de benchmarks de modelos de linguagem.",
)
app.add_typer(scoring_app, name="scoring")


def _path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _parse_modes(value: str) -> list[ExecutionMode]:
    aliases = {
        "c0": ExecutionMode.CLOSED_BOOK,
        "c1": ExecutionMode.ORACLE_CONTEXT,
        "c2": ExecutionMode.CORPUS_RETRIEVAL,
        "c3": ExecutionMode.WEB_SEARCH,
    }
    modes = []
    for raw in value.split(","):
        key = raw.strip().lower()
        try:
            modes.append(aliases[key] if key in aliases else ExecutionMode(key))
        except ValueError as exc:
            raise typer.BadParameter(f"Unknown mode: {raw}") from exc
    return modes


@app.command()
def doctor(
    live: bool = typer.Option(False, help="Validate the API credential with the provider."),
    provider: str = typer.Option("auto", help="auto, gemini, openai or fireworks."),
) -> None:
    """Check local files, dependencies and credentials without exposing secrets."""
    checks = {
        "Python >= 3.11": sys.version_info >= (3, 11),
        "Corpus": (CORPUS_DIR / "markdown").exists(),
        "Pilot dataset": (BENCHMARK_DIR / "datasets" / "pilot_example.json").exists(),
        "GEMINI_API_KEY": bool(get_secret("GEMINI_API_KEY")),
        "OPENAI_API_KEY": bool(get_secret("OPENAI_API_KEY")),
        "FIREWORKS_API_KEY": bool(get_secret("FIREWORKS_API_KEY")),
    }
    for label, ok in checks.items():
        typer.echo(f"[{'OK' if ok else '--'}] {label}")
    if live:
        selected = provider.lower()
        if selected == "auto":
            selected = next(
                (
                    name
                    for name, variable in [
                        ("gemini", "GEMINI_API_KEY"),
                        ("openai", "OPENAI_API_KEY"),
                        ("fireworks", "FIREWORKS_API_KEY"),
                    ]
                    if get_secret(variable)
                ),
                "",
            )
        if selected == "gemini":
            live_provider = GeminiProvider()
            live_provider.client.models.get(model="gemini-3.6-flash")
        elif selected == "openai":
            live_provider = OpenAIProvider()
            live_provider.client.models.retrieve("gpt-5.4-mini-2026-03-17")
        elif selected == "fireworks":
            live_provider = FireworksProvider()
            live_provider.client.models.list()
        else:
            typer.echo("No credential was found for the selected provider.", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"[OK] {selected} credential accepted and model catalog accessible.")


@app.command("models-catalog")
def models_catalog(
    provider: str = typer.Option("fireworks", help="fireworks, openai or gemini."),
    contains: str = typer.Option("", help="Filter the listing by a substring of the model id."),
    limit: int = typer.Option(60, min=1, max=500),
) -> None:
    """List the model ids the provider actually serves, to fill models.json without guessing."""
    factories = {
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
        "fireworks": FireworksProvider,
    }
    if provider not in factories:
        raise typer.BadParameter("provider must be fireworks, openai or gemini.")
    live = factories[provider]()
    if provider == "gemini":
        identifiers = [model.name for model in live.client.models.list()]
    else:
        identifiers = [model.id for model in live.client.models.list()]
    needle = contains.lower()
    selected = sorted(i for i in identifiers if needle in i.lower())
    for identifier in selected[:limit]:
        typer.echo(f"  {identifier}")
    typer.echo(
        f"\n{len(selected)} modelos disponíveis em {provider}"
        + (f" contendo '{contains}'." if contains else ".")
    )
    typer.echo("Copie o identificador para o campo model_id em benchmark/configs/models.json.")


@app.command("corpus-audit")
def corpus_audit(
    source: str = "data/corpus/markdown",
    output: str = "data/corpus/manifest.json",
    provenance: str = "data/corpus/provenance.json",
) -> None:
    """Create a hashed corpus manifest and flag likely OCR defects."""
    report = write_corpus_manifest(_path(source), _path(output), _path(provenance))
    typer.echo(
        f"{report['document_count']} documents; {report['page_units']} page units; "
        f"{report['ocr_flags']} OCR flags; "
        f"{report['provenance_complete']}/{report['document_count']} with provenance."
    )
    if report["provenance_unknown_ids"]:
        typer.echo(
            f"[warn] {len(report['provenance_unknown_ids'])} provenance entries match no "
            f"document: {', '.join(report['provenance_unknown_ids'][:5])}",
            err=True,
        )


@app.command("corpus-provenance")
def corpus_provenance(
    source: str = "data/corpus/markdown",
    provenance: str = "data/corpus/provenance.json",
    init: bool = typer.Option(False, help="Create or extend the sidecar with empty slots."),
) -> None:
    """Report which documents still lack the URL and access date required to freeze."""
    provenance_path = _path(provenance)
    entries = load_provenance(provenance_path)
    report = audit_corpus(_path(source), entries)
    if init:
        write_provenance(provenance_path, provenance_template(report, entries))
        typer.echo(f"Sidecar with {report['document_count']} slots written to {provenance_path}")
        return
    pending = missing_provenance(report)
    for document in pending:
        typer.echo(
            f"{document['collection']:>8}  {document['document_id']}  "
            f"faltando: {', '.join(document['missing'])}"
        )
    typer.echo(
        f"{report['provenance_complete']}/{report['document_count']} documentos com proveniência "
        f"completa; {len(pending)} pendentes."
    )
    if pending:
        raise typer.Exit(code=1)


@app.command("corpus-chunk")
def corpus_chunk(
    source: str = "data/corpus/markdown",
    output: str = "data/corpus/chunks/chunks.jsonl",
    target_chars: int = 2400,
) -> None:
    """Build deterministic, page-aware chunks from Markdown documents."""
    chunks = build_chunks(_path(source), _path(output), target_chars=target_chars)
    typer.echo(f"{len(chunks)} chunks written to {_path(output)}")


@app.command("corpus-embed")
def corpus_embed(
    chunks_path: str = "data/corpus/chunks/chunks.jsonl",
    output: str = "data/corpus/indices/gemini-embedding-001.npz",
    provider: str = typer.Option("gemini", help="gemini or openai."),
    batch_size: int = typer.Option(64, min=1, max=100),
) -> None:
    """Build a dense retrieval index and record its observed embedding cost."""
    chunks = load_chunks(_path(chunks_path))
    if provider == "gemini":
        embedder = GeminiEmbedder()
    elif provider == "openai":
        embedder = OpenAIEmbedder()
    else:
        raise typer.BadParameter("provider must be gemini or openai.")
    metadata = build_dense_index(chunks, _path(output), embedder, batch_size=batch_size)
    typer.echo(
        f"{metadata['chunk_count']} vectors; {metadata['input_tokens']} tokens; "
        f"US$ {metadata['cost_usd']:.6f}."
    )


@app.command("validate-dataset")
def validate_dataset(path: str = "benchmark/datasets/pilot_example.json") -> None:
    dataset = load_dataset(_path(path))
    typer.echo(
        f"Valid dataset {dataset.dataset_id} v{dataset.version}: "
        f"{len(dataset.items)} items ({dataset.status.value})."
    )


@app.command("export-schema")
def export_schema(output: str = "benchmark/schemas/benchmark-item.schema.json") -> None:
    """Publish the canonical JSON Schema expected from acquisition tools."""
    target = _path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(BenchmarkItem.model_json_schema(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    typer.echo(f"Schema written to {target}")


@app.command("build-candidates")
def build_candidates(
    chunks_path: str = "data/corpus/chunks/chunks.jsonl",
    manifest: str = "data/corpus/manifest.json",
    output: str = "data/raw/questions/candidates.jsonl",
    task_family: str = typer.Option(
        "market_knowledge",
        help="market_knowledge, document_lookup, regulatory or quantitative. "
        "Multi-document and abstention items require deliberate evidence design.",
    ),
    per_collection: int = typer.Option(12, help="Chunks drawn from each corpus collection."),
    seed: int = typer.Option(20260908, help="Recorded seed that makes the draw reproducible."),
    require_provenance: bool = typer.Option(
        False, help="Skip documents whose URL and access date are still missing."
    ),
) -> None:
    """Seed draft items from audited corpus chunks, with evidence and provenance attached."""
    report = json.loads(_path(manifest).read_text(encoding="utf-8"))
    document_index = {document["document_id"]: document for document in report["documents"]}
    chunks = load_chunks(_path(chunks_path))
    selected, rejected = select_candidate_chunks(
        chunks,
        per_collection=per_collection,
        document_index=document_index,
        seed=seed,
        salt=task_family,
    )
    items = build_candidate_items(
        selected,
        document_index,
        task_family=task_family,
        require_provenance=require_provenance,
    )
    write_candidates(_path(output), items)
    for reason, count in sorted(rejected.items(), key=lambda pair: -pair[1]):
        typer.echo(f"  descartados por {reason}: {count}")
    typer.echo(
        f"{len(items)} candidatos em rascunho escritos em {_path(output)} "
        f"(semente {seed}, familia {task_family})."
    )
    incomplete = sum(1 for item in items if "provenance_incomplete" in item["tags"])
    if incomplete:
        typer.echo(
            f"[warn] {incomplete} candidatos citam documentos sem URL e data de acesso; "
            "complete o sidecar antes de marcar os itens como reviewed.",
            err=True,
        )


@app.command("import-candidates")
def import_candidates(
    base: str = typer.Option(...),
    candidates: str = typer.Option(...),
    output: str = typer.Option(...),
) -> None:
    """Import future scraper output as draft items under the canonical schema."""
    dataset = import_candidate_items(_path(base), _path(candidates), _path(output))
    typer.echo(f"Draft dataset written with {len(dataset.items)} items.")


@app.command("review-status")
def review_status(path: str = "benchmark/datasets/pilot_authored.json") -> None:
    """Show what each item still needs before it can be marked reviewed."""
    dataset = BenchmarkDataset.model_validate_json(_path(path).read_text(encoding="utf-8"))
    gaps = authoring_gaps(dataset)
    by_family: dict[str, int] = {}
    for gap in gaps:
        by_family[gap["task_family"]] = by_family.get(gap["task_family"], 0) + 1
        typer.echo(f"  {gap['item_id']}\n      falta: {', '.join(gap['missing'])}")
    done = len(dataset.items) - len(gaps)
    typer.echo(f"\n{done}/{len(dataset.items)} itens redigidos; {len(gaps)} pendentes.")
    for family, count in sorted(by_family.items()):
        typer.echo(f"  {family}: {count} pendentes")
    reviewed = sum(1 for item in dataset.items if item.status == ReviewStatus.REVIEWED)
    typer.echo(f"{reviewed}/{len(dataset.items)} marcados como reviewed.")
    if gaps:
        raise typer.Exit(code=1)


@app.command("split-dataset")
def split_dataset_command(
    source: str = typer.Option(..., "--source"),
    development: str = typer.Option(..., "--development"),
    holdout: str = typer.Option(..., "--holdout"),
    holdout_size: int = typer.Option(30, help="How many items to reserve for the final test."),
    seed: int = typer.Option(20261019, help="Recorded seed that makes the draw reproducible."),
) -> None:
    """Reserve a stratified holdout that must not be touched until the final evaluation."""
    dataset = BenchmarkDataset.model_validate_json(_path(source).read_text(encoding="utf-8"))
    dev, held = stratified_split(dataset, holdout_size=holdout_size, seed=seed)
    for path, part in ((development, dev), (holdout, held)):
        target = _path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(part.model_dump_json(indent=2), encoding="utf-8")

    typer.echo(f"{'família':<20}{'desenvolvimento':>16}{'reservado':>12}")
    typer.echo("-" * 48)
    families = sorted({item.task_family.value for item in dataset.items})
    for family in families:
        in_dev = sum(1 for i in dev.items if i.task_family.value == family)
        in_held = sum(1 for i in held.items if i.task_family.value == family)
        typer.echo(f"{family:<20}{in_dev:>16}{in_held:>12}")
    typer.echo("-" * 48)
    typer.echo(f"{'total':<20}{len(dev.items):>16}{len(held.items):>12}")
    typer.echo(f"\nSemente registrada: {seed}. O conjunto reservado exige --allow-holdout no run.")


@app.command("freeze-dataset")
def freeze_dataset_command(
    source: str = typer.Option(...), output: str = typer.Option(...)
) -> None:
    """Freeze a version only after every item was human-reviewed."""
    dataset = freeze_dataset(_path(source), _path(output))
    typer.echo(f"Frozen dataset: {dataset.dataset_id} v{dataset.version}")


@app.command("run")
def run_benchmark(
    dataset_path: str = typer.Option("benchmark/datasets/pilot_example.json", "--dataset"),
    model_key: str = typer.Option("google-gemini-3.6-flash-free", "--model"),
    modes: str = typer.Option(
        "c0",
        help="Comma-separated: c0 (sem apoio), c1 (evidência), c2 (corpus), c3 (web).",
    ),
    repetitions: int = typer.Option(1, min=1, max=20),
    top_k: int = typer.Option(8, min=1, max=50),
    max_output_tokens: int = typer.Option(4096, min=64, max=65536),
    database: str = typer.Option("data/runs/benchmark.sqlite3", "--db"),
    chunks_path: str = typer.Option("data/corpus/chunks/chunks.jsonl", "--chunks"),
    retrieval_method: str = typer.Option("bm25", help="bm25, dense or hybrid."),
    embedding_provider: str = typer.Option("gemini", help="gemini or openai."),
    dense_index: str = typer.Option(
        "data/corpus/indices/gemini-embedding-001.npz", "--dense-index"
    ),
    usd_brl_rate: float | None = typer.Option(None, help="Documented USD/BRL rate for this run."),
    allow_draft: bool = typer.Option(
        False, help="Permit demonstrative runs; never final evidence."
    ),
    allow_holdout: bool = typer.Option(
        False, help="Release the reserved set. Only for the final evaluation."
    ),
    resume_run: str | None = typer.Option(
        None,
        "--resume-run",
        help="Resume this run and repeat only missing or failed responses.",
    ),
) -> None:
    """Execute each item in isolated calls and persist complete traces."""
    parsed_modes = _parse_modes(modes)
    if resume_run:
        resume_store = ResultStore(_path(database))
        try:
            _, _, stored_spec = resume_store.load_run(resume_run)
        finally:
            resume_store.close()
        model_key = stored_spec.model_key
        parsed_modes = stored_spec.modes
        repetitions = stored_spec.repetitions
        top_k = stored_spec.retrieval_top_k
        max_output_tokens = stored_spec.max_output_tokens
        retrieval_method = stored_spec.retrieval_method
        embedding_provider = stored_spec.embedding_provider or embedding_provider
        usd_brl_rate = stored_spec.usd_brl_rate
    dataset_file = _path(dataset_path)
    if dataset_file.exists():
        proposed_dataset = BenchmarkDataset.model_validate_json(
            dataset_file.read_text(encoding="utf-8")
        )
        protected = {}
        for name in ("holdout_30.json", "holdout_quarantine.json"):
            path = BENCHMARK_DIR / "datasets" / name
            protected[name] = (
                {item["item_id"] for item in json.loads(path.read_text(encoding="utf-8"))["items"]}
                if path.exists()
                else set()
            )
        try:
            check_execution_partition(
                proposed_dataset,
                holdout_ids=protected["holdout_30.json"],
                quarantine_ids=protected["holdout_quarantine.json"],
                allow_holdout=allow_holdout,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    models = load_models()
    if model_key not in models:
        raise typer.BadParameter(f"Unknown model key: {model_key}")
    model = models[model_key]
    if not model.enabled:
        raise typer.BadParameter(
            f"Model is disabled until metadata and price are verified: {model_key}"
        )
    providers = {
        "openai": OpenAIProvider,
        "gemini": GeminiProvider,
        "fireworks": FireworksProvider,
    }
    provider = providers[model.provider]()
    chunks_file = _path(chunks_path)
    need_chunks = any(
        mode in {ExecutionMode.ORACLE_CONTEXT, ExecutionMode.CORPUS_RETRIEVAL}
        for mode in parsed_modes
    )
    if need_chunks and not chunks_file.exists():
        raise typer.BadParameter("Chunks not found. Run `tcc-benchmark corpus-chunk` first.")
    chunks = load_chunks(chunks_file) if chunks_file.exists() else []
    if retrieval_method not in {"bm25", "dense", "hybrid"}:
        raise typer.BadParameter("retrieval-method must be bm25, dense or hybrid.")
    retriever = None
    if chunks:
        lexical = BM25Retriever(chunks)
        if retrieval_method == "bm25":
            retriever = lexical
        else:
            index_path = _path(dense_index)
            if not index_path.exists():
                raise typer.BadParameter(
                    "Dense index not found. Run `python -m tcc_benchmark corpus-embed` first."
                )
            if embedding_provider == "gemini":
                embedder = GeminiEmbedder()
            elif embedding_provider == "openai":
                embedder = OpenAIEmbedder()
            else:
                raise typer.BadParameter("embedding-provider must be gemini or openai.")
            dense = DenseRetriever(chunks, index_path, embedder)
            retriever = (
                dense
                if retrieval_method == "dense"
                else ReciprocalRankFusionRetriever([lexical, dense])
            )
    spec = RunSpec(
        provider=model.provider,
        model_key=model_key,
        modes=parsed_modes,
        repetitions=repetitions,
        max_output_tokens=max_output_tokens,
        retrieval_top_k=top_k,
        retrieval_method=retrieval_method,
        embedding_provider=embedding_provider if retrieval_method != "bm25" else None,
        embedding_model_id=(embedder.model_id if retrieval_method != "bm25" else None),
        usd_brl_rate=usd_brl_rate,
    )
    store = ResultStore(_path(database))
    try:
        dataset = load_dataset(_path(dataset_path))
        runner = BenchmarkRunner(
            provider=provider,
            model=model,
            store=store,
            retriever=retriever,
            all_chunks=chunks,
        )
        run_id = runner.run(
            dataset,
            spec,
            allow_draft=allow_draft,
            resume_run_id=resume_run,
        )
        status_counts = store.run_status_counts(run_id)
        error_categories = store.run_error_categories(run_id)
    finally:
        store.close()
    successes = status_counts.get("success", 0)
    errors = status_counts.get("error", 0)
    expected = len(dataset.items) * len(spec.modes) * spec.repetitions
    pending = max(expected - successes - errors, 0)
    typer.echo(
        f"Run {run_id}: {successes} successful, {errors} failed, {pending} pending response(s)."
    )
    if error_categories:
        summary = ", ".join(
            f"{category}={count}" for category, count in sorted(error_categories.items())
        )
        typer.echo(f"Error categories: {summary}")
    if errors:
        raise typer.Exit(code=1)


@app.command()
def export(
    database: str = "data/runs/benchmark.sqlite3",
    output: str = "data/runs/responses.csv",
) -> None:
    store = ResultStore(_path(database))
    try:
        store.export_csv(_path(output))
    finally:
        store.close()
    typer.echo(f"Exported to {_path(output)}")


@app.command()
def prepare_python() -> None:
    """Prepare the Docker image for isolated Python, without model calls."""
    from tcc_benchmark.python_sandbox import DockerBackend, SandboxPolicy

    typer.echo(json.dumps(DockerBackend(SandboxPolicy.load()).prepare(), indent=2))


@app.command()
def prepare_codex() -> None:
    """Prepare the pinned Codex controller, without model calls."""
    from tcc_benchmark.codex_docker import prepare_image

    typer.echo(json.dumps(prepare_image(), indent=2))


@app.command()
def dashboard(database: str = "data/runs/benchmark.sqlite3") -> None:
    """Launch the lightweight result workbench."""
    import subprocess

    env = os.environ.copy()
    env["TCC_BENCHMARK_DB"] = str(_path(database))
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "src/tcc_benchmark/dashboard.py"),
         "--server.address=127.0.0.1", "--browser.gatherUsageStats=false"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    app()
