"""Offline, domain-independent review and scoring commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from tcc_benchmark.numeric_verification import verify_numeric_fields
from tcc_benchmark.paths import ROOT
from tcc_benchmark.rubric_scoring import prepare_reviews, score_experiment

app = typer.Typer(
    no_args_is_help=True,
    help="Revisão e pontuação por rubricas, sem chamadas de API ou acesso a SQLite.",
)
InputPath = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]
OutputPath = Annotated[Path | None, typer.Option(help="Novo arquivo JSON; padrão: imprimir.")]


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("O arquivo deve conter um objeto de protocolo e observações.")
    return data


def _emit(data: dict, output: Path | None, source: Path) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        typer.echo(text)
        return
    target = output.resolve()
    protected = (
        ROOT / "benchmark/datasets",
        ROOT / "benchmark/authoring",
        ROOT / "benchmark/final_drafts",
        ROOT / "benchmark/plans",
        ROOT / "benchmark/reviews",
        ROOT / "data/corpus",
    )
    if target.suffix.lower() != ".json" or any(
        target.is_relative_to(folder.resolve()) for folder in protected
    ):
        raise ValueError("Use uma saída JSON fora de corpus, autorias, planos e históricos.")
    if target == source.resolve() or target.exists():
        raise ValueError(
            "A saída precisa ser um arquivo novo; a entrada e o histórico são preservados."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    typer.echo(f"Arquivo local gerado: {target}")


@app.command("validate")
def validate(bundle: InputPath) -> None:
    """Validate identities, rubrics and coverage without querying a provider."""
    try:
        score_experiment(_read(bundle))
    except (ValueError, TypeError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        "Protocolo e registros válidos estruturalmente; isso não aprova conteúdo ou rubricas."
    )


@app.command("prepare-reviews")
def prepare(
    bundle: InputPath,
    output: OutputPath = None,
) -> None:
    """Create response-bound review forms with judgments left empty."""
    try:
        _emit(prepare_reviews(_read(bundle)), output, bundle)
    except (ValueError, TypeError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("report")
def report(
    bundle: InputPath,
    output: OutputPath = None,
) -> None:
    """Aggregate explicit decisions; pending judgments never become automatic failures."""
    try:
        _emit(score_experiment(_read(bundle)), output, bundle)
    except (ValueError, TypeError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("verify-numbers")
def verify_numbers(
    references: InputPath,
    observations: InputPath,
    output: OutputPath = None,
) -> None:
    """Compare identified values and units; do not extract or grade reasoning from text."""
    try:
        result = verify_numeric_fields(_read(references), _read(observations))
        _emit({"diagnostic_only": True, "fields": result}, output, references)
    except (ValueError, TypeError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
