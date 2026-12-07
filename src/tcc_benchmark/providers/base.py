from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from tcc_benchmark.config import ModelConfig
from tcc_benchmark.paths import BENCHMARK_DIR
from tcc_benchmark.schemas import AnswerPayload, BenchmarkItem, ExecutionMode, Usage


@dataclass(frozen=True)
class ProviderResponse:
    payload: AnswerPayload
    usage: Usage
    raw_response: dict[str, Any]
    usage_observed: bool = True


class ProviderResponseError(ValueError):
    """Retain a received but invalid payload and its observed usage for audit."""

    def __init__(self, message: str, *, raw_response: dict[str, Any], usage: Usage | None):
        super().__init__(message)
        self.raw_response = raw_response
        self.usage = usage


class GenerationProvider(Protocol):
    name: str

    def generate(
        self,
        *,
        model: ModelConfig,
        item: BenchmarkItem,
        mode: ExecutionMode,
        context: str | None,
        max_output_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> ProviderResponse: ...


def system_instruction(item: BenchmarkItem, mode: ExecutionMode) -> str:
    mode_text = (BENCHMARK_DIR / "prompts" / f"{mode.value}.md").read_text(encoding="utf-8").strip()
    global_instruction = item.global_instruction or (
        "Responda de forma objetiva, apresente o calculo quando aplicavel e abstenha-se quando "
        "nao houver evidencia suficiente para uma resposta confiavel."
    )
    template = (BENCHMARK_DIR / "prompts" / "system.md").read_text(encoding="utf-8")
    return template.format(mode_instruction=mode_text, item_instruction=global_instruction).strip()


def user_prompt(item: BenchmarkItem, context: str | None) -> str:
    template = (BENCHMARK_DIR / "prompts" / "user.md").read_text(encoding="utf-8")
    authorized_context = context or "Nenhum contexto documental foi fornecido neste regime."
    return template.format(question=item.question, authorized_context=authorized_context).strip()
