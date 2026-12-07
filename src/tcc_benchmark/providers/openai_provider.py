from __future__ import annotations

from typing import Any

from tcc_benchmark.config import ModelConfig
from tcc_benchmark.providers.base import (
    ProviderResponse,
    ProviderResponseError,
    system_instruction,
    user_prompt,
)
from tcc_benchmark.schemas import AnswerPayload, BenchmarkItem, ExecutionMode, Usage
from tcc_benchmark.secrets import get_secret
from tcc_benchmark.tls import configure_system_trust


def _count_web_calls(raw: dict[str, Any]) -> int:
    return sum(1 for item in raw.get("output", []) if item.get("type") == "web_search_call")


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None = None):
        resolved_key = api_key or get_secret("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        configure_system_trust()
        from openai import OpenAI

        self.client = OpenAI(api_key=resolved_key, max_retries=0)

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
    ) -> ProviderResponse:
        if mode == ExecutionMode.WEB_SEARCH and not model.supports_web_search:
            raise ValueError(f"{model.display_name} does not support native web search.")
        arguments: dict[str, Any] = {
            "model": model.model_id,
            "instructions": system_instruction(item, mode),
            "input": user_prompt(item, context),
            "store": False,
            "max_output_tokens": max_output_tokens,
        }
        if mode == ExecutionMode.WEB_SEARCH:
            arguments["tools"] = [{"type": "web_search"}]
            arguments["include"] = ["web_search_call.action.sources"]
        # GPT-5 family controls sampling internally; unsupported sampling fields are omitted.
        arguments["text"] = {
            "format": {
                "type": "json_schema",
                "name": "benchmark_answer",
                "strict": True,
                "schema": AnswerPayload.model_json_schema(),
            }
        }
        response = self.client.responses.create(**arguments)
        raw = response.model_dump(mode="json")
        raw_usage = raw.get("usage") or {}
        usage = Usage(
            input_tokens=raw_usage.get("input_tokens", 0),
            output_tokens=raw_usage.get("output_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
            web_search_calls=_count_web_calls(raw),
        )
        usage_observed = all(
            raw_usage.get(k) is not None for k in ("input_tokens", "output_tokens")
        )
        try:
            payload = AnswerPayload.model_validate_json(response.output_text)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ProviderResponseError(
                f"Invalid benchmark payload: {exc}",
                raw_response=raw,
                usage=usage if usage_observed else None,
            ) from exc
        return ProviderResponse(
            payload=payload, usage=usage, raw_response=raw, usage_observed=usage_observed
        )
