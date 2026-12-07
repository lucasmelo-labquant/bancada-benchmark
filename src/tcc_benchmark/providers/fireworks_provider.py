from __future__ import annotations

import json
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


class FireworksProvider:
    """OpenAI-compatible Fireworks adapter for the managed open-weight phase."""

    name = "fireworks"

    def __init__(self, api_key: str | None = None):
        resolved_key = api_key or get_secret("FIREWORKS_API_KEY")
        if not resolved_key:
            raise RuntimeError("FIREWORKS_API_KEY is not configured.")
        configure_system_trust()
        from openai import OpenAI

        self.client = OpenAI(
            api_key=resolved_key,
            base_url="https://api.fireworks.ai/inference/v1",
            max_retries=0,
        )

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
        if mode == ExecutionMode.WEB_SEARCH:
            raise ValueError("Fireworks does not provide the native web-search regime used here.")
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": "benchmark_answer",
                "strict": True,
                "schema": AnswerPayload.model_json_schema(),
            },
        }
        arguments: dict[str, Any] = {
            "model": model.model_id,
            "messages": [
                {"role": "system", "content": system_instruction(item, mode)},
                {"role": "user", "content": user_prompt(item, context)},
            ],
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            "response_format": response_format,
        }
        if seed is not None:
            arguments["seed"] = seed
        response = self.client.chat.completions.create(**arguments)
        raw = response.model_dump(mode="json")
        raw_usage = raw.get("usage") or {}
        usage = Usage(
            input_tokens=raw_usage.get("prompt_tokens", 0),
            output_tokens=raw_usage.get("completion_tokens", 0),
            total_tokens=raw_usage.get("total_tokens", 0),
        )
        usage_observed = all(
            raw_usage.get(k) is not None for k in ("prompt_tokens", "completion_tokens")
        )
        try:
            content = response.choices[0].message.content or "{}"
            payload = AnswerPayload.model_validate(json.loads(content))
        except (ValueError, IndexError, AttributeError, TypeError) as exc:
            raise ProviderResponseError(
                f"Invalid benchmark payload: {exc}",
                raw_response=raw,
                usage=usage if usage_observed else None,
            ) from exc
        return ProviderResponse(
            payload=payload, usage=usage, raw_response=raw, usage_observed=usage_observed
        )
