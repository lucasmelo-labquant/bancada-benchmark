from __future__ import annotations

import json
import re
from typing import Any

from tcc_benchmark.config import ModelConfig
from tcc_benchmark.providers.base import (
    ProviderResponse,
    ProviderResponseError,
    system_instruction,
    user_prompt,
)
from tcc_benchmark.schemas import AnswerPayload, BenchmarkItem, Citation, ExecutionMode, Usage
from tcc_benchmark.secrets import get_secret
from tcc_benchmark.tls import configure_system_trust


def _retry_delay_seconds(details: Any, fallback: float) -> float:
    """Read Google's RetryInfo while keeping a bounded fallback for transient errors."""
    payload = details if isinstance(details, dict) else {}
    error = payload.get("error", payload)
    for detail in error.get("details", []) if isinstance(error, dict) else []:
        if not isinstance(detail, dict):
            continue
        raw_delay = str(detail.get("retryDelay", ""))
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)s", raw_delay)
        if match:
            return min(float(match.group(1)) + 1.0, 65.0)
    serialized = json.dumps(details, ensure_ascii=True)
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", serialized, re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1.0, 65.0)
    return fallback


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str | None = None):
        resolved_key = api_key or get_secret("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        configure_system_trust()
        from google import genai
        from google.genai import types

        self.client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
        )

    @staticmethod
    def _grounding_citations(response: Any) -> tuple[list[Citation], int]:
        citations: list[Citation] = []
        used_search = False
        for candidate in response.candidates or []:
            metadata = candidate.grounding_metadata
            if metadata is None:
                continue
            used_search = used_search or bool(metadata.web_search_queries)
            for chunk in metadata.grounding_chunks or []:
                web = chunk.web
                if web and web.uri:
                    citations.append(
                        Citation(
                            document_id=None,
                            page=None,
                            url=web.uri,
                            quote=web.title,
                        )
                    )
        unique = {citation.url: citation for citation in citations}
        return list(unique.values()), int(used_search)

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
        from google.genai import types

        config: dict[str, Any] = {
            "system_instruction": system_instruction(item, mode),
            "max_output_tokens": max_output_tokens,
        }
        # Gemini 3.x removed sampling controls from this API surface. Repeated
        # runs measure response variance instead of claiming deterministic decoding.
        if not model.model_id.startswith("gemini-3"):
            config["temperature"] = temperature
            if seed is not None:
                config["seed"] = seed
        if mode == ExecutionMode.WEB_SEARCH:
            if not model.supports_web_search:
                raise ValueError(f"{model.display_name} does not support Google Search grounding.")
            config["tools"] = [types.Tool(google_search=types.GoogleSearch())]
            # Gemini 2.5 does not guarantee combining built-in tools with response schemas.
            # The raw answer remains untouched and grounding metadata supplies the citations.
        else:
            config["response_mime_type"] = "application/json"
            # Gemini's JSON Schema interface preserves Pydantic's strict object
            # constraints; the legacy OpenAPI subset rejects additionalProperties.
            config["response_json_schema"] = AnswerPayload.model_json_schema()

        # Retries are explicit runner attempts, each with an immutable audit row.
        response = self.client.models.generate_content(
            model=model.model_id,
            contents=user_prompt(item, context),
            config=types.GenerateContentConfig(**config),
        )
        raw = response.model_dump(mode="json", exclude_none=True)
        grounding_citations, web_calls = self._grounding_citations(response)

        metadata = response.usage_metadata
        total_tokens = metadata.total_token_count or 0 if metadata else 0
        output_tokens = (
            (metadata.candidates_token_count or 0) + (metadata.thoughts_token_count or 0)
            if metadata
            else 0
        )
        input_tokens = max(total_tokens - output_tokens, 0)
        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            web_search_calls=web_calls,
        )
        usage_observed = bool(
            metadata
            and metadata.total_token_count is not None
            and metadata.candidates_token_count is not None
        )
        try:
            if mode == ExecutionMode.WEB_SEARCH:
                try:
                    payload = AnswerPayload.model_validate(json.loads(response.text))
                except (json.JSONDecodeError, ValueError):
                    payload = AnswerPayload(
                        answer=response.text,
                        abstained=False,
                        citations=[],
                        calculation=None,
                        confidence=None,
                    )
                if grounding_citations:
                    payload = payload.model_copy(update={"citations": grounding_citations})
            else:
                payload = response.parsed
                if not isinstance(payload, AnswerPayload):
                    payload = AnswerPayload.model_validate_json(response.text)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ProviderResponseError(
                f"Invalid benchmark payload: {exc}",
                raw_response=raw,
                usage=usage if usage_observed else None,
            ) from exc
        return ProviderResponse(
            payload=payload, usage=usage, raw_response=raw, usage_observed=usage_observed
        )
