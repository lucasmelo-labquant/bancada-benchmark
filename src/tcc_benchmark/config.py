from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tcc_benchmark.paths import BENCHMARK_DIR


class ModelPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    web_search_usd_per_thousand: float | None = Field(default=None, ge=0)
    collected_at: str | None = None
    source_url: str | None = None


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    provider: str
    model_id: str
    display_name: str
    enabled: bool = True
    supports_web_search: bool = False
    supports_json_schema: bool = True
    context_window: int | None = None
    pricing: ModelPricing = Field(default_factory=ModelPricing)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_models(path: Path | None = None) -> dict[str, ModelConfig]:
    raw = load_json(path or BENCHMARK_DIR / "configs" / "models.json")
    models = [ModelConfig.model_validate(item) for item in raw["models"]]
    return {model.key: model for model in models}


def calculate_cost(
    pricing: ModelPricing,
    input_tokens: int,
    output_tokens: int,
    web_search_calls: int = 0,
) -> float | None:
    if pricing.input_usd_per_million is None or pricing.output_usd_per_million is None:
        return None
    cost = input_tokens * pricing.input_usd_per_million / 1_000_000
    cost += output_tokens * pricing.output_usd_per_million / 1_000_000
    if web_search_calls:
        if pricing.web_search_usd_per_thousand is None:
            return None
        cost += web_search_calls * pricing.web_search_usd_per_thousand / 1_000
    return cost
