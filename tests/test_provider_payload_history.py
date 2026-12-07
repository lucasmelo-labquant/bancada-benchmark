"""A malformed returned payload remains an auditable, costed attempt when usage is observed."""

from types import SimpleNamespace

import pytest

from tcc_benchmark.config import ModelConfig, ModelPricing
from tcc_benchmark.providers.base import ProviderResponseError
from tcc_benchmark.providers.fireworks_provider import FireworksProvider
from tcc_benchmark.providers.gemini_provider import GeminiProvider
from tcc_benchmark.providers.openai_provider import OpenAIProvider
from tcc_benchmark.runner import BenchmarkRunner
from tcc_benchmark.schemas import BenchmarkDataset, BenchmarkItem, ExecutionMode, RunSpec


def item():
    return BenchmarkItem(
        item_id="synthetic-payload-test",
        question="Pergunta simulada",
        reference_answer="",
        task_family="market_knowledge",
        risk_level="low",
        evaluation_method="criteria",
    )


def fake_provider(content, *, choices=True):
    provider = object.__new__(FireworksProvider)
    raw = {
        "choices": [{"message": {"content": content}}] if choices else [],
        "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
        "synthetic": True,
    }
    response = SimpleNamespace(
        model_dump=lambda **kwargs: raw,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))] if choices else [],
    )
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response))
    )
    return provider, raw


@pytest.mark.parametrize("content,choices", [("{invalid", True), ("{}", True), ("{}", False)])
def test_fireworks_retains_invalid_response_and_observed_usage(content, choices):
    provider, raw = fake_provider(content, choices=choices)
    model = ModelConfig(key="fake", provider="fireworks", model_id="fake", display_name="Fake")
    with pytest.raises(ProviderResponseError) as captured:
        provider.generate(
            model=model,
            item=item(),
            mode=ExecutionMode.CLOSED_BOOK,
            context=None,
            max_output_tokens=100,
            temperature=0.0,
            seed=None,
        )
    assert captured.value.raw_response == raw
    assert captured.value.usage.total_tokens == 20


def test_runner_retains_malformed_payload_and_cost_without_content_grade():
    provider, raw = fake_provider("{invalid")
    model = ModelConfig(
        key="fake",
        provider="fireworks",
        model_id="fake",
        display_name="Fake",
        pricing=ModelPricing(input_usd_per_million=1, output_usd_per_million=2),
    )
    question = item()
    dataset = BenchmarkDataset(
        dataset_id="fixture",
        title="Fixture",
        version="1",
        created_at="2026-10-21",
        description="Synthetic only",
        items=[question],
    )
    spec = RunSpec(provider="fireworks", model_key="fake", modes=[ExecutionMode.CLOSED_BOOK])
    result = BenchmarkRunner(provider=provider, model=model, store=None)._run_one(
        "fixture", dataset, question, ExecutionMode.CLOSED_BOOK, 1, spec
    )
    assert result.status == "error" and result.payload is None
    assert result.raw_response == raw and result.usage.total_tokens == 20
    assert result.cost_usd == pytest.approx(0.000023)


def test_openai_uses_explicit_schema_and_preserves_invalid_payload():
    calls = []
    raw = {
        "output": [],
        "usage": {"input_tokens": 17, "output_tokens": 3, "total_tokens": 20},
        "synthetic": True,
    }
    response = SimpleNamespace(model_dump=lambda **kwargs: raw, output_text="{invalid")
    provider = object.__new__(OpenAIProvider)

    def create(**kwargs):
        calls.append(kwargs)
        return response

    provider.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    model = ModelConfig(
        key="fixture", provider="openai", model_id="fixture", display_name="Fixture"
    )
    with pytest.raises(ProviderResponseError) as captured:
        provider.generate(
            model=model,
            item=item(),
            mode=ExecutionMode.CLOSED_BOOK,
            context=None,
            max_output_tokens=100,
            temperature=0.0,
            seed=None,
        )
    assert len(calls) == 1
    assert calls[0]["text"]["format"]["type"] == "json_schema"
    assert calls[0]["text"]["format"]["strict"]
    assert captured.value.raw_response == raw and captured.value.usage.total_tokens == 20


def test_missing_usage_never_becomes_a_free_return():
    provider, _ = fake_provider(
        '{"answer":"texto","abstained":false,"citations":[],"calculation":null,"confidence":null}'
    )
    provider.client.chat.completions.create().model_dump = lambda **kwargs: {"usage": None}
    model = ModelConfig(
        key="fake",
        provider="fireworks",
        model_id="fake",
        display_name="Fake",
        pricing=ModelPricing(input_usd_per_million=1, output_usd_per_million=2),
    )
    question = item()
    dataset = BenchmarkDataset(
        dataset_id="fixture",
        title="Fixture",
        version="1",
        created_at="2026-10-21",
        description="Synthetic only",
        items=[question],
    )
    spec = RunSpec(provider="fireworks", model_key="fake", modes=[ExecutionMode.CLOSED_BOOK])
    result = BenchmarkRunner(provider=provider, model=model, store=None)._run_one(
        "fixture", dataset, question, ExecutionMode.CLOSED_BOOK, 1, spec
    )
    assert result.status == "success" and result.cost_usd is None


@pytest.mark.parametrize("provider_cls", [OpenAIProvider, FireworksProvider])
def test_openai_sdk_retries_are_disabled_without_constructing_a_real_client(
    monkeypatch, provider_cls
):
    import openai

    captured = []
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.append(kwargs) or object())
    module = "tcc_benchmark.providers." + (
        "openai_provider" if provider_cls is OpenAIProvider else "fireworks_provider"
    )
    monkeypatch.setattr(module + ".configure_system_trust", lambda: None)
    provider_cls(api_key="synthetic-not-a-key")
    assert captured[0]["max_retries"] == 0


def test_gemini_sdk_and_application_retries_are_disabled(monkeypatch):
    from google import genai
    from google.genai import errors

    captured, calls = [], []
    monkeypatch.setattr(genai, "Client", lambda **kwargs: captured.append(kwargs) or object())
    monkeypatch.setattr(
        "tcc_benchmark.providers.gemini_provider.configure_system_trust", lambda: None
    )
    provider = GeminiProvider(api_key="synthetic-not-a-key")
    assert captured[0]["http_options"].retry_options.attempts == 1

    def fail(**kwargs):
        calls.append(kwargs)
        raise errors.ClientError(429, {"error": {"message": "simulated rate limit"}})

    provider.client = SimpleNamespace(models=SimpleNamespace(generate_content=fail))
    model = ModelConfig(key="fake", provider="gemini", model_id="fixture", display_name="Fixture")
    with pytest.raises(errors.ClientError):
        provider.generate(
            model=model,
            item=item(),
            mode=ExecutionMode.CLOSED_BOOK,
            context=None,
            max_output_tokens=100,
            temperature=0.0,
            seed=None,
        )
    assert len(calls) == 1


def test_gemini_invalid_return_retains_content_and_usage():
    raw = {"text": "{invalid", "synthetic": True}
    response = SimpleNamespace(
        model_dump=lambda **kwargs: raw,
        candidates=[],
        text="{invalid",
        parsed=None,
        usage_metadata=SimpleNamespace(
            total_token_count=20, candidates_token_count=3, thoughts_token_count=0
        ),
    )
    provider = object.__new__(GeminiProvider)
    provider.client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: response)
    )
    model = ModelConfig(key="fake", provider="gemini", model_id="fixture", display_name="Fixture")
    with pytest.raises(ProviderResponseError) as captured:
        provider.generate(
            model=model,
            item=item(),
            mode=ExecutionMode.CLOSED_BOOK,
            context=None,
            max_output_tokens=100,
            temperature=0.0,
            seed=None,
        )
    assert captured.value.raw_response == raw and captured.value.usage.total_tokens == 20
