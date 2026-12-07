import json
from copy import deepcopy

import pytest

from tcc_benchmark import artifact_execution as artifacts
from tcc_benchmark import fair_execution as fair
from tcc_benchmark.codex_cli import candidate_prompt


@pytest.fixture
def bundle():
    return {"schema_version": 1, "dataset_id": "artifact-development", "dataset_version": "1",
            "items": [{"item_id": "i1", "version": "1", "question": "Concilie os valores.",
                       "case_data": "Dados no arquivo.", "public_files": {"case.json": "{}"},
                       "c1_reference_ids": []}], "references": []}


def test_explicit_low_three_artifact_contract_is_private_and_offline(bundle):
    old_protocols = dict(fair.SUPPORTED_PROTOCOLS)
    plan = artifacts.prepare(bundle, round_id="artifact-probe")
    assert plan["providers"] == ["codex"]
    assert plan["protocol_sha256"] == artifacts.PROTOCOL_SHA256
    assert plan["protocol"]["common"]["required_artifacts"] == ["solution.py", "results.json", "memo.md"]
    assert plan["protocol"]["native"]["codex"]["reasoning_effort"] == "low"
    core = artifacts._core()
    case = core._case(bundle, bundle["items"][0], "C0", plan["protocol"])
    prompt = candidate_prompt(case, True)
    assert case.required_artifacts == ("solution.py", "results.json", "memo.md")
    assert all(name in prompt for name in case.required_artifacts)
    assert "response.md" not in prompt
    assert "src/tcc_benchmark/artifact_execution.py" in plan["runtime"]["sources"]
    assert fair.SUPPORTED_PROTOCOLS == old_protocols
    assert fair.load_protocol()["common"]["required_artifacts"] == ["response.md"]
    assert artifacts.execute(plan, bundle)["inference_started"] is False


def test_old_profiles_and_paid_provider_cannot_silently_enter_artifact_plan(bundle):
    with pytest.raises(fair.FairExecutionError):
        artifacts.prepare(bundle, round_id="x", providers=("fireworks",))
    with pytest.raises(fair.FairExecutionError):
        artifacts.prepare(bundle, round_id="x", protocol_path=fair.SOL61_LOW_PROTOCOL)


def test_new_contract_is_pinned_and_unchanged_engine_is_still_snapshotted(bundle, tmp_path):
    value = fair.read_json(artifacts.PROTOCOL)
    assert fair.digest(value) == artifacts.PROTOCOL_SHA256
    changed = deepcopy(value)
    changed["common"]["required_artifacts"] = ["results.json"]
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(fair.FairExecutionError, match="Unsupported protocol"):
        artifacts.prepare(bundle, round_id="x", protocol_path=path)
    plan = artifacts.prepare(bundle, round_id="x")
    assert "src/tcc_benchmark/fair_execution.py" in plan["runtime"]["sources"]


def test_execution_still_requires_specific_saved_plan_authorization(bundle):
    plan = artifacts.prepare(bundle, round_id="x")
    with pytest.raises(fair.FairExecutionError, match="authorization"):
        artifacts.execute(plan, bundle, execute=True)


def test_importer_uses_only_explicit_known_contract(tmp_path, monkeypatch):
    from tcc_benchmark import fair_workbench

    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    (tmp_path / "public_bundle.json").write_text("{}", encoding="utf-8")
    called = []

    def verifier(path):
        called.append(path)
        raise ValueError("sentinel")

    monkeypatch.setattr(artifacts, "verify_run", verifier)
    with pytest.raises(ValueError, match="sentinel"):
        fair_workbench._snapshot(tmp_path, contract="artifacts")
    assert called == [tmp_path]
    with pytest.raises(ValueError, match="Unknown"):
        fair_workbench._snapshot(tmp_path, contract="untrusted")
