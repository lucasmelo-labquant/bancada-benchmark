import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tcc_benchmark import artifact_execution, fair_execution
from tcc_benchmark.runner import load_dataset

ROOT = Path(__file__).resolve().parents[1]
FINANCE = ROOT / "examples/financeiro"


def test_financial_cases_prepare_without_model_calls():
    rubrics = json.loads((FINANCE / "rubricas.json").read_bytes())["items"]
    ids = set()
    for name, contract, engine, size in (
        ("respostas", "response", fair_execution, 87),
        ("tarefas", "artifacts", artifact_execution, 9),
    ):
        bundle = json.loads((FINANCE / f"{name}.json").read_bytes())
        plan = engine.prepare(bundle, round_id="exemplo", conditions=("C0",), providers=("codex",))
        assert not plan["execution_authorized"]
        assert len(plan["cells"]) == len(bundle["items"]) == size
        assert not bundle["references"]
        for row in bundle["items"]:
            iid = row["item_id"]
            assert iid not in ids and rubrics[iid]["contract"] == contract
            assert not row["c1_reference_ids"]
            assert set(row["public_files"]) == {"case.json"}
            assert rubrics[iid]["criteria"]
            ids.add(iid)
    assert ids == set(rubrics)
    assert len(load_dataset(ROOT / "benchmark/datasets/pilot_example.json").items) > 0


def test_dashboard_opens_without_a_configured_model_or_database(tmp_path, monkeypatch):
    monkeypatch.setenv("TCC_BENCHMARK_DB", str(tmp_path / "missing.sqlite3"))
    app = AppTest.from_file(str(ROOT / "src/tcc_benchmark/dashboard.py")).run()
    assert not app.exception
    assert len(app.tabs) == 6
    assert app.button[0].disabled
