import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_isolated_from_the_financial_study(tmp_path):
    demo = tmp_path / "oficina"
    shutil.copytree(ROOT / "workbench/examples/oficina", demo)
    library = tmp_path / "library/tcc_benchmark"
    library.mkdir(parents=True)
    for module in ("__init__", "retrieval", "rubric_scoring", "schemas", "secrets", "tls"):
        shutil.copyfile(ROOT / f"src/tcc_benchmark/{module}.py", library / f"{module}.py")
    env = {**os.environ, "PYTHONPATH": str(library.parent), "PYTHONIOENCODING": "utf-8"}
    run = tmp_path / "resultado"
    check = """
import runpy
import socket
import sys
from pathlib import Path

def blocked(*args, **kwargs):
    raise AssertionError("The offline demo tried to access the network")

socket.socket.connect = socket.create_connection = blocked
sys.argv = ["oficina/demo.py", "--output", "resultado"]
runpy.run_path(sys.argv[0], run_name="__main__")
for key, module in sys.modules.items():
    if key == "tcc_benchmark" or key.startswith("tcc_benchmark."):
        assert Path(module.__file__).is_relative_to(Path("library").resolve())
"""
    command = [sys.executable, "-B", "-c", check]
    first = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr

    def read(name):
        return json.loads((run / f"{name}.json").read_text(encoding="utf-8"))

    calls = read("tentativas")
    assert len(calls) == len({(entry["item_id"], entry["condition"]) for entry in calls}) == 6
    pump = {entry["condition"]: entry["input"] for entry in calls if entry["item_id"] == "oficina-01"}
    assert len({entry["case_data"] for entry in pump.values()}) == 1
    assert len({entry["question"] for entry in pump.values()}) == 1
    assert pump["C0"]["references"] == []
    assert pump["C1"]["references"] == pump["C2"]["references"]
    assert [ref["chunk_id"] for ref in pump["C2"]["references"]] == ["manual-vibracao"]
    stock = {entry["condition"]: entry["input"] for entry in calls if entry["item_id"] == "oficina-02"}
    assert stock["C0"] == stock["C1"]
    assert [ref["chunk_id"] for ref in stock["C2"]["references"]] == ["manual-ferramentas"]
    assert all(set(entry["input"]) == {"case_data", "question", "references"} for entry in calls)
    bundle = read("correcao")
    assert {d["state"] for review in bundle["reviews"] for d in review["decisions"]} == {"met", "not_met"}
    result = read("resultado")
    assert result["purpose"] == "synthetic_example"
    assert [cell["coverage"]["fully_correct_responses"] for cell in result["cells"]] == [1, 2, 2]
    assert [cell["coverage"]["human_adjudicated_successes"] for cell in result["cells"]] == [0, 0, 0]
    originals = {p.name: p.read_bytes() for p in run.iterdir()}
    repeat = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, check=False)
    assert repeat.returncode != 0
    assert {p.name: p.read_bytes() for p in run.iterdir()} == originals
