import json
import socket
from pathlib import Path

from typer.testing import CliRunner

from tcc_benchmark.cli import app
from tcc_benchmark.rubric_scoring import score_experiment

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "benchmark/scoring/examples/toy_bundle.json"
runner = CliRunner()


def test_offline_cli_and_generic_report(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Scoring cannot use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    assert runner.invoke(app, ["scoring", "validate", str(TOY)]).exit_code == 0
    target = tmp_path / "report.json"
    result = runner.invoke(app, ["scoring", "report", str(TOY), "--output", str(target)])
    assert result.exit_code == 0, result.output
    expected = score_experiment(json.loads(TOY.read_text(encoding="utf-8")))
    assert json.loads(target.read_text(encoding="utf-8")) == expected
    assert expected["purpose"] == "synthetic_example"


def test_cli_does_not_overwrite_input_or_report(tmp_path):
    target = tmp_path / "preserved.json"
    target.write_text("preserve", encoding="utf-8")
    result = runner.invoke(app, ["scoring", "report", str(TOY), "--output", str(target)])
    assert result.exit_code != 0 and target.read_text(encoding="utf-8") == "preserve"
    result = runner.invoke(app, ["scoring", "report", str(TOY), "--output", str(TOY)])
    assert result.exit_code != 0


def test_cli_cannot_publish_into_historical_datasets():
    target = ROOT / "benchmark/datasets/forbidden_scoring_result.json"
    result = runner.invoke(app, ["scoring", "report", str(TOY), "--output", str(target)])
    assert result.exit_code != 0 and not target.exists()


def test_prepare_templates_never_creates_judgments(tmp_path):
    target = tmp_path / "reviews.json"
    result = runner.invoke(app, ["scoring", "prepare-reviews", str(TOY), "--output", str(target)])
    assert result.exit_code == 0, result.output
    forms = json.loads(target.read_text(encoding="utf-8"))["review_templates"]
    assert forms
    assert all(d["state"] == "pending" for form in forms for d in form["decisions"])
    assert all(not form["critical_errors_checked"] for form in forms)


def test_cli_verifies_numbers_in_a_nonfinancial_domain(tmp_path):
    references, observations = tmp_path / "reference.json", tmp_path / "values.json"
    references.write_text(
        json.dumps(
            {
                "power": {
                    "value": "12",
                    "unit": "W",
                    "absolute_tolerance": "0.1",
                    "relative_tolerance": "0",
                }
            }
        )
    )
    observations.write_text(json.dumps({"power": {"value": "12.05", "unit": "W"}}))
    result = runner.invoke(app, ["scoring", "verify-numbers", str(references), str(observations)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["fields"]["power"]["state"] == "met"


def test_cli_rejects_non_object_json(tmp_path):
    source = tmp_path / "invalid.json"
    source.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["scoring", "validate", str(source)]).exit_code != 0
