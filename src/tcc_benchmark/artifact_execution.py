"""Closed three-artifact development contract over the unchanged fair executor.

This instantiates the existing engine in a private module namespace. No adapter,
historical source or response-only profile is modified. Preparation is offline;
inference still needs a saved plan, explicit hash confirmation and authorization.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from . import fair_execution
from .paths import ROOT

PROTOCOL = ROOT / "benchmark/protocols/fair_execution_artifacts_sol61_low_v1.json"
PROTOCOL_SHA256 = "e31b7c4ecd45f65ba0b71b5ba4a4b0ec111ef12c0b882496a3a1ae17b6fee455"
REFERENCES_PROTOCOL = (
    ROOT / "benchmark/protocols/fair_execution_artifacts_references_sol61_low_v1.json"
)
REFERENCES_PROTOCOL_SHA256 = "51302b43e467a1dcfd5e0f5ce586c97c7874138ac1e097f30371e9ca30230858"
OUTPUT_ROOT = ROOT / "data/local/fair_artifact_execution_v1"


def _core():
    spec = importlib.util.spec_from_file_location(
        "tcc_benchmark._fair_artifact_execution_v1", Path(fair_execution.__file__)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Closed contract instantiation, never an arbitrary user settings overlay.
    module.PROTOCOL = PROTOCOL
    module.FairExecutionError = fair_execution.FairExecutionError
    module.SUPPORTED_PROTOCOLS = {
        PROTOCOL_SHA256: PROTOCOL, REFERENCES_PROTOCOL_SHA256: REFERENCES_PROTOCOL,
    }
    module.OUTPUT_ROOT = OUTPUT_ROOT
    module.PROVIDERS = ("codex",)
    module.IMPLEMENTATION_FILES = (*module.IMPLEMENTATION_FILES,
        "src/tcc_benchmark/artifact_execution.py",
        "benchmark/protocols/fair_execution_artifacts_sol61_low_v1.json",
        "benchmark/protocols/fair_execution_artifacts_references_sol61_low_v1.json")
    return module


def prepare(bundle, **kwargs):
    kwargs.setdefault("protocol_path", PROTOCOL)
    kwargs.setdefault("providers", ("codex",))
    return _core().prepare(bundle, **kwargs)


def execute(plan, bundle, **kwargs):
    kwargs.setdefault("protocol_path", PROTOCOL)
    return _core().execute(plan, bundle, **kwargs)


def verify_run(output: Path):
    return _core().verify_run(output)


def main(argv=None):
    return _core().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
