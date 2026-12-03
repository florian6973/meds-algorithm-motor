"""Connect this algorithm to the shared acceptance suite."""

import os
from dataclasses import replace
from pathlib import Path

# Fixture configurations run on CPU for bit-reproducibility (ORA's pure-PyTorch reference attention);
# hiding GPUs keeps subprocesses off a shared accelerator. Real runs use the configured device.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
from meds_algorithm.conformance.cases import AlgorithmCase  # noqa: E402

from motor.config import MOTORConfig  # noqa: E402
from motor.motor import STUB_PROFILES, create_repository  # noqa: E402

from .e2e import FIXTURE_CONFIG, fitted_codes, prepare_meds_dev_run, run_e2e  # noqa: E402

PRESETS = Path(__file__).resolve().parents[1] / "src" / "motor" / "presets"


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="motor",
        create_repository=create_repository,
        configurations=(
            MOTORConfig(),  # source defaults
            FIXTURE_CONFIG,
            MOTORConfig.from_file(PRESETS / "demo_True.yaml"),
            replace(FIXTURE_CONFIG, probe=replace(FIXTURE_CONFIG.probe, regularisation_selection="validation_split")),
        ),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param
