"""Pretraining with batch-building workers trains the same model as without them.

The sampler runs in the training process and the collate is deterministic, so for a fixed seed the loss history
must not depend on where batches are built. This runs the real ``FEMRBatchProcessor`` in workers started by
forkserver, the default.
"""

from __future__ import annotations

import dataclasses
import json

from .e2e import FIXTURE_CONFIG, run_e2e


def _pretrain(tmp_path, workers):
    config = dataclasses.replace(
        FIXTURE_CONFIG, pretrain=dataclasses.replace(FIXTURE_CONFIG.pretrain, dataloader_num_workers=workers)
    )
    result = run_e2e(tmp_path, profile="probe", config=config)
    directory = result.artifacts["pretrain"]
    (state,) = directory.rglob("trainer_state.json")
    history = json.loads(state.read_text())["log_history"]
    summaries = [
        data
        for path in sorted(directory.rglob("*.json"))
        if isinstance(data := json.loads(path.read_text()), dict) and "dataloader" in data
    ]
    assert summaries, "the pretraining summary records the dataloader plan"
    return history, summaries[0]["dataloader"]


def _losses(history):
    return [(entry["step"], entry[key]) for entry in history for key in ("loss", "eval_loss") if key in entry]


def test_workers_give_the_same_loss_history(tmp_path):
    serial, serial_plan = _pretrain(tmp_path / "serial", 0)
    parallel, parallel_plan = _pretrain(tmp_path / "parallel", 2)
    assert serial_plan["workers"] == 0 and serial_plan["main_torch_threads"] is None
    assert parallel_plan["workers"] == 2 and parallel_plan["worker_torch_threads"] == 1
    assert parallel_plan["persistent_workers"] is True
    assert parallel_plan["start_method"] == "forkserver"
    assert _losses(serial), "the fixture logs training and evaluation losses"
    assert _losses(parallel) == _losses(serial)
