"""``pretrain.max_train_hours``: a run stopped by its time budget still publishes a usable backbone.

The limit fires at a step that is not on the evaluation/save cadence; the Trainer must evaluate and save there,
restore the best checkpoint, and the probe profile must run on the result.
"""

from __future__ import annotations

import dataclasses
import json

from .e2e import FIXTURE_CONFIG, run_e2e


def _find_stopping(directory):
    for path in sorted(directory.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if isinstance(item.get("stopping"), dict) and "reason" in item["stopping"]:
                    return item
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
    raise AssertionError(f"no pretraining stopping record under {directory}")


def test_a_time_budget_stop_publishes_a_backbone_the_probe_can_use(tmp_path):
    # 1e-7 h is 0.36 ms: the budget is spent by the end of the first step, far from the 20-step eval/save cadence.
    config = dataclasses.replace(
        FIXTURE_CONFIG, pretrain=dataclasses.replace(FIXTURE_CONFIG.pretrain, max_train_hours=1e-7)
    )
    result = run_e2e(tmp_path, profile="probe", config=config)
    summary = _find_stopping(result.artifacts["pretrain"])
    stopping = summary["stopping"]
    assert stopping["reason"] == "time_budget"
    assert stopping["time_budget_hit"] is True
    assert stopping["steps_run"] == 1
    assert summary["evaluations"] >= 1, "the Trainer must evaluate at the step the budget ran out"
    assert summary["best_eval_loss"] is not None
    assert any(result.artifacts["predict_probe"].rglob("*.parquet"))
