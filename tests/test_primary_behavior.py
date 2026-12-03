"""Required algorithm-owned proof that MOTOR performs its primary behavior.

Adapted from florian6973/meds-model-motor-ft@9c25013 and meds-model-motor-lp@d8cf883
``tests/test_primary_behavior.py``. For both profiles:

1. a known code survives the model's real selection layer: it is in the trained tokenizer vocabulary
   and in the fitted MOTOR pretraining task set, read from the published artifact;
2. the profile's readout recovers the label that code alone determines on held-out subjects;
3. the same pipeline with shuffled labels does not;
4. finetune: the encoder moved (a frozen backbone would be a probe under a finetune's name);
   probe: the encoder did not move and the published readout carries no encoder tensors.
"""

import dataclasses
import json
from pathlib import Path

import polars as pl
from sklearn.metrics import roc_auc_score

from motor.__main__ import PRESETS
from motor.config import MOTORConfig

from .e2e import run_e2e
from .motor_signal import SIGNAL_CODE

POSITIVE_AUROC_FLOOR = 0.75
CONTROL_AUROC_CEILING = 0.65
REQUIRED_MARGIN = 0.15
FIXTURE = {"n_train": 400, "n_tuning": 80, "n_held_out": 200}
#: Both profiles run on the packaged MEDS-DEV smoke preset (presets/demo_True.yaml), as the old tests ran on
#: DEMO_OVERRIDES: a 2-layer, 64-wide MOTOR pretrained for 60 steps. The shared conformance fixture
#: (32-wide, 40 steps) is enough for the contract checks but too weak for a signal floor: on it the probe
#: scored 0.713 and the finetune 0.548.
DEMO = MOTORConfig.from_file(PRESETS / "demo_True.yaml")
#: The finetune also gets meds-model-motor-ft@9c25013's own optimisation budget. Fixture subjects are ~21
#: positions each, so a 4,096-token batch holds most of the cohort and eight epochs are a handful of
#: optimizer steps; no randomly initialised head trains in that. 256-token batches over 40 epochs
#: (patience 10) give it hundreds. The probe needs no change: LogisticRegressionCV is convex and sees
#: every example at once.
CONFIGS = {
    "finetune": dataclasses.replace(
        DEMO, finetune=dataclasses.replace(DEMO.finetune, tokens_per_batch=256, num_epochs=40, patience=10)
    ),
    "probe": DEMO,
}


def _auroc(result) -> float:
    step = "predict_finetune" if "predict_finetune" in result.artifacts else "predict_probe"
    predictions = pl.read_parquet(Path(result.artifacts[step]) / "predictions.parquet")
    truth = pl.read_parquet(Path(result.labels_dir) / "held_out.parquet")
    joined = truth.join(predictions, on=["subject_id", "prediction_time"], how="inner")
    assert joined.height == truth.height, "predictions must cover every held-out key"
    assert joined["boolean_value"].n_unique() == 2, "the evaluation split is single-class"
    return float(roc_auc_score(joined["boolean_value"].to_numpy(), joined["predicted_boolean_probability"].to_numpy()))


def _summary(directory) -> dict:
    return json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))


def _codes(directory, name: str) -> set[str]:
    return {line for line in (Path(directory) / name).read_text(encoding="utf-8").splitlines() if line}


def test_primary_behavior(profile, tmp_path):
    positive = run_e2e(tmp_path / "positive", profile=profile, config=CONFIGS[profile], fixture_kwargs=FIXTURE)
    data = positive.artifacts["preprocess_data"]
    assert SIGNAL_CODE in _codes(data, "vocabulary_codes.txt"), "the signal code never reaches the model's vocabulary"
    assert SIGNAL_CODE in _codes(data, "motor_tasks.txt"), "pretraining never receives the signal code as a target"

    if profile == "finetune":
        trained = _summary(positive.artifacts["train_finetune"])
        assert trained["encoder_load"]["encoder_tensors_verified"] > 0, trained["encoder_load"]
        assert trained["encoder_delta"]["any_changed"], "gradient never reached the encoder"
    else:
        embeddings = _summary(positive.artifacts["infer_embeddings"])
        load = embeddings["encoder_load"]
        assert load["encoder_tensors_verified"] > 0 and load["trainable_parameters_after_freeze"] == 0, load
        probe = Path(positive.artifacts["train_probe"])
        assert sum(p.stat().st_size for p in probe.rglob("*") if p.is_file()) < 5_000_000
        trained = _summary(probe)
        assert trained["convergence"]["converged"] is True, trained["convergence"]
        assert trained["selection"]["held_out_read"] is False

    positive_auroc = _auroc(positive)
    control = run_e2e(
        tmp_path / "control", profile=profile, config=CONFIGS[profile], fixture_kwargs={**FIXTURE, "shuffle_labels": True}
    )
    control_auroc = _auroc(control)
    assert positive_auroc >= POSITIVE_AUROC_FLOOR, f"{profile} scored {positive_auroc:.3f} where {SIGNAL_CODE} determines the label"
    assert control_auroc <= CONTROL_AUROC_CEILING, f"shuffled-label control scored {control_auroc:.3f}"
    assert positive_auroc - control_auroc >= REQUIRED_MARGIN, (positive_auroc, control_auroc)
