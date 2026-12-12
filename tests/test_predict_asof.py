"""``uncovered_key_policy=asof`` at predict time.

``infer`` and the finetune's evaluation emit one position per gap between two events, matched to a
single prediction time. A second label in the same gap is matched by no position, and on an hourly
task that is most labels. ``train_probe`` already offered the source's many-to-one rule (the latest
position at or before the prediction time) as ``asof``; these tests hold predict to the same rule,
so a probe fitted under ``asof`` is not evaluated under a stricter one.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from motor import _embeddings as emb
from motor import _finetune as finetune
from motor import _probe as probe
from motor import config as cfg
from motor.motor import _write_predictions

HOUR = 3_600 * 10**9
EPOCH = datetime(2020, 1, 1)


def _at(hours: int) -> datetime:
    return EPOCH + timedelta(hours=hours)


def _us(hours: int) -> int:
    return int((_at(hours) - datetime(1970, 1, 1)).total_seconds()) * 10**6


def _store(tmp_path, subjects, *, seed=0):
    """One position per subject: event at 1h, matched to the label at 2h. Feature 0 carries the label."""
    rng = np.random.default_rng(seed)
    truth = np.array([s % 2 for s in subjects], dtype=bool)
    features = rng.normal(size=(len(subjects), 3)).astype(np.float32)
    features[:, 0] += np.where(truth, 2.0, -2.0)
    emb.write_embeddings(
        tmp_path / "infer",
        {
            "features": features,
            "subject_ids": list(subjects),
            "prediction_times": [_us(2)] * len(subjects),
            "event_times": [_us(1)] * len(subjects),
            "context_positions": [5] * len(subjects),
        },
        {"rows": len(subjects), "position_rule": "test"},
    )
    return tmp_path / "infer", dict(zip(subjects, truth))


def _labels(subjects, truth, hours):
    rows = [(s, _at(h), bool(truth[s])) for s in subjects for h in hours]
    return pl.DataFrame(
        rows, schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us"), "boolean_value": pl.Boolean},
        orient="row",
    )


@pytest.mark.parametrize("settings", [cfg.ProbePredictSettings, cfg.FinetunePredictSettings])
def test_predict_accepts_asof_and_still_refuses_unknown_policies(settings):
    settings(uncovered_key_policy="asof").validate()
    with pytest.raises(ValueError, match="'asof'"):
        settings(uncovered_key_policy="drop").validate()


def _fit(tmp_path, train_subjects, truth):
    """A probe fitted with `asof`: the 3h labels share their subject's 2h position."""
    inference_dir = tmp_path / "infer"
    probe.run_supervised_train(
        inference_dir=inference_dir,
        destination=tmp_path / "probe",
        train_labels=_labels(train_subjects, truth, (2, 3)),
        validation_labels=_labels(train_subjects[:0], truth, ()),
        settings=cfg.ProbeSettings(uncovered_key_policy="asof", validation_splits=(), cv_folds=2),
    )
    return inference_dir


def test_probe_predict_asof_scores_a_key_from_the_latest_earlier_position(tmp_path):
    subjects = list(range(40))
    inference_dir, truth = _store(tmp_path, subjects)
    train, held_out = subjects[:30], subjects[30:]
    _fit(tmp_path, train, truth)
    requested = _labels(held_out, truth, (2, 3)).select("subject_id", "prediction_time")

    covered, uncovered, summary = probe.run_predict(
        model_dir=tmp_path / "probe",
        requested_labels=requested,
        destination=tmp_path,
        settings=cfg.ProbePredictSettings(uncovered_key_policy="asof"),
        inference_dir=inference_dir,
    )
    assert uncovered.height == 0
    assert covered.height == requested.height
    assert summary["exactly_matched_keys"] == len(held_out)
    assert summary["asof_rescued_keys"] == len(held_out)
    # The 3h key borrowed the 2h key's position, so it gets the same probability.
    wide = covered.with_columns(pl.col("prediction_time").dt.hour().alias("h")).pivot(
        on="h", index="subject_id", values="probability"
    )
    np.testing.assert_allclose(wide["2"].to_numpy(), wide["3"].to_numpy())


def test_probe_predict_error_policy_leaves_the_gap_uncovered(tmp_path):
    subjects = list(range(40))
    inference_dir, truth = _store(tmp_path, subjects)
    _fit(tmp_path, subjects[:30], truth)
    requested = _labels(subjects[30:], truth, (2, 3)).select("subject_id", "prediction_time")

    _, uncovered, summary = probe.run_predict(
        model_dir=tmp_path / "probe",
        requested_labels=requested,
        destination=tmp_path,
        settings=cfg.ProbePredictSettings(),
        inference_dir=inference_dir,
    )
    assert uncovered.height == 10
    assert summary["asof_rescued_keys"] == 0


def test_probe_predict_asof_cannot_borrow_for_a_key_before_any_position(tmp_path):
    subjects = list(range(40))
    inference_dir, truth = _store(tmp_path, subjects)
    _fit(tmp_path, subjects[:30], truth)
    # 0h is before the subject's only position (event at 1h).
    requested = _labels(subjects[30:], truth, (0, 2)).select("subject_id", "prediction_time")

    covered, uncovered, _ = probe.run_predict(
        model_dir=tmp_path / "probe",
        requested_labels=requested,
        destination=tmp_path,
        settings=cfg.ProbePredictSettings(uncovered_key_policy="asof"),
        inference_dir=inference_dir,
    )
    assert covered.height == 10 and uncovered.height == 10
    with pytest.raises(RuntimeError, match="even after the as-of fallback"):
        _write_predictions(
            tmp_path, requested, covered, uncovered,
            policy="asof", fallback=0.5, threshold=0.5, stage="predict_probe",
        )


def test_the_refusal_names_no_subject_or_time(tmp_path):
    requested = pl.DataFrame(
        {"subject_id": [123456789], "prediction_time": [_at(3)]},
        schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us")},
    )
    empty = requested.head(0).with_columns(pl.lit(0.5).alias("probability"))
    with pytest.raises(RuntimeError) as refused:
        _write_predictions(
            tmp_path, requested, empty, requested,
            policy="error", fallback=0.5, threshold=0.5, stage="predict_probe",
        )
    assert "123456789" not in str(refused.value)
    assert "2020" not in str(refused.value)


def test_finetune_asof_borrows_the_probability_of_the_latest_earlier_position():
    # Raw per-position output: subject 1 has positions at events 1h and 5h; subject 2 has one at 4h.
    raw = pl.DataFrame(
        {
            "subject_id": [1, 1, 2],
            "prediction_time_us": [_us(2), _us(6), _us(4)],
            "event_time_us": [_us(1), _us(5), _us(4)],
            "probability": [0.1, 0.7, 0.3],
            "context_positions": [3, 6, 2],
        }
    ).with_row_index("row_order").with_columns(pl.col("row_order").cast(pl.Int64))
    uncovered = pl.DataFrame(
        {"subject_id": [1, 1, 2], "prediction_time": [_at(3), _at(7), _at(3)]},
        schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us")},
    ).with_columns(pl.col("prediction_time").cast(pl.Datetime("us")).cast(pl.Int64).alias("prediction_time_us"))
    covered = uncovered.head(0).with_columns(pl.lit(0.0).alias("probability"))

    covered, still = finetune._asof_rescue(raw, covered, uncovered)

    got = {(r["subject_id"], r["prediction_time"].hour): r["probability"] for r in covered.to_dicts()}
    # 3h borrows the 1h position (never the later 5h one); 7h borrows 5h.
    assert got == {(1, 3): 0.1, (1, 7): 0.7}
    # Subject 2's only position is at 4h, after its 3h key: nothing to borrow.
    assert still.select("subject_id").to_series().to_list() == [2]


@pytest.mark.parametrize("preset", ["demo_True.yaml", "demo_False.yaml"])
def test_the_meds_dev_presets_apply_the_sources_asof_rule_at_every_step(preset):
    loaded = cfg.MOTORConfig.from_file(Path(cfg.__file__).parent / "presets" / preset)
    assert loaded.probe.uncovered_key_policy == "asof"
    assert loaded.probe_predict.uncovered_key_policy == "asof"
    assert loaded.finetune_predict.uncovered_key_policy == "asof"
    assert loaded.probe.unreachable_key_policy == "drop"
    assert loaded.probe_predict.unreachable_key_policy == "train_prevalence"
    assert loaded.finetune_predict.unreachable_key_policy == "train_prevalence"


# ------------------------------------------------------------------ keys asof cannot reach


def test_training_refuses_an_unreachable_label_unless_told_to_drop_it(tmp_path):
    subjects = list(range(40))
    inference_dir, truth = _store(tmp_path, subjects)
    # 0h is before every subject's only position (event at 1h): asof has nothing to borrow.
    labels = _labels(subjects[:30], truth, (0, 2, 3))
    empty = _labels(subjects[:0], truth, ())
    with pytest.raises(RuntimeError, match="unreachable_key_policy=drop"):
        probe.run_supervised_train(
            inference_dir=inference_dir, destination=tmp_path / "refused", train_labels=labels,
            validation_labels=empty,
            settings=cfg.ProbeSettings(uncovered_key_policy="asof", validation_splits=(), cv_folds=2),
        )
    summary = probe.run_supervised_train(
        inference_dir=inference_dir, destination=tmp_path / "probe", train_labels=labels,
        validation_labels=empty,
        settings=cfg.ProbeSettings(
            uncovered_key_policy="asof", unreachable_key_policy="drop", validation_splits=(), cv_folds=2
        ),
    )
    assert summary["uncovered_train_labels"] == 30
    assert summary["unreachable_key_policy"] == "drop"


def test_predict_fills_only_what_asof_cannot_reach_with_the_training_prevalence(tmp_path):
    subjects = list(range(40))
    inference_dir, truth = _store(tmp_path, subjects)
    _fit(tmp_path, subjects[:30], truth)
    # 0h unreachable, 2h exact, 3h rescued by asof.
    requested = _labels(subjects[30:], truth, (0, 2, 3)).select("subject_id", "prediction_time")
    settings = cfg.ProbePredictSettings(uncovered_key_policy="asof", unreachable_key_policy="train_prevalence")
    covered, uncovered, summary = probe.run_predict(
        model_dir=tmp_path / "probe", requested_labels=requested, destination=tmp_path,
        settings=settings, inference_dir=inference_dir,
    )
    assert (covered.height, uncovered.height) == (20, 10)
    prevalence = float(summary["train_prevalence"])
    coverage = _write_predictions(
        tmp_path, requested, covered, uncovered, policy="asof", fallback=prevalence,
        threshold=0.5, stage="predict_probe", unreachable="train_prevalence",
    )
    assert coverage["filled_keys"] == 10 and coverage["unreachable_key_policy"] == "train_prevalence"
    written = pl.read_parquet(tmp_path / "predictions.parquet")
    assert written.height == requested.height
    at = written.with_columns(pl.col("prediction_time").dt.hour().alias("h"))
    np.testing.assert_allclose(at.filter(pl.col("h") == 0)["predicted_boolean_probability"].to_numpy(), prevalence)
    assert not np.allclose(at.filter(pl.col("h") == 3)["predicted_boolean_probability"].to_numpy(), prevalence)


@pytest.mark.parametrize(
    "settings, bad",
    [(cfg.ProbeSettings, "train_prevalence"), (cfg.ProbePredictSettings, "drop"), (cfg.FinetunePredictSettings, "drop")],
)
def test_each_step_offers_only_its_own_unreachable_handling(settings, bad):
    with pytest.raises(ValueError, match="unreachable_key_policy"):
        settings(unreachable_key_policy=bad).validate()
