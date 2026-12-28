"""``preprocess.missing_birth``: what MOTOR does with a dataset whose subjects have no ``MEDS_BIRTH`` event.

ORA reads every subject's birth date (``pat_utils.get_subject_birthdate``) and raises without one, so
subjects without a birth are left out of pretraining. ALOTT has no birth event at all: every subject was left
out and preprocessing stopped with "pretrain_splits=['train'] selected no subjects".

``synthesize_if_absent`` (the packaged presets) gives every subject a ``MEDS_BIRTH`` at midnight the day before
its first timed event, but only when the dataset has no birth event at all: a dataset with births, even with a
few subjects missing one (Zigong), is used unchanged. The day before, not the first event itself, because ORA's
batch processor folds every event dated on or before the birth date into one static first step, and MOTOR's task
skips events dated on the birth date.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from motor._data import with_synthetic_births
from motor.config import PreprocessSettings

T = dt.datetime
SCHEMA = {
    "subject_id": pl.Int64,
    "time": pl.Datetime("us"),
    "code": pl.String,
    "numeric_value": pl.Float32,
    "text_value": pl.String,
}


def _write(root: Path, shard: str, rows: list[tuple]) -> None:
    path = root / "data" / shard
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=SCHEMA, orient="row").write_parquet(path)


def _meds(root: Path, rows_by_shard: dict[str, list[tuple]]) -> Path:
    for shard, rows in rows_by_shard.items():
        _write(root, shard, rows)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"subject_id": [1], "split": ["train"]}).write_parquet(root / "metadata" / "subject_splits.parquet")
    return root


NO_BIRTHS = {
    "train/0.parquet": [
        (1, None, "SEX//F", None, None),  # static row: no time, must not set the first event
        (1, T(2100, 3, 5, 14, 30), "A", 1.0, None),
        (1, T(2100, 3, 5, 9, 0), "B", None, None),  # earliest timed event, written second
        (2, T(2101, 1, 1, 0, 0), "A", None, None),
    ],
    "held_out/0.parquet": [(3, T(2102, 7, 8, 23, 59), "C", None, "x")],
}


def test_without_any_birth_every_subject_gets_one_the_day_before_its_first_event(tmp_path):
    meds = _meds(tmp_path / "meds", NO_BIRTHS)
    used, note = with_synthetic_births(meds, tmp_path / "scratch", "synthesize_if_absent")
    assert used == tmp_path / "scratch"
    assert note == {"mode": "synthesize_if_absent", "dataset_has_birth": False, "synthetic_births": 3}
    births = (
        pl.concat([pl.read_parquet(f) for f in sorted((used / "data").rglob("*.parquet"))])
        .filter(pl.col("code") == "MEDS_BIRTH")
        .sort("subject_id")
    )
    assert births.select("subject_id", "time").rows() == [
        (1, T(2100, 3, 4)),
        (2, T(2100, 12, 31)),
        (3, T(2102, 7, 7)),
    ]
    assert births["numeric_value"].null_count() == 3 and births["text_value"].null_count() == 3
    # Each birth stays in its subject's shard; every original row is kept, unchanged.
    for shard in NO_BIRTHS:
        original = pl.read_parquet(meds / "data" / shard)
        written = pl.read_parquet(used / "data" / shard)
        assert written.schema == original.schema
        assert written.filter(pl.col("code") != "MEDS_BIRTH").equals(original)
    assert (used / "metadata" / "subject_splits.parquet").is_file()
    # The input is never modified.
    assert pl.read_parquet(meds / "data" / "train/0.parquet").filter(pl.col("code") == "MEDS_BIRTH").height == 0


def test_a_dataset_with_births_is_used_unchanged(tmp_path):
    # Subject 2 has no birth (as ~0.07% of Zigong's subjects): it stays left out, as before.
    meds = _meds(
        tmp_path / "meds",
        {"train/0.parquet": [(1, T(2050, 1, 1), "MEDS_BIRTH", None, None), (1, T(2100, 1, 1), "A", None, None),
                             (2, T(2100, 1, 1), "A", None, None)]},
    )
    used, note = with_synthetic_births(meds, tmp_path / "scratch", "synthesize_if_absent")
    assert used == meds
    assert note == {"mode": "synthesize_if_absent", "dataset_has_birth": True, "synthetic_births": 0}
    assert not (tmp_path / "scratch").exists()


def test_exclude_never_copies(tmp_path):
    meds = _meds(tmp_path / "meds", NO_BIRTHS)
    used, note = with_synthetic_births(meds, tmp_path / "scratch", "exclude")
    assert used == meds
    assert note == {"mode": "exclude", "dataset_has_birth": None, "synthetic_births": 0}


def test_each_birth_follows_its_subjects_untimed_rows(tmp_path):
    """meds_reader requires a subject's untimed rows first ("Should only get null times at the start of a
    subject"); 0.1.11 put the birth before them, and conversion aborted on ALOTT, whose subjects have static rows."""
    meds = _meds(tmp_path / "meds", NO_BIRTHS)
    used, _ = with_synthetic_births(meds, tmp_path / "scratch", "synthesize_if_absent")
    rows = pl.read_parquet(used / "data" / "train/0.parquet").select("subject_id", "time", "code").rows()
    assert rows == [
        (1, None, "SEX//F"),
        (1, T(2100, 3, 4), "MEDS_BIRTH"),
        (1, T(2100, 3, 5, 14, 30), "A"),
        (1, T(2100, 3, 5, 9, 0), "B"),
        (2, T(2100, 12, 31), "MEDS_BIRTH"),
        (2, T(2101, 1, 1, 0, 0), "A"),
    ]


def test_meds_reader_converts_the_dataset_with_synthetic_births(tmp_path):
    """The conversion step that failed on ALOTT, run on a dataset whose subjects have static rows."""
    import meds_reader

    from motor._backend import convert_meds_reader

    rows = {
        "train/0.parquet": [
            (1, None, "SEX//F", None, None),
            (1, T(2100, 3, 5, 9, 0), "B", None, None),
            (1, T(2100, 3, 5, 14, 30), "A", 1.0, None),
            (2, None, "SEX//M", None, None),
            (2, None, "ETHNICITY//X", None, None),
            (2, T(2101, 1, 1, 0, 0), "A", None, None),
        ],
        "held_out/0.parquet": [(3, T(2102, 7, 8, 23, 59), "C", None, "x")],
    }
    meds = _meds(tmp_path / "meds", rows)
    pl.DataFrame({"code": ["A", "B", "C"]}).write_parquet(meds / "metadata" / "codes.parquet")
    (meds / "metadata" / "dataset.json").write_text('{"dataset_name": "t", "dataset_version": "0"}')
    used, _ = with_synthetic_births(meds, tmp_path / "scratch", "synthesize_if_absent")
    convert_meds_reader(used, tmp_path / "reader", num_threads=1, timeout_seconds=300)
    database = meds_reader.SubjectDatabase(str(tmp_path / "reader"))
    births = {}
    for subject_id in database:
        events = list(database[subject_id].events)
        births[subject_id] = [event.time for event in events if event.code == "MEDS_BIRTH"]
    assert births == {1: [T(2100, 3, 4)], 2: [T(2100, 12, 31)], 3: [T(2102, 7, 7)]}


def test_a_subject_with_only_static_rows_gets_no_birth(tmp_path):
    meds = _meds(tmp_path / "meds", {"train/0.parquet": [(1, None, "SEX//F", None, None),
                                                          (2, T(2100, 1, 2), "A", None, None)]})
    used, note = with_synthetic_births(meds, tmp_path / "scratch", "synthesize_if_absent")
    assert note["synthetic_births"] == 1
    births = pl.read_parquet(used / "data" / "train/0.parquet").filter(pl.col("code") == "MEDS_BIRTH")
    assert births.select("subject_id", "time").rows() == [(2, T(2100, 1, 1))]


def test_the_setting_is_validated_and_the_presets_opt_in():
    assert PreprocessSettings().missing_birth == "exclude"
    with pytest.raises(ValueError, match="missing_birth"):
        PreprocessSettings(missing_birth="first_event").validate()
    import yaml

    presets = Path(__file__).resolve().parents[1] / "src" / "motor" / "presets"
    for preset in ("demo_True.yaml", "demo_False.yaml"):
        assert yaml.safe_load((presets / preset).read_text())["preprocess"]["missing_birth"] == "synthesize_if_absent"


def test_the_probe_pipeline_runs_on_a_dataset_without_any_birth(tmp_path):
    """ALOTT's shape: no MEDS_BIRTH at all. With ``exclude`` preprocessing has no subject to pretrain on; with the
    preset's ``synthesize_if_absent`` every step runs and every held-out key is predicted."""
    import dataclasses
    import json

    from motor.__main__ import PRESETS
    from motor.config import MOTORConfig

    from .e2e import build_fixture, run_e2e
    from .test_workers_unit import deadline

    meds, labels, _ = build_fixture(tmp_path / "fixture")
    # Every birth row goes, the split canaries' too (their subjects are not in subject_splits).
    for shard in sorted((Path(meds) / "data").rglob("*.parquet")):
        frame = pl.read_parquet(shard)
        frame.filter(pl.col("code") != "MEDS_BIRTH").write_parquet(shard)
    subjects = pl.concat(
        [pl.read_parquet(f, columns=["subject_id"]) for f in (Path(meds) / "data").rglob("*.parquet")]
    )["subject_id"].n_unique()
    demo = MOTORConfig.from_file(PRESETS / "demo_True.yaml")
    config = dataclasses.replace(demo, preprocess=dataclasses.replace(demo.preprocess, num_threads=2))

    excluded = dataclasses.replace(config, preprocess=dataclasses.replace(config.preprocess, missing_birth="exclude"))
    with pytest.raises(Exception, match="selected no subjects"), deadline(600):
        run_e2e(tmp_path / "excluded", profile="probe", config=excluded,
                external_meds_dir=meds, external_labels_dir=labels)

    with deadline(1500):
        result = run_e2e(tmp_path / "run", profile="probe", config=config,
                         external_meds_dir=meds, external_labels_dir=labels)
    summary = json.loads((Path(result.artifacts["preprocess_data"]) / "summary.json").read_text())
    births = summary["meds_reader"]["missing_birth"]
    assert births["dataset_has_birth"] is False and births["synthetic_births"] == subjects
    assert summary["splits"]["pretrain_subjects_without_birth_left_out"] == 0
    predictions = pl.read_parquet(Path(result.artifacts["predict_probe"]) / "predictions.parquet")
    truth = pl.read_parquet(Path(labels) / "held_out.parquet")
    assert predictions.join(truth, on=["subject_id", "prediction_time"]).height == truth.height
    # The input dataset is not modified.
    assert not any(pl.read_parquet(f).filter(pl.col("code") == "MEDS_BIRTH").height
                   for f in (Path(meds) / "data").rglob("*.parquet"))
