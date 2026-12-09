"""meds_reader worker failures fail the step (no hang), and subjects without a birth event are left out, not fatal.

On Zigong, a few subjects have no MEDS_BIRTH event. ORA's get_subject_birthdate raised in a meds_reader worker, the
worker died, and the parent waited on its result queue forever: preprocess_data hung for 17 h 45.
"""

import dataclasses
import json
import signal
from contextlib import contextmanager
from pathlib import Path

import polars as pl
import pytest

from motor import _backend as backend
from motor import _workers
from motor.__main__ import PRESETS
from motor.config import MOTORConfig

from .e2e import build_fixture, run_e2e


@contextmanager
def deadline(seconds: int):
    """Fail instead of hanging the suite if the guard does not work."""

    def _expired(*_):
        raise TimeoutError(f"no result within {seconds}s: a worker failure hung the parent")

    previous = signal.signal(signal.SIGALRM, _expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _drop_birth(meds_dir: Path, subject_ids: set[int]) -> None:
    for shard in sorted((meds_dir / "data").rglob("*.parquet")):
        frame = pl.read_parquet(shard)
        frame.filter(~((pl.col("code") == "MEDS_BIRTH") & pl.col("subject_id").is_in(list(subject_ids)))).write_parquet(shard)


def _split_ids(meds_dir: Path) -> dict[str, list[int]]:
    splits = pl.read_parquet(meds_dir / "metadata" / "subject_splits.parquet")
    return {name: sorted(splits.filter(pl.col("split") == name)["subject_id"].to_list()) for name in ("train", "held_out")}


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    root = tmp_path_factory.mktemp("workers")
    meds, _, _ = build_fixture(root / "fixture", n_train=30, n_tuning=6, n_held_out=10)
    ids = _split_ids(meds)
    dropped = {ids["train"][0], ids["held_out"][0]}
    _drop_birth(meds, dropped)
    destination = root / "reader"
    backend.convert_meds_reader(meds, destination, 2, 600)
    return destination, dropped


def _raises(subjects):
    for _ in subjects:
        raise ValueError("secret event data")


def test_worker_exception_fails_the_map_instead_of_hanging(reader):
    path, _ = reader
    with deadline(120), backend.subject_database(path, 2) as database:
        with pytest.raises(RuntimeError) as caught:
            list(database.map(_raises))
    text = str(caught.value)
    assert "ValueError in a meds_reader worker" in text and "_raises" in text
    assert "secret event data" not in text  # messages can carry events: withheld


def test_subjects_with_birth(reader):
    path, dropped = reader
    with deadline(120), backend.subject_database(path, 2) as database:
        present = {int(s) for s in database}
        with_birth = _workers.subjects_with_birth(database)
        assert with_birth == present - dropped
        filtered, left_out = backend.labelled_subjects(
            database, [{"subject_id": s} for s in sorted(dropped) + sorted(with_birth)[:3]]
        )
        assert left_out == 2 and {int(s) for s in filtered} == set(sorted(with_birth)[:3])


def test_probe_pipeline_runs_with_subjects_without_birth(tmp_path):
    meds, labels, _ = build_fixture(tmp_path / "fixture")
    ids = _split_ids(meds)
    _drop_birth(meds, {ids["train"][0], ids["held_out"][0]})
    demo = MOTORConfig.from_file(PRESETS / "demo_True.yaml")
    config = dataclasses.replace(demo, preprocess=dataclasses.replace(demo.preprocess, num_threads=2))
    with deadline(1500):
        result = run_e2e(
            tmp_path / "run", profile="probe", config=config,
            external_meds_dir=meds, external_labels_dir=labels,
        )
    summary = json.loads((Path(result.artifacts["preprocess_data"]) / "summary.json").read_text())
    splits = json.dumps(summary)
    assert '"pretrain_subjects_without_birth_left_out": 1' in splits
    assert '"held_out_subjects_without_birth": 1' in splits
    predictions = pl.read_parquet(Path(result.artifacts["predict_probe"]) / "predictions.parquet")
    truth = pl.read_parquet(Path(labels) / "held_out.parquet")
    assert predictions.join(truth, on=["subject_id", "prediction_time"]).height == truth.height
