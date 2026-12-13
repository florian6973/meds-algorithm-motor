"""MEDS allows extra columns; meds_reader 0.1.13 aborts on a ``date32`` one.

MIMIC-IV's MEDS carries a ``date32[day]`` column, and ``meds_reader_convert`` died on it with
``std::runtime_error: Unsupported type date32[day]`` (exit -6) twelve seconds into ``preprocess_data``.
``with_optional_value_columns`` casts such columns to ``Datetime("us")`` in its scratch copy.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import polars as pl

from motor._backend import meds_reader_convert_executable
from motor._data import with_optional_value_columns


def _meds(root: Path, *, date_column: bool) -> Path:
    (root / "data" / "train").mkdir(parents=True)
    (root / "metadata").mkdir(parents=True)
    frame = pl.DataFrame(
        {
            "subject_id": [1, 1, 2],
            "time": [dt.datetime(2100, 1, 1), dt.datetime(2100, 1, 2, 6), dt.datetime(2101, 3, 4)],
            "code": ["MEDS_BIRTH", "A", "MEDS_BIRTH"],
            "numeric_value": [None, 1.0, None],
            "text_value": [None, None, None],
        },
        schema_overrides={"numeric_value": pl.Float32, "text_value": pl.String, "time": pl.Datetime("us")},
    )
    if date_column:
        frame = frame.with_columns(pl.Series("chartdate", [dt.date(2100, 1, 1), dt.date(2100, 1, 2), None]))
    frame.write_parquet(root / "data" / "train" / "0.parquet")
    pl.DataFrame({"subject_id": [1, 2], "split": ["train", "train"]}).write_parquet(
        root / "metadata" / "subject_splits.parquet"
    )
    pl.DataFrame(
        {"code": ["A"], "description": [None], "parent_codes": [None]},
        schema={"code": pl.String, "description": pl.String, "parent_codes": pl.List(pl.String)},
    ).write_parquet(root / "metadata" / "codes.parquet")
    (root / "metadata" / "dataset.json").write_text(
        json.dumps({"dataset_name": "t", "dataset_version": "1", "meds_version": "0.3.3"})
    )
    return root


def _convert(meds_dir: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [meds_reader_convert_executable(), str(meds_dir), str(out), "--num_threads", "1"],
        capture_output=True,
        text=True,
    )


def test_a_dataset_without_date_columns_is_used_in_place(tmp_path):
    meds = _meds(tmp_path / "meds", date_column=False)
    used, note = with_optional_value_columns(meds, tmp_path / "scratch")
    assert used == meds
    assert note == {"copied": False, "added_null_columns": {}, "date_columns_cast": {}}


def test_date_columns_are_cast_so_meds_reader_converts(tmp_path):
    meds = _meds(tmp_path / "meds", date_column=True)
    # The defect, so this test notices if meds_reader starts accepting dates.
    assert _convert(meds, tmp_path / "raw.db").returncode != 0

    used, note = with_optional_value_columns(meds, tmp_path / "scratch")
    assert used == tmp_path / "scratch"
    assert note["date_columns_cast"] == {"data/train/0.parquet": ["chartdate"]}
    cast = pl.read_parquet(used / "data" / "train" / "0.parquet")
    assert cast.schema["chartdate"] == pl.Datetime("us")
    assert cast["chartdate"].to_list() == [dt.datetime(2100, 1, 1), dt.datetime(2100, 1, 2), None]
    assert cast.drop("chartdate").equals(pl.read_parquet(meds / "data" / "train" / "0.parquet").drop("chartdate"))

    result = _convert(used, tmp_path / "cast.db")
    assert result.returncode == 0, result.stderr[-2000:]
