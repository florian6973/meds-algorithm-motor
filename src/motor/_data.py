# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/data.py
# (originally written for the MOTOR-FT port).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Licensed under this package's MIT license.
"""MEDS, label and artifact input/output. Deliberately free of femr, torch and meds_reader.

Everything here runs anywhere, so the contract tests, the SLURM dry run and prediction assembly do
not depend on a stack that only installs on x86_64.
"""

from __future__ import annotations

import datetime
import hashlib
import inspect
import json
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

LABEL_KEY_COLUMNS = ("subject_id", "prediction_time")
LABEL_VALUE_COLUMN = "boolean_value"


def _pl():
    import polars as pl

    return pl


def meds_data_files(meds_dir: Path) -> list[Path]:
    return sorted((Path(meds_dir) / "data").rglob("*.parquet"))


def assert_meds_dataset(meds_dir: Path | str) -> Path:
    """Reject a non-MEDS input before doing expensive work, per SPEC section 4."""
    meds_dir = Path(meds_dir)
    missing = [
        str(candidate.relative_to(meds_dir))
        for candidate in (
            meds_dir / "metadata" / "subject_splits.parquet",
            meds_dir / "metadata" / "codes.parquet",
        )
        if not candidate.is_file()
    ]
    if not (meds_dir / "data").is_dir():
        missing.append("data")
    if missing:
        raise ValueError(f"{meds_dir} is not a usable MEDS dataset; missing {missing}")
    if not meds_data_files(meds_dir):
        raise ValueError(f"{meds_dir}/data contains no parquet shards")
    return meds_dir


def with_optional_value_columns(meds_dir: Path | str, scratch: Path) -> tuple[Path, dict[str, Any]]:
    """Return a MEDS directory meds_reader can convert: every shard carries ``numeric_value`` and ``text_value``,
    and no column is a ``Date``.

    MEDS makes both value columns optional; ORA reads both by attribute, and meds_reader exposes only the
    columns present. meds_reader 0.1.13 also aborts on ``date32`` columns (``Unsupported type date32[day]``),
    which MEDS allows as extra columns (MIMIC-IV's MEDS has one); they are cast to ``Datetime("us")``, the
    same instant at midnight. When no shard needs either change, ``meds_dir`` itself is returned and nothing is
    copied. Otherwise the dataset is copied to ``scratch`` with all-null value columns added (Float32 / String)
    and date columns cast.
    """
    import shutil

    pl = _pl()
    meds_dir = Path(meds_dir)
    wanted = {"numeric_value": pl.Float32, "text_value": pl.String}
    files = meds_data_files(meds_dir)
    schemas = {str(path.relative_to(meds_dir)): pl.read_parquet_schema(path) for path in files}
    missing = {name: sorted(set(wanted) - set(schema)) for name, schema in schemas.items()}
    missing = {name: columns for name, columns in missing.items() if columns}
    dates = {name: sorted(c for c, dtype in schema.items() if dtype == pl.Date) for name, schema in schemas.items()}
    dates = {name: columns for name, columns in dates.items() if columns}
    if not missing and not dates:
        return meds_dir, {"copied": False, "added_null_columns": {}, "date_columns_cast": {}}
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(meds_dir / "metadata", scratch / "metadata")
    for path in files:
        target = scratch / path.relative_to(meds_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame = pl.read_parquet(path)
        frame = frame.with_columns(
            pl.lit(None, dtype=dtype).alias(column) for column, dtype in wanted.items() if column not in frame.columns
        )
        frame = frame.with_columns(
            pl.col(column).cast(pl.Datetime("us")) for column, dtype in frame.schema.items() if dtype == pl.Date
        )
        frame.write_parquet(target)
    return scratch, {"copied": True, "added_null_columns": missing, "date_columns_cast": dates}


MISSING_BIRTH_MODES = ("exclude", "synthesize_if_absent")
BIRTH_CODE = "MEDS_BIRTH"


def with_synthetic_births(meds_dir: Path | str, scratch: Path, mode: str) -> tuple[Path, dict[str, Any]]:
    """Return a MEDS directory in which ORA can read a birth date for every subject (``preprocess.missing_birth``).

    ORA raises for a subject without a ``MEDS_BIRTH`` event, so such subjects are left out of pretraining and get
    no representation. ``exclude`` keeps that behaviour and returns ``meds_dir``. ``synthesize_if_absent`` does too
    when the dataset has at least one birth event; when it has none (ALOTT), the dataset is copied to ``scratch``
    with one ``MEDS_BIRTH`` row per subject, in that subject's shard, at midnight the day before its first timed
    event. Everything MOTOR derives from age then measures time since the subject's first record. The day before,
    not the first event itself: ORA's batch processor folds every event dated on or before the birth date into one
    static first step, and MOTOR's task skips events dated on the birth date. Subjects with only untimed rows get
    no birth (ORA still leaves them out). Every original row is kept unchanged; only the new rows are added.
    """
    import shutil

    if mode not in MISSING_BIRTH_MODES:
        raise ValueError(f"missing_birth must be one of {MISSING_BIRTH_MODES}, got {mode!r}")
    meds_dir = Path(meds_dir)
    if mode == "exclude":
        return meds_dir, {"mode": mode, "dataset_has_birth": None, "synthetic_births": 0}
    pl = _pl()
    files = meds_data_files(meds_dir)
    has_birth = (
        pl.scan_parquet(files).filter(pl.col("code") == BIRTH_CODE).select(pl.len()).collect().item() > 0
    )
    if has_birth:
        return meds_dir, {"mode": mode, "dataset_has_birth": True, "synthetic_births": 0}
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(meds_dir / "metadata", scratch / "metadata")
    added = 0
    for path in files:
        target = scratch / path.relative_to(meds_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame = pl.read_parquet(path)
        births = (
            frame.filter(pl.col("time").is_not_null())
            .group_by("subject_id")
            .agg(pl.col("time").min())
            .select(
                pl.col("subject_id"),
                (pl.col("time").dt.truncate("1d") - pl.duration(days=1)).cast(frame.schema["time"]).alias("time"),
                pl.lit(BIRTH_CODE, dtype=frame.schema["code"]).alias("code"),
            )
        )
        births = births.with_columns(
            pl.lit(None, dtype=dtype).alias(column)
            for column, dtype in frame.schema.items()
            if column not in births.columns
        ).select(frame.columns)
        added += births.height
        # Each birth goes after its subject's untimed rows (meds_reader requires those first: "Should only get null
        # times at the start of a subject") and before its timed rows, all of which are later. A stable sort on
        # (subject_id, rank) keeps the original rows' order.
        rank = "__motor_birth_rank"
        frame = frame.with_columns(pl.when(pl.col("time").is_null()).then(0).otherwise(2).cast(pl.Int8).alias(rank))
        births = births.with_columns(pl.lit(1, dtype=pl.Int8).alias(rank))
        (
            pl.concat([births, frame])
            .sort("subject_id", rank, maintain_order=True)
            .drop(rank)
            .write_parquet(target)
        )
    return scratch, {"mode": mode, "dataset_has_birth": False, "synthetic_births": added}


def meds_event_count(meds_dir: Path | str) -> int:
    """Sum parquet footer row counts.

    Two MEDS extracts of MIMIC-IV in this project have content-identical split maps and differ only
    in payload, so population, shard count and split assignment cannot tell them apart. The footer
    sum can, and it costs one metadata read per shard rather than a scan.
    """
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(path).metadata.num_rows for path in meds_data_files(Path(meds_dir)))


def read_subject_splits(meds_dir: Path | str) -> dict[str, list[int]]:
    """Map each MEDS split name to its subject ids."""
    pl = _pl()
    frame = pl.read_parquet(Path(meds_dir) / "metadata" / "subject_splits.parquet")
    splits: dict[str, list[int]] = {}
    for row in frame.select("split", "subject_id").iter_rows():
        splits.setdefault(str(row[0]), []).append(int(row[1]))
    return {name: sorted(ids) for name, ids in splits.items()}


def code_metadata_summary(code_metadata_path: Path | str) -> dict[str, Any]:
    """What running a flat ontology discards, measured on the dataset actually being used.

    Recorded even though this port runs flat: the operator closed the ontology question by decision,
    and the number that would reopen it belongs in the artifact rather than in a comment thread.
    """
    pl = _pl()
    frame = pl.read_parquet(Path(code_metadata_path))
    total = frame.height
    if "parent_codes" not in frame.columns:
        return {"codes": total, "with_parent_codes": 0, "parent_code_coverage": 0.0}
    with_parent = frame.filter(
        pl.col("parent_codes").is_not_null() & (pl.col("parent_codes").list.len() > 0)
    ).height
    return {
        "codes": total,
        "with_parent_codes": with_parent,
        "parent_code_coverage": round(with_parent / total, 6) if total else 0.0,
    }


def distinct_codes(meds_dir: Path | str) -> int:
    """Distinct codes across every shard, all splits.

    Separate from the coverage block's count, which is deliberately restricted to the pretraining
    split because that is where the vocabulary is fitted. ``metadata/codes.parquet`` describes the
    whole dataset, so only a whole-dataset count is comparable with it.
    """
    pl = _pl()
    query = pl.scan_parquet([str(path) for path in meds_data_files(meds_dir)]).select("code").unique()
    try:
        return int(query.collect(engine="streaming").height)
    except TypeError:  # polars before the engine= keyword
        return int(query.collect(streaming=True).height)


def select_label_files(labels_dir: Path | str, splits: Sequence[str] | None) -> list[Path]:
    """Select label shards for ``splits`` using the same rule the conformance test uses.

    ``tests/integration.assert_prediction_keys`` matches a split against the file stem or any path
    part and falls back to every file when nothing matches. ``predict`` must resolve the requested
    index identically or the two would disagree about what was asked for, which is precisely the
    class of mismatch the test exists to catch.
    """
    labels_dir = Path(labels_dir)
    files = sorted(labels_dir.rglob("*.parquet"))
    if not files:
        raise ValueError(f"{labels_dir} contains no parquet label shards")
    if not splits:
        return files
    selected = set(splits)
    matching = [
        path
        for path in files
        if path.stem in selected or any(part in selected for part in path.relative_to(labels_dir).parts)
    ]
    return matching or files


def read_labels(labels_dir: Path | str, splits: Sequence[str] | None = None, *, with_values: bool = True):
    """Read a label index. ``with_values=False`` returns keys only, so prediction cannot see truth."""
    pl = _pl()
    files = select_label_files(labels_dir, splits)
    columns = list(LABEL_KEY_COLUMNS) + ([LABEL_VALUE_COLUMN] if with_values else [])
    frames = []
    for path in files:
        schema = pl.read_parquet_schema(path)
        available = [column for column in columns if column in schema]
        if not all(column in schema for column in LABEL_KEY_COLUMNS):
            continue
        frames.append(pl.read_parquet(path, columns=available))
    if not frames:
        raise ValueError(f"no label shard under {labels_dir} has columns {LABEL_KEY_COLUMNS}")
    frame = pl.concat(frames, how="diagonal_relaxed")
    frame = frame.with_columns(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("prediction_time").cast(pl.Datetime("us")),
    )
    if with_values and LABEL_VALUE_COLUMN in frame.columns:
        frame = frame.with_columns(pl.col(LABEL_VALUE_COLUMN).cast(pl.Boolean))
    return frame.unique(subset=list(LABEL_KEY_COLUMNS), keep="first").sort(list(LABEL_KEY_COLUMNS))


def write_representations(directory: Path, subject_ids, feature_times, features) -> dict[str, Any]:
    """Store representations as one ``.npy`` matrix plus a key index.

    A parquet list column would round-trip the matrix through Python objects; a plain array is
    memory-mappable and keeps the key index inspectable on its own.
    """
    import numpy as np

    pl = _pl()
    directory.mkdir(parents=True, exist_ok=True)
    features = np.ascontiguousarray(np.asarray(features, dtype=np.float32))
    np.save(directory / "features.npy", features, allow_pickle=False)
    index = pl.DataFrame(
        {
            "subject_id": np.asarray(subject_ids).astype("int64"),
            "feature_time": np.asarray(feature_times).astype("datetime64[us]"),
            "row": np.arange(features.shape[0], dtype="int64"),
        }
    )
    index.write_parquet(directory / "index.parquet")
    return {"rows": int(features.shape[0]), "feature_dim": int(features.shape[1])}


def read_representations(directory: Path | str):
    import numpy as np

    pl = _pl()
    directory = Path(directory)
    features = np.load(directory / "features.npy", mmap_mode="r")
    index = pl.read_parquet(directory / "index.parquet")
    return index, features


def join_labels_to_representations(index, features, labels):
    """Attach the last representation at or before each label's prediction time.

    Same selection rule as ``femr.featurizers.join_labels`` -- for each label, the latest feature of
    that subject whose feature time does not exceed the prediction time. femr asserts when no such
    feature exists; here the label is reported as uncovered instead, because the contract requires a
    row for every requested key and an assertion in the last stage of a multi-hour run is the worst
    possible place to discover that a handful of subjects have no usable history.
    """
    import numpy as np

    pl = _pl()
    ordered = index.sort(["subject_id", "feature_time"])
    options = {}
    if "check_sortedness" in inspect.signature(pl.DataFrame.join_asof).parameters:
        options["check_sortedness"] = False
    joined = labels.sort(["subject_id", "prediction_time"]).join_asof(
        ordered,
        left_on="prediction_time",
        right_on="feature_time",
        by="subject_id",
        strategy="backward",
        **options,
    )
    covered = joined.filter(pl.col("row").is_not_null())
    uncovered = joined.filter(pl.col("row").is_null()).select(
        [column for column in labels.columns if column in joined.columns]
    )
    rows = covered["row"].to_numpy().astype("int64")
    matrix = np.asarray(features[rows, :]) if rows.size else np.zeros((0, features.shape[1]), dtype="float32")
    return covered, matrix, uncovered


def write_predictions(directory: Path, frame) -> dict[str, Any]:
    """Write MEDS-evaluation-conforming predictions."""
    pl = _pl()
    frame = frame.select(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("prediction_time").cast(pl.Datetime("us")),
        pl.col("boolean_value").cast(pl.Boolean),
        pl.col("predicted_boolean_value").cast(pl.Boolean),
        pl.col("predicted_boolean_probability").cast(pl.Float32),
    ).sort(["subject_id", "prediction_time"])
    directory.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(directory / "predictions.parquet")
    return {"rows": frame.height}


def nearest_existing(path: Path | str) -> Path:
    """The closest existing ancestor of ``path``, for querying a filesystem before writing to it."""
    path = Path(path).resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def filesystem_usage(path: Path | str) -> dict[str, Any]:
    import shutil

    anchor = nearest_existing(path)
    usage = shutil.disk_usage(anchor)
    return {
        "measured_at": str(anchor),
        "total_bytes": int(usage.total),
        "free_bytes": int(usage.free),
        "used_bytes": int(usage.used),
    }


def require_free_space(destination: Path | str, required_bytes: int) -> dict[str, Any]:
    """Refuse to start when the destination filesystem is too full. Returns what it measured.

    A full volume does not announce itself: the stage fails somewhere downstream, as an obscure
    model error rather than as ENOSPC, hours after the disk was already gone. ``required_bytes = 0``
    records the measurement without enforcing a floor.
    """
    usage = filesystem_usage(destination)
    if required_bytes and usage["free_bytes"] < required_bytes:
        raise RuntimeError(
            f"{usage['measured_at']} has {usage['free_bytes']:,} bytes free, below the required "
            f"{required_bytes:,}. Refusing to start rather than failing later as something else."
        )
    return usage


class FreeSpaceSampler:
    """Track the *minimum* free space on a filesystem while a command runs.

    The number that decides whether a volume can hold a job is the transient peak, not the finished
    size, and it can exist for only a few minutes. A sampler slower than the event under-reports it:
    on this project's cluster a two-minute sampler recorded 394 GB against an independently measured
    418 GB peak, a 6% under-report of exactly the wrong quantity. Ten seconds is the default here for
    that reason; it costs one ``statvfs`` per tick.
    """

    def __init__(self, path: Path | str, interval_seconds: float = 10.0) -> None:
        self.path = Path(path)
        self.interval_seconds = interval_seconds
        self.start = filesystem_usage(self.path)
        self.min_free_bytes: int = self.start["free_bytes"]
        self.samples = 1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="motor-ft-disk-sampler", daemon=True)

    def start_sampling(self) -> None:
        self._thread.start()

    def _sample(self) -> None:
        try:
            free = filesystem_usage(self.path)["free_bytes"]
        except OSError:
            return
        self.samples += 1
        self.min_free_bytes = min(self.min_free_bytes, free)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def report(self) -> dict[str, Any]:
        self._sample()
        self._stop.set()
        self._thread.join(timeout=max(1.0, self.interval_seconds))
        end = filesystem_usage(self.path)
        return {
            "path": str(self.path),
            "filesystem": self.start["measured_at"],
            "total_bytes": self.start["total_bytes"],
            "free_bytes_at_start": self.start["free_bytes"],
            "free_bytes_at_end": end["free_bytes"],
            "min_free_bytes": self.min_free_bytes,
            "peak_extra_bytes_used": self.start["free_bytes"] - self.min_free_bytes,
            "final_extra_bytes_used": self.start["free_bytes"] - end["free_bytes"],
            "sampling_interval_seconds": self.interval_seconds,
            "samples": self.samples,
        }


#: The Unix epoch, for label times. polars' ``Datetime("us")`` casts to microseconds since it, and
#: the finetune's task has to produce the same integer for the same instant or predictions cannot be
#: keyed back to the labels they were made for.
EPOCH = datetime.datetime(1970, 1, 1)


def epoch_microseconds(when: datetime.datetime) -> int:
    """Exact microseconds since the epoch, computed in integers.

    **Microseconds, not nanoseconds.** An int64 of nanoseconds since 1970 ends in April 2262, and
    date-shifted datasets go past it (MC-MED's prediction times reach the 2300s), where packing the
    batch into ``np.int64`` raised ``OverflowError``. Microseconds reach about 294,000 years either
    side, and are the resolution of a Python ``datetime`` and of MEDS times, so nothing is lost.

    **A correction to the source.** ``finetune_script/task_local.py`` writes
    ``int((pt - epoch).total_seconds() * 1_000_000_000)``. ``total_seconds()`` is a float, and a
    2020s instant in nanoseconds (the source's unit) is around 1.7e18 -- past float64's 2^53 of
    integer precision, where representable values are 256 ns apart. Measured over 200,000 random microsecond-resolution
    timestamps in a five-year window: **193,590 of 200,000 come out wrong, by up to 240 ns.**

    The source tolerates that because it re-matches predictions to the cohort with an as-of join on
    ``<=``, where a sub-microsecond shift usually lands on the same row anyway. This port keys
    predictions on the label's own prediction time and joins on equality, where a shifted key matches
    nothing -- so every key would come back uncovered and ``predict`` would refuse the whole run.

    Lives here rather than beside the task because ``motor_ft.ora_task`` imports ora at module
    scope and cannot be loaded on this project's development host, and a conversion nobody can test
    is exactly the kind of thing that carries a 240 ns error for a month.
    """
    delta = when - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def directory_digest(directory: Path | str, names: Iterable[str]) -> str:
    """Digest specific files inside a directory, order-independently.

    Used to assert train/predict tokeniser identity. femr tests ``use_ntp: bool = False`` as
    ``if use_ntp == "yes"`` [read, embedding.py], so that branch is dead and feature extraction can
    silently load a different dictionary than training did. A digest is the only check that notices,
    because both dictionaries load without error and both produce plausible features.
    """
    directory = Path(directory)
    digest = hashlib.sha256()
    found = []
    for name in sorted(names):
        path = directory / name
        if not path.is_file():
            continue
        digest.update(name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode())
        found.append(name)
    if not found:
        raise FileNotFoundError(f"none of {sorted(names)} is present in {directory}")
    return "sha256:" + digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


def directory_bytes(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        for item in Path(path).rglob("*"):
            if item.is_file():
                total += item.stat().st_size
    return total
