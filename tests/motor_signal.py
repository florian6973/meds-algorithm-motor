# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e tests/motor_signal.py.
# Changes: labels written as one parquet per split under task_labels/ (meds-algorithm layout). MIT.
"""A MOTOR-shaped variant of ``tests.signal``.

meds-algorithm's ``conformance.signal.build_signal_dataset`` cannot exercise this model, for two reasons read out of the
fork rather than guessed:

* ``ora.pat_utils.get_subject_birthdate`` raises unless the subject has a ``MEDS_BIRTH`` event, and
  the shipped fixture has none.
* ``ora.models.tasks.motor._prefit_motor_map`` skips every event whose date equals the next event's
  date or the subject's birth date. The shipped fixture spaces events one hour apart on a single
  day, so every event would be skipped and ``MOTOR_Task.fit_pretraining_task_info`` would return no
  tasks.

This keeps the property that matters -- one code alone determines the label, while history length
and the signal's position are randomised independently of it -- and adds a birth event and daily
spacing so MOTOR's own machinery has something to fit.

Every event is valueless (``numeric_value`` and ``text_value`` are null), which is deliberate:
``MOTOR_SurvivalCalculator`` skips any event carrying either before it can become a survival
outcome, so a fixture with values would produce no MOTOR task set at all. ``SIGNAL`` and ``BG`` are
also outside ``('LAB', 'MEDICATION', 'INFUSION_START', 'INFUSION_END')`` -- immaterial at the pinned
commit, where that filter is commented out, but it keeps the fixture usable against a build that
restores it.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

BIRTH_CODE = "MEDS_BIRTH"
SIGNAL_CODE = "SIGNAL//POS"
BACKGROUND_CODES = [f"BG//{index}" for index in range(8)]
TASK_NAME = "signal_task"


def build_motor_signal_dataset(
    root: Path,
    *,
    n_train: int = 220,
    n_tuning: int = 40,
    n_held_out: int = 60,
    events_per_subject: tuple[int, int] = (14, 22),
    day_gap: tuple[int, int] = (1, 9),
    seed: int = 0,
    shuffle_labels: bool = False,
    signal_code: str = SIGNAL_CODE,
    background_codes: list[str] | None = None,
) -> tuple[Path, Path]:
    """Write a MEDS dataset and a binary task. Returns ``(meds_dir, labels_dir)``."""
    import polars as pl

    root = Path(root)
    meds_dir = root / "meds"
    labels_dir = root / "task_labels"
    rng = random.Random(seed)
    background = list(background_codes or BACKGROUND_CODES)

    subject_splits: list[dict] = []
    subject_id = 1
    epoch = datetime(1990, 1, 1)

    for split, size in (("train", n_train), ("tuning", n_tuning), ("held_out", n_held_out)):
        events: list[dict] = []
        labels: list[dict] = []
        for _ in range(size):
            positive = rng.random() < 0.5
            birth = epoch + timedelta(days=rng.randrange(3650))
            first_event = birth + timedelta(days=365 * rng.randint(20, 70))
            length = rng.randint(*events_per_subject)
            sequence = [rng.choice(background) for _ in range(length)]
            # The marker replaces a background code rather than being appended, so positive and
            # negative subjects have identical history lengths.
            position = rng.randrange(length)
            sequence[position] = signal_code if positive else rng.choice(background)

            events.append(
                {
                    "subject_id": subject_id,
                    "time": birth,
                    "code": BIRTH_CODE,
                    "numeric_value": None,
                    "text_value": None,
                }
            )
            # Irregular gaps, not one event per day. femr fits time statistics over inter-event
            # deltas and then divides by their standard deviation unguarded
            # (hierarchical_tokenizer.get_time_data), so a perfectly regular fixture makes every
            # delta identical, the fitted std exactly 0, and preprocess_data raise ZeroDivisionError.
            # Gaps stay >= 1 day because _prefit_motor_map skips events sharing a date with the next
            # one, and are drawn independently of the label so they leak nothing.
            offsets, day = [], 0
            for _ in sequence:
                offsets.append(day)
                day += rng.randint(*day_gap)
            for offset, code in zip(offsets, sequence):
                events.append(
                    {
                        "subject_id": subject_id,
                        "time": first_event + timedelta(days=offset),
                        "code": code,
                        "numeric_value": None,
                        "text_value": None,
                    }
                )
            labels.append(
                {
                    "subject_id": subject_id,
                    "prediction_time": first_event + timedelta(days=offsets[-1] + 1),
                    "boolean_value": positive,
                }
            )
            subject_splits.append({"subject_id": subject_id, "split": split})
            subject_id += 1

        data_dir = meds_dir / "data" / split
        data_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(events).with_columns(
            pl.col("subject_id").cast(pl.Int64),
            pl.col("time").cast(pl.Datetime("us")),
            pl.col("code").cast(pl.String),
            pl.col("numeric_value").cast(pl.Float32),
            # MOTOR_SurvivalCalculator reads event.text_value directly, where upstream femr 0.2.4
            # used getattr(..., None). meds_reader exposes only the properties the converter found,
            # so a MEDS dataset without this column makes MOTOR's prefit raise AttributeError --
            # inside a worker, where it becomes a deadlock. MEDS treats text_value as optional; this
            # library does not. Real MIMIC-IV carries it (verified on the MEDS-DEV demo), so a
            # fixture without it was less MEDS-like than the data it stands in for.
            pl.col("text_value").cast(pl.String),
        ).sort(["subject_id", "time"]).write_parquet(data_dir / "0.parquet")

        label_frame = pl.DataFrame(labels).with_columns(
            pl.col("subject_id").cast(pl.Int64),
            pl.col("prediction_time").cast(pl.Datetime("us")),
            pl.col("boolean_value").cast(pl.Boolean),
        )
        if shuffle_labels:
            label_frame = label_frame.with_columns(
                pl.col("boolean_value").shuffle(seed=seed + 1).alias("boolean_value")
            )
        label_frame.write_parquet(labels_dir / f"{split}.parquet")

    metadata = meds_dir / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    all_codes = [BIRTH_CODE, *background, signal_code]
    pl.DataFrame(
        {
            "code": all_codes,
            "description": list(all_codes),
            "parent_codes": [[] for _ in all_codes],
        }
    ).with_columns(
        pl.col("code").cast(pl.String),
        pl.col("description").cast(pl.String),
        pl.col("parent_codes").cast(pl.List(pl.String)),
    ).write_parquet(metadata / "codes.parquet")
    pl.DataFrame(subject_splits).with_columns(
        pl.col("subject_id").cast(pl.Int64), pl.col("split").cast(pl.String)
    ).write_parquet(metadata / "subject_splits.parquet")
    (metadata / "dataset.json").write_text(
        json.dumps(
            {
                "dataset_name": "motor_signal",
                "dataset_version": "1",
                "etl_name": "tests.motor_signal",
                "etl_version": "1",
                "meds_version": "0.3.3",
            }
        )
    )
    return meds_dir, labels_dir
