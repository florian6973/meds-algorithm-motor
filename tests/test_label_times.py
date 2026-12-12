# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e tests/test_label_times.py (imports rewritten to the motor package). MIT.
"""Label times must survive the round trip from polars to the task and back, exactly.

``predict`` keys every prediction on the ``prediction_time`` the finetune's task recorded for it, and
joins that against the requested evaluation index on **equality**. So the integer the task writes and
the integer polars produces for the same instant have to be the same integer. They are two different
computations of one quantity, which is precisely where a silent disagreement lives.

The source computes it as ``int((pt - epoch).total_seconds() * 1e9)``. That is wrong for most
realistic timestamps, and this file measures how wrong rather than asserting that it is.
"""

from __future__ import annotations

import datetime
import random

import polars as pl
import pytest

from motor._data import EPOCH, epoch_microseconds


def _source_expression(when: datetime.datetime) -> int:
    """``finetune_script/task_local.py``, verbatim."""
    return int((when - EPOCH).total_seconds() * 1_000_000_000)


def _polars_microseconds(when: datetime.datetime) -> int:
    """What ``predict`` computes for the requested key, through the label index."""
    frame = pl.DataFrame({"t": [when]}).with_columns(pl.col("t").cast(pl.Datetime("us")))
    return int(frame.with_columns(pl.col("t").cast(pl.Int64))["t"][0])


@pytest.mark.parametrize(
    "when",
    [
        datetime.datetime(1970, 1, 1),
        datetime.datetime(2020, 1, 1),
        datetime.datetime(2024, 3, 17, 13, 42, 51, 123456),
        datetime.datetime(2199, 12, 31, 23, 59, 59, 999999),
        datetime.datetime(2262, 4, 12),  # past the end of int64 nanoseconds
        datetime.datetime(2315, 6, 30, 12, 0, 0, 1),  # a date-shifted dataset (MC-MED)
        datetime.datetime(1900, 6, 15, 4, 5, 6, 7),  # before the epoch: a birth date
    ],
)
def test_the_task_and_polars_agree_exactly(when):
    assert epoch_microseconds(when) == _polars_microseconds(when)


def test_the_source_expression_disagrees_on_most_realistic_timestamps():
    """The defect, measured. If this ever stops failing, the correction can be dropped.

    A test that asserts our value is right proves nothing on its own -- it would pass against the
    float expression too on the handful of round numbers a hand-written fixture reaches for. This
    one shows the two expressions genuinely differ at the scale MIMIC-IV timestamps live at.
    """
    rng = random.Random(0)
    start = datetime.datetime(2020, 1, 1)
    mismatches = 0
    worst = 0
    total = 20_000
    for _ in range(total):
        when = start + datetime.timedelta(
            seconds=rng.randrange(200_000_000), microseconds=rng.randrange(1_000_000)
        )
        exact = epoch_microseconds(when)
        assert exact == _polars_microseconds(when)
        naive = _source_expression(when)
        if naive != exact * 1_000:
            mismatches += 1
            worst = max(worst, abs(naive - exact * 1_000))
    assert mismatches > total * 0.9, (
        f"only {mismatches} of {total} timestamps differ between the integer and float paths; the "
        "float path may have been fixed upstream, in which case this correction can go"
    )
    assert 0 < worst <= 512, f"worst disagreement {worst} ns is outside the expected float64 spacing"


def test_a_shifted_key_would_match_nothing():
    """Why the correction matters here and not in the source.

    The source re-matches with an as-of join on ``<=``, which absorbs a sub-microsecond shift. This
    port joins on equality, so a shift of even one microsecond turns a scored key into an uncovered
    one -- and ``predict``'s default policy refuses the run rather than quietly dropping it.
    """
    when = datetime.datetime(2024, 3, 17, 13, 42, 51, 123456)
    requested = pl.DataFrame({"subject_id": [1], "prediction_time_us": [_polars_microseconds(when)]})
    shifted = pl.DataFrame({"subject_id": [1], "prediction_time_us": [epoch_microseconds(when) + 1]})
    joined = requested.join(shifted, on=["subject_id", "prediction_time_us"], how="inner")
    assert joined.height == 0

    aligned = pl.DataFrame({"subject_id": [1], "prediction_time_us": [epoch_microseconds(when)]})
    assert requested.join(aligned, on=["subject_id", "prediction_time_us"], how="inner").height == 1


def test_the_task_packs_times_past_2262():
    """int64 nanoseconds end in 2262; the task's batch arrays must hold later, date-shifted times."""
    import numpy as np

    when = datetime.datetime(2315, 6, 30, 12, 0, 0, 1)
    packed = np.array([epoch_microseconds(when)], dtype=np.int64)
    assert int(packed[0]) == _polars_microseconds(when)
