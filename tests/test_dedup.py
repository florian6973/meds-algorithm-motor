# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e tests/test_dedup.py (imports rewritten to the motor package). MIT.
"""The label-to-prediction join, checked against the source's own rule.

Every other defect this port has to worry about announces itself: an exception, a hang, a
compatibility error. This one does not. ``motor._dedup`` reimplements the selection the source
performs in ``finetune_script/dedup.py``, and **a reimplementation that selected a different row
would fail nothing** -- it would produce a complete, plausible, wrong probability for every affected
key, and a green suite would say only that nothing raised.

So the tests here place the two rules side by side on inputs where they can disagree, and they check
the properties that make the primary rule the right one: total coverage of the keys that were
actually scored, one row per key, and -- where duplicates exist -- selection of the copy with the
most history behind it.
"""

from __future__ import annotations

import polars as pl
import pytest

from motor import _dedup as dedup

DAY = 86_400_000_000_000  # nanoseconds


def _raw(rows):
    """``rows`` are ``(subject_id, prediction_day, event_day, probability, context)``."""
    frame = pl.DataFrame(
        {
            "subject_id": pl.Series([row[0] for row in rows], dtype=pl.Int64),
            "prediction_time_ns": pl.Series([row[1] * DAY for row in rows], dtype=pl.Int64),
            "event_time_ns": pl.Series([row[2] * DAY for row in rows], dtype=pl.Int64),
            "probability": pl.Series([row[3] for row in rows], dtype=pl.Float64),
            "context_positions": pl.Series([row[4] for row in rows], dtype=pl.Int64),
        }
    )
    return frame.with_row_index("row_order").with_columns(pl.col("row_order").cast(pl.Int64))


def _requested(keys):
    return pl.DataFrame(
        {
            "subject_id": pl.Series([key[0] for key in keys], dtype=pl.Int64),
            "prediction_time_ns": pl.Series([key[1] * DAY for key in keys], dtype=pl.Int64),
        }
    )


def test_one_row_per_key():
    raw = _raw([(1, 10, 9, 0.2, 50), (1, 10, 9, 0.8, 900), (1, 20, 19, 0.4, 100)])
    selected = dedup.select_best(raw)
    assert selected.height == 2
    assert selected.select("subject_id", "prediction_time_ns").unique().height == 2


def test_the_copy_with_the_most_history_wins():
    """The only quantity that differs between duplicates of one label."""
    raw = _raw([(1, 10, 9, 0.2, 50), (1, 10, 9, 0.8, 900)])
    selected = dedup.select_best(raw)
    assert selected.height == 1
    assert selected["probability"][0] == pytest.approx(0.8)
    assert selected["context_positions"][0] == 900


def test_selection_is_independent_of_input_order():
    """Row order is never an association mechanism, and it is not a selection one either."""
    rows = [(1, 10, 9, 0.2, 50), (1, 10, 9, 0.8, 900), (2, 5, 4, 0.3, 7)]
    forward = dedup.select_best(_raw(rows)).sort("subject_id")
    backward = dedup.select_best(_raw(list(reversed(rows)))).sort("subject_id")
    assert forward["probability"].to_list() == backward["probability"].to_list()


def test_missing_columns_are_refused_rather_than_defaulted():
    raw = _raw([(1, 10, 9, 0.5, 3)]).drop("context_positions")
    with pytest.raises(ValueError, match="context_positions"):
        dedup.select_best(raw)


def test_duplicate_report_measures_how_much_the_choice_mattered():
    raw = _raw([(1, 10, 9, 0.2, 50), (1, 10, 9, 0.8, 900), (2, 5, 4, 0.3, 7)])
    report = dedup.duplicate_report(raw)
    assert report["raw_rows"] == 3
    assert report["distinct_keys"] == 2
    assert report["duplicated_keys"] == 1
    assert report["max_copies"] == 2
    assert report["probability_spread_within_duplicated_keys"]["max"] == pytest.approx(0.6)


def test_duplicate_report_on_an_empty_frame():
    assert dedup.duplicate_report(_raw([]))["raw_rows"] == 0


def test_source_rule_reproduces_its_as_of_join():
    """One label per subject, no duplicates: both rules must pick the same row."""
    raw = _raw([(1, 10, 9, 0.7, 100), (1, 20, 19, 0.4, 200), (2, 5, 4, 0.9, 30)])
    requested = _requested([(1, 10), (1, 20), (2, 5)])
    reference = dedup.source_rule(raw, requested)
    assert reference.height == 3
    selected = dedup.select_best(raw)
    agreement = dedup.compare_with_source_rule(raw, requested, selected)
    assert agreement["rows_chosen_differently"] == 0
    assert agreement["keys_reference_could_not_match"] == 0


def test_source_rule_drops_keys_it_cannot_match_and_this_is_reported():
    """The behaviour that makes the source's rule unusable as the primary one.

    A requested key with no raw row at or before it simply disappears from ``dedup.py``'s output,
    and the script prints ``Missing: N``. This port reports it as an uncovered key instead, and
    ``predict``'s ``uncovered_key_policy`` decides what happens next.
    """
    raw = _raw([(1, 10, 9, 0.7, 100)])
    requested = _requested([(1, 10), (2, 5)])
    agreement = dedup.compare_with_source_rule(raw, requested, dedup.select_best(raw))
    assert agreement["keys_reference_could_not_match"] == 1
    assert agreement["keys_selected_here"] == 1


def test_the_two_rules_can_disagree_and_the_disagreement_is_quantified():
    """Construct the case the source's rule cannot resolve, and check it is reported, not hidden.

    Two copies of one label from two overlapping windows share an event time -- the label sits at
    the same event either way -- so an as-of join on event time has nothing to choose between them
    and takes whichever its lexsort left last. This port takes the copy with more history, which is
    a different row, and ``compare_with_source_rule`` says so and says by how much the probability
    moved.
    """
    raw = _raw([(1, 10, 9, 0.9, 900), (1, 10, 9, 0.1, 50)])
    requested = _requested([(1, 10)])
    selected = dedup.select_best(raw)
    assert selected["probability"][0] == pytest.approx(0.9)
    agreement = dedup.compare_with_source_rule(raw, requested, selected)
    assert agreement["comparable_keys"] == 1
    assert agreement["rows_chosen_differently"] == 1
    assert agreement["probability_effect"]["max_abs_delta"] == pytest.approx(0.8)


def test_agreement_report_is_empty_on_empty_input():
    raw = _raw([])
    requested = _requested([])
    agreement = dedup.compare_with_source_rule(raw, requested, dedup.select_best(raw))
    assert agreement["keys_selected_here"] == 0
    assert agreement["rows_chosen_differently"] == 0
