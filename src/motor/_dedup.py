# Ported from florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c src/motor_lp/dedup.py
# (originally written for the MOTOR-FT/LP ports as the keyed replacement for zilinjing/femr_chao_meds_v3@9697ce7e (branch `original`) src/femr/omop_meds_tutorial/finetune_script/dedup.py; the source rule is reimplemented in `source_rule` as a cross-check).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Licensed under this package's MIT license.
"""Turn the finetuned model's raw per-position output into one prediction per requested key.

A subject with several labels needs several batch windows -- ``LabeledSubjectTaskWithLabels``
returns ``needs_exact() == True``, so ``map_preliminary_batch_stats`` emits as many windows as it
takes to cover every label -- and **those windows overlap**. ``BatchCreator.add_subject`` emits a
label for *every* window whose slice contains it [read], so one label can come back two or three
times, each from a window carrying a different amount of preceding history.

The source handles this with a separate ``dedup.py`` pass that re-matches raw rows to the cohort by
an as-of join on event time, and prints ``Missing: N`` for whatever it cannot match. Two problems
with reusing that as-is: it drops requested keys, which changes the evaluation index; and among
duplicates of the *same* label it selects by event time, which is identical across those duplicates,
so the winner is whichever the sort happened to put last.

This module does it by the label the task itself recorded, and breaks the remaining tie on the one
quantity that actually differs between duplicates: how many positions of that subject's history the
window put in front of the label. More history is the better-conditioned prediction, and it is
deterministic. The source's rule is still run, and any disagreement is counted and reported rather
than resolved silently -- a reimplemented join that selects a different row fails nothing, it just
returns a complete, plausible, wrong number.

Pure polars and numpy: no femr, no torch, so it is testable on any platform.
"""

from __future__ import annotations

from typing import Any

#: Columns a raw per-position frame must carry. ``row_order`` is the position the row came back in
#: and exists only as a last-resort deterministic tie-break; it is never an association mechanism.
#:
#: **One difference from MOTOR-FT's copy of this module, and it is the only one.** There, every raw
#: frame is a frame of probabilities, so ``probability`` is required. Here the same selection runs
#: twice on two different payloads: once in ``infer``, over representations, where no probability
#: exists yet, and once in ``predict``, over probabilities, where it does. So the value column is
#: optional and the *selection* -- which is what has to be identical between the two arms for the
#: comparison to mean anything -- is untouched. ``tests/test_fork_parity.py`` holds ``select_best``
#: and ``SELECTION_ORDER`` byte-identical to MOTOR-FT's and lists this difference explicitly.
RAW_COLUMNS = (
    "subject_id",
    "prediction_time_ns",
    "event_time_ns",
    "context_positions",
    "row_order",
)

#: Optional. Present in ``predict``'s frames, absent in ``infer``'s.
VALUE_COLUMN = "probability"

#: Descending preference among duplicates of one label.
SELECTION_ORDER = ("context_positions", "event_time_ns", "row_order")


def _pl():
    import polars as pl

    return pl


def select_best(raw):
    """One row per ``(subject_id, prediction_time_ns)``, preferring the most-conditioned window."""
    pl = _pl()
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw predictions are missing {missing}; got {raw.columns}")
    return (
        raw.sort(["subject_id", "prediction_time_ns", *SELECTION_ORDER])
        .group_by(["subject_id", "prediction_time_ns"], maintain_order=True)
        .last()
    )


def duplicate_report(raw) -> dict[str, Any]:
    """How much overlap the exact-batching produced, and how much the choice could matter."""
    pl = _pl()
    if raw.height == 0:
        return {"raw_rows": 0, "distinct_keys": 0, "duplicated_keys": 0, "max_copies": 0}
    counts = raw.group_by(["subject_id", "prediction_time_ns"]).len()
    duplicated = counts.filter(pl.col("len") > 1)
    spread = None
    if duplicated.height and VALUE_COLUMN in raw.columns:
        joined = raw.join(
            duplicated.select("subject_id", "prediction_time_ns"),
            on=["subject_id", "prediction_time_ns"],
            how="semi",
        )
        extremes = joined.group_by(["subject_id", "prediction_time_ns"]).agg(
            (pl.col("probability").max() - pl.col("probability").min()).alias("spread")
        )
        spread = {
            "max": float(extremes["spread"].max()),
            "mean": float(extremes["spread"].mean()),
        }
    return {
        "raw_rows": int(raw.height),
        "distinct_keys": int(counts.height),
        "duplicated_keys": int(duplicated.height),
        "max_copies": int(counts["len"].max()),
        "probability_spread_within_duplicated_keys": spread,
        "note": "duplicates come from overlapping exact-batching windows, not from duplicated labels",
    }


def source_rule(raw, requested):
    """The source's ``dedup.py`` selection, ported.

    For each requested ``(subject_id, prediction_time)`` in sorted order, walk a pointer over the raw
    rows sorted by ``(subject_id, event_time)`` and take the last one that does not exceed the key.
    Returns a frame of ``subject_id, prediction_time_ns, row_order`` for the keys it matched;
    unmatched keys are absent, which is the behaviour that makes it unusable as the primary rule.

    Kept as a reference implementation only. Reproduced from
    ``finetune_script/dedup.py`` at ``9697ce7e``.
    """
    import numpy as np

    pl = _pl()
    if raw.height == 0 or requested.height == 0:
        return pl.DataFrame(
            schema={"subject_id": pl.Int64, "prediction_time_ns": pl.Int64, "row_order": pl.Int64}
        )
    raw_sids = raw["subject_id"].to_numpy()
    raw_times = raw["event_time_ns"].to_numpy()
    raw_rows = raw["row_order"].to_numpy()
    order = np.lexsort((raw_times, raw_sids))

    requested = requested.sort(["subject_id", "prediction_time_ns"])
    test_sids = requested["subject_id"].to_numpy()
    test_times = requested["prediction_time_ns"].to_numpy()

    feature_index = 0
    matched_keys: list[int] = []
    matched_rows: list[int] = []
    for i in range(len(test_sids)):
        sid = test_sids[i]
        pt = test_times[i]
        while (feature_index + 1) < len(order):
            next_sid = raw_sids[order[feature_index + 1]]
            next_time = raw_times[order[feature_index + 1]]
            if (next_sid, next_time) <= (sid, pt):
                feature_index += 1
            else:
                break
        is_valid = (
            feature_index < len(order)
            and raw_sids[order[feature_index]] == sid
            and raw_times[order[feature_index]] <= pt
        )
        if is_valid:
            matched_keys.append(i)
            matched_rows.append(int(raw_rows[order[feature_index]]))
    return pl.DataFrame(
        {
            "subject_id": requested["subject_id"].gather(matched_keys),
            "prediction_time_ns": requested["prediction_time_ns"].gather(matched_keys),
            "row_order": pl.Series(matched_rows, dtype=pl.Int64),
        }
    )


def compare_with_source_rule(raw, requested, selected) -> dict[str, Any]:
    """Run the source's rule alongside this module's and report where they part.

    Not a test fixture: this runs on every ``predict`` invocation, because the two rules agreeing on
    a synthetic fixture says nothing about whether they agree on the cohort actually being scored.
    """
    pl = _pl()
    reference = source_rule(raw, requested)
    ours = selected.select("subject_id", "prediction_time_ns", "row_order")
    joined = ours.join(
        reference.rename({"row_order": "source_row_order"}),
        on=["subject_id", "prediction_time_ns"],
        how="left",
    )
    both = joined.filter(pl.col("source_row_order").is_not_null())
    disagreements = both.filter(pl.col("row_order") != pl.col("source_row_order"))
    changed_probability = None
    if disagreements.height and VALUE_COLUMN in raw.columns:
        probabilities = raw.select("row_order", "probability")
        detail = (
            disagreements.join(probabilities, on="row_order", how="left")
            .join(
                probabilities.rename(
                    {"row_order": "source_row_order", "probability": "source_probability"}
                ),
                on="source_row_order",
                how="left",
            )
            .with_columns((pl.col("probability") - pl.col("source_probability")).abs().alias("delta"))
        )
        changed_probability = {
            "keys": int(detail.filter(pl.col("delta") > 0).height),
            "max_abs_delta": float(detail["delta"].max()),
            "mean_abs_delta": float(detail["delta"].mean()),
        }
    return {
        "rule": "label-keyed, tie-broken on window context length; see motor_lp.dedup",
        "reference_rule": "finetune_script/dedup.py as-of join on event time",
        "keys_selected_here": int(ours.height),
        "keys_matched_by_reference": int(reference.height),
        "keys_reference_could_not_match": int(requested.height - reference.height),
        "comparable_keys": int(both.height),
        "rows_chosen_differently": int(disagreements.height),
        "probability_effect": changed_probability,
        "value_column_present": VALUE_COLUMN in raw.columns,
        "note": (
            "the two rules can only differ where one label was emitted by more than one window; a "
            "nonzero rows_chosen_differently with a zero probability effect means the duplicates "
            "agreed and the choice did not matter. probability_effect is null when this frame "
            "carries no probability column, which is the case in infer -- predict reports it."
        ),
    }
