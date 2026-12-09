# Ported from florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c src/motor_lp/probe.py
# (originally ported from ORA (zilinjing/femr_chao_meds_v3@5adf7c6) src/ora/omop_meds_tutorial/evaluation/classification_tte/linear_probe.py::logistic_regression).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Our changes are licensed under this package's MIT license; the code adapted from ORA/FEMR remains under
# the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt). See NOTICE.
"""The readout: ORA's own default linear probe, and prediction from it.

Ported from ``florian6973/femr_chao_meds_v3`` @ ``5adf7c6``,
``src/ora/omop_meds_tutorial/evaluation/classification_tte/linear_probe.py``. The estimator is that
file's ``logistic_regression`` function, whose entire specification is::

    model = LogisticRegressionCV(scoring='roc_auc')
    model.fit(train_set['features'].to_list(), train_set['boolean_value'])
    y_pred = model.predict_proba(test_data['features'])[:, 1]

Everything else in this module is the contract's packaging around those three lines, plus three
instruments that the source has no equivalent of and this comparison cannot do without:

* **the convergence gate.** ``LogisticRegressionCV``'s default ``max_iter`` is 100, and ORA's other
  probe entry point raises it to 500 -- the repository's own evidence that 100 is not always enough.
  An lbfgs run that hits the cap is an underfitted readout, which is exactly the confound MOTOR-FT's
  plateau gate exists to exclude on the other side. ``supervised_train`` refuses to publish one.
* **the fitting-key record.** Protocol condition 2 says the regularisation must never be selected on
  ``held_out``. Split *names* are a convention; the keys are the fact. Every key the probe fitted or
  selected on is written into the artifact, and ``predict`` refuses if the evaluation index
  intersects them.
* **the closed form.** The published model is a coefficient vector, and ``supervised_train`` checks
  it reproduces the estimator's own ``predict_proba`` before publishing, so ``predict`` needs no
  scikit-learn and no unpickler.

Numpy and scikit-learn only. Nothing here imports ``ora``, ``torch`` or ``meds_reader``: the encoder
ran in ``infer``, and this is the stage that is *supposed* to be cheap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from . import _data as io
from . import _dedup as dedup_module
from . import _embeddings as emb

PROBE_DIR = "probe"
COEFFICIENTS_FILE = "probe.npz"
METADATA_FILE = "probe.json"
FITTING_KEYS_FILE = "fitting_keys.parquet"
UNCOVERED_KEYS_FILE = "uncovered_keys.parquet"
# Arrow IPC, not Parquet: every *.parquet in a predictions artifact is read as a prediction shard.
RAW_PREDICTIONS_FILE = "raw_positions.arrow"

#: Below this the closed form is not reproducing the estimator and the artifact must not be
#: published: ``predict`` would return a different number from the one ``supervised_train``
#: validated, and nothing downstream could tell.
CLOSED_FORM_TOLERANCE = 1e-9


def _c_grid(n_cs: int):
    """``LogisticRegressionCV``'s own grid when ``Cs`` is an int: ``np.logspace(-4, 4, Cs)``."""
    import numpy as np

    return np.logspace(-4, 4, n_cs)


def _keys_ns(labels):
    """The label index, keyed the way ``infer`` keyed its representations."""
    import polars as pl

    return labels.with_columns(
        pl.col("prediction_time").cast(pl.Datetime("ns")).cast(pl.Int64).alias("prediction_time_ns")
    )


def _log_loss(truth, probabilities) -> float:
    from sklearn.metrics import log_loss

    return float(log_loss(truth, probabilities, labels=[0, 1]))


def _constant_log_loss(truth, constant: float) -> float:
    import numpy as np

    truth = np.asarray(truth, dtype=np.float64)
    constant = min(max(float(constant), 1e-15), 1 - 1e-15)
    return float(-(truth * math.log(constant) + (1 - truth) * math.log(1 - constant)).mean())


def _auroc(truth, probabilities) -> float | None:
    """AUROC, or ``None`` when it is not defined.

    Not 0.0: the source returns 0.0 in the analogous place, which is a real AUROC value and reads as
    catastrophically wrong rather than as not computable.

    Two exits, because scikit-learn changed which one it takes: through 1.8 a single-class ``y_true``
    raised ``ValueError``; 1.9 warns and returns ``nan`` instead. A ``nan`` that reached a summary
    would serialise as ``NaN`` and compare false against everything, so it is normalised here.
    """
    import math

    from sklearn.metrics import roc_auc_score

    try:
        score = float(roc_auc_score(truth, probabilities))
    except ValueError:
        return None
    return None if math.isnan(score) else score


def score_report(truth, probabilities, *, train_prevalence: float, name: str) -> dict[str, Any]:
    """AUROC and log-loss against **two** explicitly named base rates.

    MOTOR-FT's report states "best validation log-loss 0.4785 against a base-rate log-loss of 0.6627
    at this prevalence is a 27.8% reduction", computed with the *training* prevalence as the
    constant. That is the honest constant predictor -- it is the only one a model could have known.
    The *own*-prevalence entropy is the best constant in hindsight and is always the smaller of the
    two, so quoting one number without saying which produces a reduction that cannot be compared
    across arms. Both are here, named.
    """
    import numpy as np

    truth = np.asarray(truth, dtype=np.int64)
    prevalence = float(truth.mean()) if truth.size else float("nan")
    train_base = _constant_log_loss(truth, train_prevalence) if truth.size else None
    own_base = _constant_log_loss(truth, prevalence) if truth.size else None
    loss = _log_loss(truth, probabilities) if truth.size else None
    return {
        "split": name,
        "rows": int(truth.size),
        "prevalence": prevalence,
        "auroc": _auroc(truth, probabilities),
        "log_loss": loss,
        "base_rate_log_loss_train_prevalence": train_base,
        "base_rate_log_loss_own_prevalence": own_base,
        "reduction_vs_train_prevalence": (
            None if not train_base else float(1.0 - loss / train_base)
        ),
        "reduction_vs_own_prevalence": (None if not own_base else float(1.0 - loss / own_base)),
        "note": "reduction_vs_train_prevalence is the quantity MOTOR-FT's report quotes for its "
        "finetuned head; compare like with like.",
    }



def _sklearn_version() -> str:
    import sklearn

    return str(sklearn.__version__)


def estimator_kwargs(settings) -> dict[str, Any]:
    """The arguments this port hands scikit-learn, and the ones it deliberately does not.

    ``linear_probe.py`` writes ``LogisticRegressionCV(scoring='roc_auc')`` and lets everything else
    default. This port has to *name* those defaults to record them -- but naming one that
    scikit-learn has since deprecated would change the call from "the source's" to "the source's plus
    a FutureWarning", and eventually to an error.

    Measured on scikit-learn 1.9.0: ``penalty`` now defaults to the sentinel ``'deprecated'``, the L2
    behaviour having moved to ``l1_ratio``/``l1_ratios``. So ``penalty`` is passed only where it is
    still a real parameter, and ``tests/test_probe_unit.py`` fits ORA's bare call and this port's
    construction on the same data and requires **identical coefficients** -- which is the assertion
    that survives a keyword moving, where an assertion about the keyword would not.
    """
    import inspect

    from sklearn.linear_model import LogisticRegressionCV

    kwargs: dict[str, Any] = {
        "solver": settings.solver,
        "max_iter": settings.max_iter,
        "random_state": settings.random_state,
    }
    # 1.9 deprecated ``penalty`` (default 'deprecated'); 1.10 removed it (``l1_ratios=(0.0,)``, the default, is the
    # L2 penalty). Pass it only where it is still a real parameter.
    penalty = inspect.signature(LogisticRegressionCV.__init__).parameters.get("penalty")
    if penalty is not None and penalty.default != "deprecated":
        kwargs["penalty"] = settings.penalty
    return kwargs


def estimator_provenance(settings) -> dict[str, Any]:
    """What was actually passed, and what was left to scikit-learn. Recorded in the artifact."""
    passed = estimator_kwargs(settings)
    return {
        "sklearn_version": _sklearn_version(),
        "passed": {**passed, "Cs": settings.n_cs, "cv": settings.cv_folds, "scoring": settings.scoring},
        "penalty_passed": "penalty" in passed,
        "penalty_note": None
        if "penalty" in passed
        else "this scikit-learn deprecates `penalty`; L2 is its default behaviour through l1_ratio, "
        "and the port's construction is checked against ORA's bare call by coefficient equality "
        "rather than by keyword",
    }


# --------------------------------------------------------------------------------------- fitting


def convergence_report(model, refit, *, max_iter: int, warnings_seen) -> dict[str, Any]:
    """Did lbfgs converge, in the cross-validation folds and in the final refit?

    ``LogisticRegressionCV.n_iter_`` has shape ``(n_classes, n_folds, n_Cs)`` and covers the fold
    fits only -- the refit at the selected C is not in it. So a plain ``LogisticRegression`` is fit
    at that C with the same solver and cap, and its ``n_iter_`` is the refit's. Its coefficients are
    also compared with the estimator's, which is a second, independent way for a silently different
    refit to show up.

    ``ConvergenceWarning`` is captured rather than trusted to reach a log: scikit-learn emits it
    once per call site by default, so a warning about fold 1 can suppress the one about fold 4.
    """
    import numpy as np

    fold_iterations = np.asarray(model.n_iter_)
    refit_iterations = int(np.max(np.asarray(refit.n_iter_)))
    fold_max = int(fold_iterations.max()) if fold_iterations.size else 0
    coefficients = np.asarray(model.coef_)
    coefficient_delta = float(np.max(np.abs(coefficients - np.asarray(refit.coef_))))
    scale = float(np.max(np.abs(coefficients))) or 1.0
    intercept_delta = float(
        np.max(np.abs(np.asarray(model.intercept_) - np.asarray(refit.intercept_)))
    )
    converged = fold_max < max_iter and refit_iterations < max_iter and not warnings_seen
    return {
        "converged": bool(converged),
        "max_iter": int(max_iter),
        "max_fold_iterations": fold_max,
        "refit_iterations": refit_iterations,
        "fold_iterations_at_cap": int((fold_iterations >= max_iter).sum()),
        "convergence_warnings": int(warnings_seen),
        "independent_refit_coefficient_delta": coefficient_delta,
        "independent_refit_relative_coefficient_delta": coefficient_delta / scale,
        "independent_refit_intercept_delta": intercept_delta,
        "independent_refit_note": "the two fits are not bit-identical: LogisticRegressionCV warm-"
        "starts its refit along the regularisation path while a fresh LogisticRegression starts "
        "from zero, so a small delta at the solver's tolerance is expected. A LARGE one would mean "
        "the published model is not the estimator this report describes.",
        "rule": "converged when every cross-validation fold and the final refit stopped strictly "
        "below max_iter and scikit-learn raised no ConvergenceWarning",
        "why": "a convex probe cannot be hurt by batch geometry, a learning rate or an "
        "initialisation -- but it can be stopped by an iteration cap, and an underfitted readout "
        "and a readout that does not help look the same from the AUROC alone.",
    }


def _mean_cv_scores(scores):
    """Mean cross-validation score per C, in ``Cs_`` order, from either ``scores_`` layout.

    Up to scikit-learn 1.9: a dict ``{class: array (n_folds, n_Cs)}``. From 1.10: an array
    ``(n_folds, n_l1_ratios, n_alphas)``, whose last axis follows ``Cs_`` (``Cs_ == 1 / alphas_``, same
    order; measured on 1.10.0). With the default ``l1_ratios=(0.0,)`` (L2) there is one l1 ratio.
    """
    import numpy as np

    if isinstance(scores, dict):
        return np.asarray(list(scores.values())[0]).mean(axis=0)
    array = np.asarray(scores)
    if array.ndim != 3 or array.shape[1] != 1:
        raise RuntimeError(f"unexpected LogisticRegressionCV.scores_ shape {array.shape}")
    return array[:, 0, :].mean(axis=0)


def fit_probe(features, labels, *, validation_features, validation_labels, settings) -> dict[str, Any]:
    """Fit ORA's ``LogisticRegressionCV(scoring='roc_auc')`` and record how C was chosen."""
    import warnings

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

    truth = np.asarray(labels, dtype=np.int64)
    positives = int(truth.sum())
    negatives = int(truth.size - positives)
    if positives == 0 or negatives == 0:
        raise RuntimeError(
            f"the fitting split is single-class ({positives} positive, {negatives} negative); a "
            "probe cannot be fitted and any score from it would be an artefact"
        )
    if min(positives, negatives) < settings.cv_folds:
        raise RuntimeError(
            f"the fitting split has only {min(positives, negatives)} examples of the minority class "
            f"but the regularisation is selected by {settings.cv_folds}-fold stratified "
            "cross-validation, which needs at least one per fold. Lower cv_folds, or select on the "
            "validation split with regularisation_selection=validation_split."
        )

    grid = _c_grid(settings.n_cs)
    common = estimator_kwargs(settings)
    selection: dict[str, Any]
    raw_features = features
    standardization: dict[str, Any] = {"applied": False}
    if getattr(settings, "standardize", False):
        features, mean, scale, constant = _standardize(features)
        if validation_features is not None:
            validation_features = (np.asarray(validation_features, dtype=np.float64) - mean) / scale
        standardization = {
            "applied": True,
            "statistics_from": "the fitting matrix (train_splits), before cross-validation",
            "constant_features": constant,
        }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if settings.regularisation_selection == "internal_cv":
            model = LogisticRegressionCV(
                Cs=settings.n_cs, cv=settings.cv_folds, scoring=settings.scoring, **common
            )
            model.fit(features, truth)
            best_c = float(np.asarray(model.C_).ravel()[0])
            mean_scores = _mean_cv_scores(model.scores_)
            selection = {
                "mode": "internal_cv",
                "population": "train_splits only, partitioned by StratifiedKFold",
                "folds": int(settings.cv_folds),
                "scoring": settings.scoring,
                "c_grid": [float(value) for value in np.asarray(model.Cs_)],
                "mean_cv_score_by_c": [float(value) for value in mean_scores],
                "selected_c": best_c,
                "held_out_read": False,
            }
        elif settings.regularisation_selection == "validation_split":
            if validation_features is None or validation_labels is None:
                raise ValueError(
                    "regularisation_selection=validation_split needs validation_splits to select "
                    "non-empty labels with representations"
                )
            validation_truth = np.asarray(validation_labels, dtype=np.int64)
            scores: list[float | None] = []
            for value in grid:
                candidate = LogisticRegression(C=float(value), **common)
                candidate.fit(features, truth)
                scores.append(
                    _auroc(validation_truth, candidate.predict_proba(validation_features)[:, 1])
                )
            usable = [(index_, score) for index_, score in enumerate(scores) if score is not None]
            if not usable:
                raise RuntimeError(
                    "no C could be scored on the validation split; it is single-class, so "
                    "regularisation cannot be selected on it"
                )
            # Ties go to the SMALLEST C -- more regularisation -- and the rule is written down
            # because a tie is common on a small validation split and "whichever numpy left last"
            # is not a protocol.
            best_index = max(usable, key=lambda entry: (entry[1], -entry[0]))[0]
            best_c = float(grid[best_index])
            model = LogisticRegressionCV(
                Cs=[best_c], cv=settings.cv_folds, scoring=settings.scoring, **common
            )
            model.fit(features, truth)
            selection = {
                "mode": "validation_split",
                "population": "validation_splits, scored by AUROC; the fit itself is train_splits",
                "folds": None,
                "scoring": "roc_auc",
                "c_grid": [float(value) for value in grid],
                "validation_auroc_by_c": scores,
                "selected_c": best_c,
                "held_out_read": False,
            }
        else:
            raise ValueError(
                f"unknown regularisation_selection={settings.regularisation_selection!r}; "
                "accepted values are 'internal_cv' (the source's) and 'validation_split'"
            )
        refit = LogisticRegression(C=best_c, **common)
        refit.fit(features, truth)
        convergence_warnings = sum(
            1 for entry in caught if issubclass(entry.category, ConvergenceWarning)
        )
        # Every other warning is recorded rather than swallowed. On scikit-learn 1.9 the fit emits
        # two FutureWarnings about parameters and fitted attributes THIS PORT READS -- `l1_ratios`
        # and `use_legacy_attributes` -- and a run whose artifact does not carry them would give a
        # later reader no warning that 1.10 changes the estimator underneath it.
        other_warnings = [
            {"category": entry.category.__name__, "message": str(entry.message)[:400]}
            for entry in caught
            if not issubclass(entry.category, ConvergenceWarning)
        ]

    convergence = convergence_report(
        model, refit, max_iter=settings.max_iter, warnings_seen=convergence_warnings
    )
    classes = [bool(value) for value in np.asarray(model.classes_).tolist()]
    if classes != [False, True]:
        raise RuntimeError(
            f"the fitted estimator's classes_ is {classes}; this port reads predict_proba column 1 "
            "as P(positive), which is only correct when the classes are ordered [False, True]"
        )
    coefficients = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
    if standardization["applied"]:
        # sigmoid(((x - m) / s) . w + b) = sigmoid(x . (w / s) + (b - m . (w / s))): the published
        # probe is a plain linear model on the raw representation, as without standardisation.
        coefficients = coefficients / scale
        intercept = float(intercept - np.dot(mean, coefficients))
    closed_form = apply_probe(raw_features, coefficients, intercept)
    reference = model.predict_proba(features)[:, 1]
    closed_form_delta = float(np.max(np.abs(closed_form - reference))) if len(reference) else 0.0
    if closed_form_delta > CLOSED_FORM_TOLERANCE:
        raise RuntimeError(
            f"the published closed form disagrees with the estimator's own predict_proba by "
            f"{closed_form_delta:.3g} on the fitting matrix, above {CLOSED_FORM_TOLERANCE:g}. "
            "predict applies the closed form, so publishing this artifact would mean predicting "
            "with a different model than the one that was fitted and validated."
        )
    return {
        "model": model,
        "coefficients": coefficients,
        "intercept": intercept,
        "selection": selection,
        "convergence": convergence,
        "closed_form_max_abs_delta": closed_form_delta,
        "train_probabilities": closed_form,
        "estimator_provenance": estimator_provenance(settings),
        "library_warnings": other_warnings,
        "standardization": standardization,
    }


def _standardize(features):
    """``(z, mean, scale, constant)``: a z-scored float64 copy; a constant feature gets scale 1 and
    stays constant (zero), and ``constant`` counts them."""
    import numpy as np

    matrix = np.asarray(features, dtype=np.float64)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    scale = np.where(std > 0, std, 1.0)
    return (matrix - mean) / scale, mean, scale, int(np.sum(std == 0))


def apply_probe(features, coefficients, intercept: float):
    """``P(positive) = sigmoid(x . w + b)``, in numpy.

    This is what ``predict`` runs. Written once and used by both stages, so the check in
    ``fit_probe`` is a check on the code that will actually score the evaluation index rather than
    on a second implementation of it.
    """
    import numpy as np

    weights = np.asarray(coefficients, dtype=np.float64)
    rows = int(np.asarray(features).shape[0]) if getattr(features, "shape", None) else 0
    logits = np.empty(rows, dtype=np.float64)
    # Chunked, because `features` is normally a memory-mapped matrix and a float64 copy of a whole
    # inference artifact is eight bytes per element of something sized for a full extract.
    block = 65_536
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        logits[start:stop] = np.asarray(features[start:stop], dtype=np.float64) @ weights
    logits += float(intercept)
    # Numerically stable sigmoid: exp(-|z|) never overflows.
    positive = logits >= 0
    out = np.empty_like(logits)
    out[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponential = np.exp(logits[~positive])
    out[~positive] = exponential / (1.0 + exponential)
    return out


# ------------------------------------------------------------------------------ supervised_train


def _gather(inference_dir: Path, labels, *, policy: str, stage: str, unreachable: str = "error"):
    """Representations for a label set, or a refusal naming the keys that have none.

    ``boolean_value`` rides along on the key frame and is read back off ``covered``, which is the
    same frame ``matrix`` was gathered from. Reading it out of a *second* join's output instead
    would associate labels with feature rows by row order -- polars' join order is documented as
    unspecified and its streaming engine already does not preserve it -- and the failure would be a
    probe fitted on shuffled labels with matching lengths, publishing a complete, plausible AUROC.
    """
    index, features, metadata = emb.read_embeddings(inference_dir)
    keys = _keys_ns(labels)
    covered, matrix, uncovered = emb.select_representations(
        index,
        features,
        keys.select(
            "subject_id", "prediction_time_ns", "prediction_time", io.LABEL_VALUE_COLUMN
        ),
        fallback="asof" if policy == "asof" else "none",
    )
    # `asof` refuses on the remainder too, and that distinction was worth a test: it applies the
    # source's rule to what it can reach, and a label whose subject has NO representation at all is
    # not reachable by any join. Letting `asof` proceed there would have made it a silent `drop`
    # under a name that reads like a fix -- caught by
    # test_the_asof_policy_still_cannot_invent_a_representation, which failed until this said
    # `in ("error", "asof")`.
    # `unreachable=drop` is that drop made explicit and recorded: the source's own handling
    # (`linear_probe.py` drops what its join cannot place), opted into by name.
    if uncovered.height and (policy == "error" or (policy == "asof" and unreachable != "drop")):
        applied = " even after the as-of fallback" if policy == "asof" else ""
        raise RuntimeError(
            f"{stage}: {uncovered.height} of {keys.height} labels received no representation from "
            f"{inference_dir}{applied}.\n"
            "A key goes unrepresented when no batch window placed a position at or before its "
            "prediction time, or when infer was run over a different label set than this stage was "
            "given. Check that infer's external_labels_dir covers every split this run uses.\n"
            "linear_probe.py drops these and prints the count; this port refuses, because a smaller "
            "fitting cohort is a silent change to the experiment.\n"
            "Two ways forward, and choosing between them is a decision about the experiment:\n"
            "  uncovered_key_policy=asof  applies the SOURCE's own rule -- the latest "
            "representation at or before each label's prediction time, a many-to-one join. This is "
            "what MOTOR-CP does and why it reports zero uncovered on the same cohort.\n"
            "  uncovered_key_policy=drop  fits on the covered rows and records exactly which were "
            "left out.\n"
            "`asof` cannot help a subject with no representation at all -- there is nothing earlier "
            "to borrow -- and refuses rather than degrading into a silent drop; add "
            "unreachable_key_policy=drop to leave those out of the fit, recorded."
        )
    if uncovered.height and policy not in ("drop", "asof"):
        raise ValueError(
            f"unknown uncovered_key_policy={policy!r}; supervised_train accepts 'error', 'asof' "
            "or 'drop'"
        )
    truth = covered[io.LABEL_VALUE_COLUMN].cast(bool).to_numpy().astype("int64")
    if truth.shape[0] != matrix.shape[0]:
        raise RuntimeError(
            f"{stage}: {truth.shape[0]} labels against {matrix.shape[0]} feature rows"
        )
    return covered, matrix, truth, uncovered, metadata


def run_supervised_train(
    *,
    inference_dir: Path,
    destination: Path,
    train_labels,
    validation_labels,
    settings,
) -> dict[str, Any]:
    """Fit the probe on frozen representations and publish it as a coefficient vector."""
    import numpy as np
    import polars as pl

    from . import _backend as backend

    overlap = set(settings.train_splits) & set(settings.validation_splits)
    if overlap:
        raise ValueError(
            f"train_splits and validation_splits share {sorted(overlap)}. The validation score is "
            "reported as an out-of-fit number and, under "
            "regularisation_selection=validation_split, decides C; an overlapping split would make "
            "it neither."
        )

    train_keys, train_matrix, train_truth, train_uncovered, metadata = _gather(
        inference_dir,
        train_labels,
        policy=settings.uncovered_key_policy,
        stage="train",
        unreachable=settings.unreachable_key_policy,
    )
    validation_keys, validation_matrix, validation_truth, validation_uncovered, _ = _gather(
        inference_dir,
        validation_labels,
        policy=settings.uncovered_key_policy,
        stage="validation",
        unreachable=settings.unreachable_key_policy,
    )
    if train_matrix.shape[0] == 0:
        raise RuntimeError("no training label had a representation; there is nothing to fit")

    fitted = fit_probe(
        train_matrix,
        train_truth,
        validation_features=validation_matrix if validation_matrix.shape[0] else None,
        validation_labels=validation_truth if validation_matrix.shape[0] else None,
        settings=settings,
    )
    convergence = fitted["convergence"]
    if settings.require_convergence and not convergence["converged"]:
        raise RuntimeError(
            "the probe's optimiser did not converge, so its score cannot be told apart from an "
            "underfitted one.\n"
            f"max_iter={convergence['max_iter']}, worst cross-validation fold "
            f"{convergence['max_fold_iterations']}, final refit {convergence['refit_iterations']}, "
            f"{convergence['convergence_warnings']} ConvergenceWarning(s).\n"
            "Raise max_iter -- ORA's own few-shot probe uses 500 where this path uses scikit-learn's "
            "100 -- and record that the arms differ in iteration budget, or pass "
            "require_convergence=false having read the numbers above."
        )

    train_prevalence = float(train_truth.mean())
    train_score = score_report(
        train_truth, fitted["train_probabilities"], train_prevalence=train_prevalence, name="train"
    )
    validation_score = None
    if validation_matrix.shape[0]:
        validation_probabilities = apply_probe(
            validation_matrix, fitted["coefficients"], fitted["intercept"]
        )
        validation_score = score_report(
            validation_truth,
            validation_probabilities,
            train_prevalence=train_prevalence,
            name="validation",
        )

    payload = Path(destination) / PROBE_DIR
    payload.mkdir(parents=True, exist_ok=True)
    np.savez(
        payload / COEFFICIENTS_FILE,
        coefficients=fitted["coefficients"],
        intercept=np.array([fitted["intercept"]], dtype=np.float64),
        classes=np.array([False, True]),
    )

    # Protocol condition 2, enforced on keys rather than on split names. `predict` refuses if the
    # evaluation index meets any of these. A split called `held_out` that in fact holds training
    # subjects would defeat a name check and not this one.
    fitting_keys = pl.concat(
        [
            train_keys.select("subject_id", "prediction_time_ns").with_columns(
                pl.lit("fit").alias("role")
            ),
            validation_keys.select("subject_id", "prediction_time_ns").with_columns(
                pl.lit("selection" if settings.regularisation_selection == "validation_split" else "report")
                .alias("role")
            ),
        ],
        how="vertical",
    )
    fitting_keys.write_parquet(payload / FITTING_KEYS_FILE)

    # If the fitting cohort was made smaller, say exactly WHICH rows left, not just how many.
    #
    # `drop` is a deliberate override of a refusal, so the artifact has to carry enough for someone
    # to reproduce the decision -- a count says the cohort shrank, the keys say whose row went and
    # let it be checked against the other arm's. MOTOR-FT has no equivalent: its
    # `SupervisedSettings.uncovered_key_policy` is declared, documented and digest-recorded but
    # never read [measured, origin/model/02_09_motor_ft @ 90c2024: the only reader is
    # `Predict.execute`], so its supervised stage cannot report a label it never counted.
    dropped = pl.concat(
        [
            train_uncovered.select("subject_id", "prediction_time").with_columns(
                pl.lit("train").alias("role")
            ),
            validation_uncovered.select("subject_id", "prediction_time").with_columns(
                pl.lit("validation").alias("role")
            ),
        ],
        how="vertical",
    )
    if dropped.height:
        dropped.write_parquet(payload / UNCOVERED_KEYS_FILE)

    # The four fields every ora-stack sibling records, under their names, so one analysis script
    # reads all four arms. Ported from motor_cp/commands.py:415-418 and meds_ora/commands.py:410-413
    # rather than designed; MOTOR-FT and this port were the only two on this stack carrying
    # `requested_` without `covered_`, which made it a regression against three siblings.
    #
    # **A refusal is not instrumentation, and that is the point of these.** The coverage check lives
    # in the failure path: it is why this stage refuses, and a run that PASSES it recorded nothing
    # about coverage at all -- so the check that catches the problem cannot support the claim the
    # ablation rests on, that both arms fitted the same rows. `requested_` is the trap in miniature:
    # it names what was asked for and will be read as what was used. (meds-model-cluster's point,
    # routed through meds-model-master.)
    coverage = {
        "requested_train_labels": int(train_labels.height),
        "covered_train_labels": int(train_keys.height),
        "uncovered_train_labels": int(train_uncovered.height),
        "uncovered_key_policy": settings.uncovered_key_policy,
        "unreachable_key_policy": settings.unreachable_key_policy,
    }
    probe_metadata = {
        **coverage,
        "requested_validation_labels": int(validation_labels.height),
        "covered_validation_labels": int(validation_keys.height),
        "uncovered_validation_labels": int(validation_uncovered.height),
        "feature_dim": int(train_matrix.shape[1]),
        "train_prevalence": train_prevalence,
        "train_splits": list(settings.train_splits),
        "validation_splits": list(settings.validation_splits),
        "selection": fitted["selection"],
        "convergence": convergence,
        "closed_form_max_abs_delta": fitted["closed_form_max_abs_delta"],
        "estimator": {
            "class": "sklearn.linear_model.LogisticRegressionCV",
            # The readout IS scikit-learn, so its version is part of the model rather than part of
            # the environment. runtime_info records the whole resolved distribution set; this is
            # here so a reader of probe.json alone still has it.
            "sklearn_version": _sklearn_version(),
            "n_cs": settings.n_cs,
            "cv_folds": settings.cv_folds,
            "scoring": settings.scoring,
            "penalty": settings.penalty,
            "solver": settings.solver,
            "max_iter": settings.max_iter,
            "random_state": settings.random_state,
            "standardization": fitted["standardization"],
            **fitted["estimator_provenance"],
        },
        "library_warnings": fitted["library_warnings"],
        "scores": {"train": train_score, "validation": validation_score},
        "inference_dir": str(Path(inference_dir).resolve()),
        # Protocol condition 3's other half. The digest above says WHICH weights produced the
        # representations; this says which representation STORE the coefficients were fitted to, so
        # `predict` can refuse a store that has been rebuilt since. A re-run `infer` -- a preempted
        # job requeued, a changed observation_window, a different checkpoint of the same
        # architecture -- produces a matrix of the same width, and applying these coefficients to it
        # would raise nothing and return a plausible wrong number for every key.
        "inference_identity": inference_identity(metadata, train_matrix.shape[1]),
        "backbone_checkpoint": metadata.get("backbone_checkpoint"),
        "pretrained_model_dir": metadata.get("pretrained_model_dir"),
        "observation_window": metadata.get("observation_window"),
        "tokenizer_digest": metadata.get("tokenizer_digest"),
        "feature_semantics": metadata.get("feature_semantics"),
        "position_rule": metadata.get("position_rule"),
        "uncovered": {
            "keys_file": UNCOVERED_KEYS_FILE if dropped.height else None,
            "fitted_rows": int(train_matrix.shape[0]),
            "note": "covered_train_labels and fitted_rows are the same number and mean the cohort "
            "the probe was actually fitted on, after deduplicating overlapping windows to one row "
            "per label. MOTOR-FT's finetune trains on every emitted POSITION, so where windows "
            "overlap its effective training set is LARGER than its label count while this one "
            "equals it -- the two arms' fitting cohorts are not identical when windows overlap, and "
            "infer's duplicates block measures that difference per task.",
        },
    }
    io.write_json(payload / METADATA_FILE, probe_metadata)

    return {
        "runtime": backend.runtime_info(),
        "selection": fitted["selection"],
        "convergence": convergence,
        "scores": probe_metadata["scores"],
        "estimator": probe_metadata["estimator"],
        "library_warnings": fitted["library_warnings"],
        "feature_dim": probe_metadata["feature_dim"],
        "train_prevalence": train_prevalence,
        "backbone_checkpoint": metadata.get("backbone_checkpoint"),
        "encoder_load": metadata.get("encoder_load"),
        "inference_dir": probe_metadata["inference_dir"],
        **coverage,
        "requested_validation_labels": int(validation_labels.height),
        "covered_validation_labels": int(validation_keys.height),
        "uncovered_validation_labels": int(validation_uncovered.height),
        "uncovered": probe_metadata["uncovered"],
        "closed_form_max_abs_delta": fitted["closed_form_max_abs_delta"],
        "work": {
            "train_labels": int(train_labels.height),
            "validation_labels": int(validation_labels.height),
            "covered_train_labels": int(train_keys.height),
            "uncovered_train_labels": int(train_uncovered.height),
            "feature_dim": int(train_matrix.shape[1]),
            "c_grid_size": settings.n_cs,
            "cv_folds": settings.cv_folds,
        },
    }



def inference_identity(metadata: dict[str, Any], feature_dim: int) -> dict[str, Any]:
    """What must still be true of the representation store when `predict` reads it."""
    checkpoint = metadata.get("backbone_checkpoint") or {}
    return {
        "rows": metadata.get("rows"),
        "feature_dim": feature_dim,
        "backbone_checkpoint_sha256": checkpoint.get("sha256"),
        "tokenizer_digest": metadata.get("tokenizer_digest"),
        "observation_window": metadata.get("observation_window"),
    }


def assert_same_inference_artifact(recorded: dict[str, Any] | None, present: dict[str, Any]) -> dict[str, Any]:
    """Refuse to score features that are not the features the probe was fitted to.

    Absent on a model published before this check existed: then it is reported as unverified rather
    than silently treated as verified, because "no record" and "matches" must not read the same.
    """
    if not recorded:
        return {
            "verified": False,
            "reason": "this supervised model records no inference_identity; it predates the check, "
            "so the representation store it was fitted to cannot be confirmed",
        }
    differing = {
        key: {"at_fit_time": recorded.get(key), "now": present.get(key)}
        for key in recorded
        if recorded.get(key) != present.get(key)
    }
    if differing:
        raise RuntimeError(
            "the representation store at the recorded path is not the one this probe was fitted to.\n"
            f"{differing}\n"
            "Applying these coefficients to a rebuilt matrix of the same width raises nothing and "
            "returns a plausible wrong number for every key. Re-run supervised_train against this "
            "inference artifact, or point predict at the original with input_inference_dir=<path>."
        )
    return {"verified": True, **recorded}


# ------------------------------------------------------------------------------------- predict


def load_probe(model_dir: Path):
    """``(coefficients, intercept, metadata)`` from a published supervised model artifact."""
    import numpy as np

    payload = Path(model_dir) / PROBE_DIR
    stored = np.load(payload / COEFFICIENTS_FILE)
    metadata = json.loads((payload / METADATA_FILE).read_text())
    coefficients = np.asarray(stored["coefficients"], dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(stored["intercept"]).reshape(-1)[0])
    if coefficients.shape[0] != int(metadata["feature_dim"]):
        raise RuntimeError(
            f"the published coefficient vector has {coefficients.shape[0]} entries but the metadata "
            f"records feature_dim {metadata['feature_dim']}"
        )
    return coefficients, intercept, metadata


def assert_no_fitting_keys(model_dir: Path, requested) -> dict[str, Any]:
    """**Protocol condition 2, checked rather than declared.**

    Refuse to score any key the probe was fitted or selected on. This is a key-level check, not a
    split-name check: the question "did the regularisation get selected on the data being scored"
    has a definite answer in terms of keys, and a mislabelled split directory would pass a name
    check and fail this one.
    """
    import polars as pl

    payload = Path(model_dir) / PROBE_DIR / FITTING_KEYS_FILE
    if not payload.is_file():
        raise RuntimeError(
            f"{payload} is missing, so this prediction cannot show that the probe was not fitted on "
            "the rows it is about to score. Re-run supervised_train."
        )
    fitting = pl.read_parquet(payload)
    overlap = requested.join(fitting, on=["subject_id", "prediction_time_ns"], how="inner")
    if overlap.height:
        roles = sorted(set(overlap["role"].to_list()))
        raise RuntimeError(
            f"{overlap.height} of {requested.height} requested evaluation keys were used to "
            f"{'/'.join(roles)} the probe. Scoring them would report a fitted model on its own "
            "fitting data, and -- when the regularisation was selected on them -- would make this "
            "arm unable to test the very hypothesis it exists for.\n"
            f"First: {overlap.head(3).to_dicts()}"
        )
    return {
        "fitting_keys": int(fitting.height),
        "fit_keys": int(fitting.filter(pl.col("role") == "fit").height),
        "selection_keys": int(fitting.filter(pl.col("role") == "selection").height),
        "report_only_keys": int(fitting.filter(pl.col("role") == "report").height),
        "evaluation_keys_overlapping": 0,
        "basis": "key-level intersection with the exact rows supervised_train fitted and selected on",
    }


def run_predict(
    *,
    model_dir: Path,
    requested_labels,
    destination: Path,
    settings,
    inference_dir: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Apply the fitted probe to the requested evaluation index.

    Returns ``(covered, uncovered, summary)``: the requested keys that received a probability, the
    requested keys that did not, and what the run measured. Deciding what happens to the second is
    ``predict``'s job, not this function's.
    """
    import polars as pl

    from . import _backend as backend

    coefficients, intercept, metadata = load_probe(model_dir)
    convergence = metadata.get("convergence") or {}
    if not convergence.get("converged") and not settings.allow_unconverged:
        raise RuntimeError(
            "the probe this prediction would come from never converged, so its score cannot be told "
            "apart from an underfitted one.\n"
            f"{convergence.get('rule', 'supervised_train recorded no convergence report')}: "
            f"max_iter {convergence.get('max_iter')}, worst fold "
            f"{convergence.get('max_fold_iterations')}, refit {convergence.get('refit_iterations')}.\n"
            "Raise max_iter and re-run supervised_train, or pass allow_unconverged=true -- which is "
            "recorded in this manifest, so an underfitted score cannot reach a results surface "
            "without someone having written that down."
        )

    recorded_dir = Path(metadata["inference_dir"])
    inference_dir = Path(inference_dir) if inference_dir is not None else recorded_dir
    if not inference_dir.is_dir():
        raise RuntimeError(
            f"predict cannot find the representations at {inference_dir}"
            + ("" if inference_dir == recorded_dir else f" (supervised_train recorded {recorded_dir})")
            + ".\nIf that path has moved, pass input_inference_dir=<the inference artifact>; predict "
            "then checks it is the same store the probe was fitted to rather than trusting the path."
        )
    index, features, inference_metadata = emb.read_embeddings(inference_dir)
    identity = assert_same_inference_artifact(
        metadata.get("inference_identity"),
        inference_identity(inference_metadata, int(features.shape[1])),
    )

    keys = _keys_ns(requested_labels.select("subject_id", "prediction_time"))
    leakage = assert_no_fitting_keys(model_dir, keys.select("subject_id", "prediction_time_ns"))

    # `asof` here is the rule `supervised_train` offers under the same name: a key no position was
    # matched to exactly is scored from the latest position of its subject at or before its
    # prediction time. Without it a probe fitted with `asof` would be evaluated under a stricter rule
    # than it was fitted under, and the gap is not small: an hourly task has many prediction times
    # between two events, and only one of them is matched exactly.
    asof = settings.uncovered_key_policy == "asof"
    covered_keys, matrix, uncovered = emb.select_representations(
        index,
        features,
        keys.select("subject_id", "prediction_time_ns", "prediction_time"),
        fallback="asof" if asof else "none",
    )
    exact = keys.join(
        index.select("subject_id", "prediction_time_ns").unique(),
        on=["subject_id", "prediction_time_ns"],
        how="semi",
    ).height
    probabilities = apply_probe(matrix, coefficients, intercept)
    covered = covered_keys.with_columns(pl.Series("probability", probabilities, dtype=pl.Float64))

    # The per-position output, before selection, with the probability each position would have
    # produced. This is the only place the duplicate windows are visible -- once a key has one
    # probability, nothing downstream can show that it had three -- and it is where the source's
    # rule can finally be compared on the quantity that matters.
    #
    # **Restricted to the requested cohort.** `infer` is deliberately run over the whole label
    # directory, so the artifact holds train and tuning positions too; computing the duplicate
    # report over all of them would give this stage's `raw_rows`, `duplicated_keys` and
    # `probability_spread` a denominator three times MOTOR-FT's, whose batches are built from the
    # requested keys only. Two identically-named fields describing different cohorts is exactly the
    # comparison error this project keeps meeting.
    cohort = index.join(
        keys.select("subject_id", "prediction_time_ns"),
        on=["subject_id", "prediction_time_ns"],
        how="semi",
    )
    cohort_rows = cohort["row_order"].to_numpy().astype("int64")
    cohort_probabilities = apply_probe(features[cohort_rows, :], coefficients, intercept)
    raw = cohort.with_columns(pl.Series("probability", cohort_probabilities, dtype=pl.Float64))
    raw.write_ipc(Path(destination) / RAW_PREDICTIONS_FILE)
    selected = dedup_module.select_best(raw)
    duplicates = dedup_module.duplicate_report(raw)
    agreement = dedup_module.compare_with_source_rule(
        raw, keys.select("subject_id", "prediction_time_ns"), selected
    )

    summary = {
        "runtime": backend.runtime_info(),
        "duplicates": duplicates,
        "dedup_agreement": agreement,
        "fitting_key_check": leakage,
        "inference_identity_check": identity,
        "convergence": convergence,
        "selection": metadata.get("selection"),
        "scores_at_fit_time": metadata.get("scores"),
        "estimator": metadata.get("estimator"),
        "train_prevalence": metadata.get("train_prevalence"),
        "backbone_checkpoint": metadata.get("backbone_checkpoint"),
        "observation_window": metadata.get("observation_window"),
        "tokenizer_digest": metadata.get("tokenizer_digest"),
        "inference_dir": str(inference_dir.resolve()),
        "inference_dir_recorded_at_fit_time": str(recorded_dir),
        "inference_rows": int(index.height),
        "scored_positions": int(raw.height),
        "feature_dim": int(features.shape[1]),
        "position_rule": inference_metadata.get("position_rule"),
        "exactly_matched_keys": int(exact),
        "asof_rescued_keys": int(covered.height - exact) if asof else 0,
        "raw_positions_file": RAW_PREDICTIONS_FILE,
        "gpu": backend.gpu_measurements("cpu"),
    }
    return covered, uncovered, summary
