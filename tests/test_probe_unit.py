# Ported from florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c tests/test_probe_unit.py (imports rewritten to the motor package). MIT.
"""The probe's own decisions, and the pretraining settings it inherits, tested without a GPU.

Four things live here. The **convergence rule**, because it is what stands between "the readout does
not explain the gap" and "the probe was underfitted", and it has to be able to say the second -- the
exact counterpart of MOTOR-FT's plateau rule, on the other side of the comparison. The **estimator's
identity**, because ORA specifies it by omission (``LogisticRegressionCV(scoring='roc_auc')`` and
nothing else), so every other value is a scikit-learn default that could move underneath this port.
The **family filter reconciliation** and **pretraining settings**, inherited unchanged from MOTOR-FT
because the two arms must pretrain identically. And **settings construction**, because a
hyperparameter that is silently ignored produces a plausible run of the wrong model.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from motor import _backend as backend
from motor import _sources
from motor import config as cfg

PRESETS = Path(cfg.__file__).parent / "presets"
_GROUPS = {
    "preprocess_data": cfg.PreprocessSettings,
    "pretrain": cfg.PretrainSettings,
    "infer": cfg.EmbeddingsSettings,
    "supervised_train": cfg.ProbeSettings,
    "predict": cfg.ProbePredictSettings,
}


def _build(command, overrides):
    """The old per-command settings, now one config group each."""
    settings = _GROUPS[command](**overrides)
    settings.validate()
    return settings
from motor import _probe as probe
from motor._backend import stop_reason as backend_stop


# ----------------------------------------------------------------------------------- the readout


def _fit(y, *, dimension=4, rows=200, seed=0, **overrides):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, dimension))
    features[:, 0] += np.where(np.asarray(y), 2.0, -2.0)
    settings = _build("supervised_train", overrides)
    return probe.fit_probe(
        features,
        np.asarray(y, dtype=np.int64),
        validation_features=None,
        validation_labels=None,
        settings=settings,
    )


def _alternating(rows=200):
    return np.arange(rows) % 2


def test_the_estimator_is_the_sources_and_every_default_is_written_down():
    """`linear_probe.py` passes one argument. The other seven are scikit-learn's, and a scikit-learn
    release that changed one would change this model silently."""
    settings = _build("supervised_train", {})
    assert settings.scoring == "roc_auc"
    assert settings.n_cs == 10
    assert settings.cv_folds == 5
    assert settings.penalty == "l2"
    assert settings.solver == "lbfgs"
    assert settings.random_state is None, "linear_probe.py passes none"
    # The one value this port does NOT take from the source, declared with its reason in
    # PROBE_ESTIMATOR, which every step summary carries under source.estimator.
    assert settings.max_iter == 1000
    reason = _sources.PROBE_ESTIMATOR["not_relied_on"]["max_iter"]
    assert "1000" in reason and "100" in reason, "the reason has to travel with the number"
    assert "max_iter" not in _sources.PROBE_ESTIMATOR["sklearn_defaults_relied_on"]
    assert _sources.PROBE_ESTIMATOR["explicit_in_source"] == {"scoring": "roc_auc"}
    assert _sources.PROBE_ESTIMATOR["sklearn_defaults_relied_on"]["Cs"] == 10


def test_the_c_grid_is_the_estimators_own():
    """``Cs=10`` means ten values on ``logspace(-4, 4)``, not ten arbitrary ones."""
    grid = probe._c_grid(10)
    assert len(grid) == 10
    assert grid[0] == pytest.approx(1e-4)
    assert grid[-1] == pytest.approx(1e4)


def test_the_seed_is_inert_for_this_estimator_rather_than_assumed_to_be():
    """`linear_probe.py` passes no ``random_state`` and `few_shot_motor.py` passes one.

    That difference is only harmless because ``lbfgs`` is deterministic and the default
    ``StratifiedKFold`` does not shuffle. Asserted by fitting both ways and comparing coefficients,
    because "it should not matter" is exactly the kind of claim that is true until a solver default
    changes.
    """
    y = _alternating()
    without = _fit(y, random_state=None)
    with_seed = _fit(y, random_state=42)
    assert np.allclose(without["coefficients"], with_seed["coefficients"])
    assert without["intercept"] == pytest.approx(with_seed["intercept"])


def test_the_closed_form_reproduces_the_estimator():
    """`predict` applies a coefficient vector, not a pickled estimator. If the two ever diverged,
    every published number would be from a model nothing had validated."""
    fitted = _fit(_alternating())
    assert fitted["closed_form_max_abs_delta"] < probe.CLOSED_FORM_TOLERANCE
    rng = np.random.default_rng(1)
    unseen = rng.normal(size=(50, 4))
    assert np.allclose(
        probe.apply_probe(unseen, fitted["coefficients"], fitted["intercept"]),
        fitted["model"].predict_proba(unseen)[:, 1],
        atol=probe.CLOSED_FORM_TOLERANCE,
    )


def test_the_closed_form_is_computed_in_chunks_and_agrees_with_one_pass():
    """The chunking exists so a full-extract inference matrix is not copied to float64 at once. It
    is also the kind of thing that silently drops the tail of the last block."""
    rng = np.random.default_rng(2)
    rows = 3 * 65_536 + 7
    weights = rng.normal(size=3)
    features = rng.normal(size=(rows, 3)).astype("float32")
    chunked = probe.apply_probe(features, weights, 0.25)
    assert chunked.shape == (rows,)
    reference = 1.0 / (1.0 + np.exp(-(features.astype(np.float64) @ weights + 0.25)))
    assert np.allclose(chunked, reference)


def test_a_converged_fit_is_reported_as_converged():
    fitted = _fit(_alternating())
    assert fitted["convergence"]["converged"] is True
    assert fitted["convergence"]["max_fold_iterations"] < fitted["convergence"]["max_iter"]
    assert fitted["convergence"]["refit_iterations"] < fitted["convergence"]["max_iter"]


def test_hitting_the_iteration_cap_is_reported_as_not_converged():
    """The failure this gate exists for. ORA's own few-shot probe raises max_iter to 500."""
    fitted = _fit(_alternating(), max_iter=1)
    convergence = fitted["convergence"]
    assert convergence["converged"] is False
    assert convergence["fold_iterations_at_cap"] > 0 or convergence["refit_iterations"] >= 1


def test_the_convergence_report_names_the_refit_separately():
    """``LogisticRegressionCV.n_iter_`` covers the folds only; the refit at the selected C is not in
    it, and the refit is the model that gets published.

    The independent refit is not expected to be bit-identical -- ``LogisticRegressionCV`` warm-starts
    along the regularisation path where a fresh ``LogisticRegression`` starts from zero, and the
    measured gap is ~5e-4 absolute on this fixture. What would be a finding is a *large* one, so the
    bound is relative to the coefficient scale.
    """
    fitted = _fit(_alternating())
    convergence = fitted["convergence"]
    assert convergence["refit_iterations"] >= 1
    assert convergence["independent_refit_relative_coefficient_delta"] < 0.01, (
        "an independently refit LogisticRegression at the selected C should land within a solver "
        "tolerance of the estimator's own refit; a large delta means the published coefficients are "
        "not the model this report describes"
    )


def test_a_single_class_fitting_split_is_refused_rather_than_scored():
    with pytest.raises(RuntimeError, match="single-class"):
        _fit(np.zeros(200, dtype=np.int64))


def test_too_few_minority_examples_for_the_folds_is_refused_with_the_reason():
    y = np.zeros(200, dtype=np.int64)
    y[:3] = 1
    with pytest.raises(RuntimeError, match="stratified"):
        _fit(y)


def test_an_unknown_selection_mode_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="regularisation_selection must be 'internal_cv' or 'validation_split'"):
        _fit(_alternating(), regularisation_selection="held_out")


# ------------------------------------------------------------------------------- score reporting


def test_the_base_rate_is_named_rather_than_implied():
    """MOTOR-FT reports "27.8% below the base rate" using the TRAIN prevalence as the constant. The
    own-prevalence entropy is a different, always-smaller denominator, so a reduction quoted without
    its base rate cannot be compared across arms."""
    truth = np.array([1] * 30 + [0] * 70)
    probabilities = np.full(100, 0.3)
    report = probe.score_report(truth, probabilities, train_prevalence=0.5, name="validation")
    assert report["base_rate_log_loss_own_prevalence"] < report["base_rate_log_loss_train_prevalence"]
    assert report["reduction_vs_train_prevalence"] > report["reduction_vs_own_prevalence"]
    assert report["prevalence"] == pytest.approx(0.30)


def test_the_base_rate_reproduces_motor_fts_published_number():
    """MOTOR-FT: train prevalence 0.3772 -> base-rate log-loss 0.6627, and 0.4785 is 27.8% below it.

    Recomputed here so the two arms' "reduction below base rate" figures are known to be the same
    quantity rather than assumed to be. [transcribed from MOTOR-FT's IMPLEMENTATION_REPORT.md]
    """
    prevalence = 0.3772
    truth = np.array([1] * 3772 + [0] * 6228)
    report = probe.score_report(
        truth, np.full(truth.size, 0.5), train_prevalence=prevalence, name="check"
    )
    assert report["base_rate_log_loss_train_prevalence"] == pytest.approx(0.6627, abs=5e-4)
    assert 1.0 - 0.4785 / report["base_rate_log_loss_train_prevalence"] == pytest.approx(0.278, abs=1e-3)


def test_a_single_class_split_reports_no_auroc_rather_than_zero():
    report = probe.score_report(
        np.ones(10, dtype=np.int64), np.full(10, 0.7), train_prevalence=0.5, name="degenerate"
    )
    assert report["auroc"] is None


# ------------------------------------------------------------------------- MOTOR family filter


def _reconcile(monkeypatch, *, active: bool, requested, vocabulary):
    monkeypatch.setattr(
        backend,
        "survival_family_filter_is_active",
        lambda: {"active": active, "probe_code": "LAB//p", "control_code": "DX//c", "basis": "stub"},
    )
    return backend.reconcile_survival_family_filter(requested, vocabulary_codes=vocabulary)


VOCABULARY = [
    "LAB//50912//mg/dL",
    "MEDICATION//1234",
    "INFUSION_START//9",
    "INFUSION_END//9",
    "DIAGNOSIS//ICD//10//A0100",
    "PROCEDURE//0016070",
    "MEDS_BIRTH",
]


def test_a_filtering_build_needs_no_codes_to_skip(monkeypatch):
    report = _reconcile(
        monkeypatch, active=True, requested=_sources.OPTIONAL_EXCLUDED_CODE_FAMILIES, vocabulary=VOCABULARY
    )
    assert report["codes_added_to_skip"] == []
    assert report["applied_by"] == "installed MOTOR_SurvivalCalculator"


def test_the_pinned_build_gets_the_families_expanded_when_asked(monkeypatch):
    report = _reconcile(
        monkeypatch, active=False, requested=_sources.OPTIONAL_EXCLUDED_CODE_FAMILIES, vocabulary=VOCABULARY
    )
    assert report["codes_added_to_skip"] == [
        "INFUSION_END//9",
        "INFUSION_START//9",
        "LAB//50912//mg/dL",
        "MEDICATION//1234",
    ]
    assert report["applied_by"] == "codes_to_skip"
    for kept in ("DIAGNOSIS//ICD//10//A0100", "PROCEDURE//0016070", "MEDS_BIRTH"):
        assert kept not in report["codes_added_to_skip"]


def test_asking_for_no_filter_on_a_filtering_build_is_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="no argument turns it off"):
        _reconcile(monkeypatch, active=True, requested=(), vocabulary=VOCABULARY)


def test_the_pinned_builds_own_behaviour_is_the_default(monkeypatch):
    report = _reconcile(monkeypatch, active=False, requested=(), vocabulary=VOCABULARY)
    assert report["codes_added_to_skip"] == []
    assert report["library_filter_active"] is False


# ---------------------------------------------------------------------------------------- device


def test_cpu_forces_use_cpu_and_disables_bf16():
    arguments = {"bf16": True}
    note = backend.apply_device(arguments, "cpu")
    assert arguments["use_cpu"] is True
    assert arguments["bf16"] is False
    assert note["bf16_disabled"]


def test_an_unknown_device_is_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="expected 'auto', 'cpu' or 'cuda"):
        backend.apply_device({"bf16": False}, "gpu0")


# ------------------------------------------------------------------------------- stopping reason


def _stop(**kw):
    base = dict(steps_run=100, step_budget=100, epochs_run=10.0, epoch_budget=10.0,
                max_steps_setting=-1, patience_counter=0, patience=3)
    return backend_stop(**{**base, **kw})


def test_a_step_capped_run_is_not_early_stopping():
    r = _stop(steps_run=60, step_budget=60, epochs_run=1.05, epoch_budget=20.0, max_steps_setting=60)
    assert r["reason"] == "max_steps"
    assert r["early_stopping_fired"] is False


def test_early_stopping_is_read_from_the_callbacks_own_counter():
    r = _stop(steps_run=40, step_budget=100, epochs_run=4.0, patience_counter=3, patience=3)
    assert r["reason"] == "early_stopping"


def test_early_stopping_records_that_it_truncated_the_anneal():
    """**Protocol condition 4, at its source.**

    MOTOR-LP inherits MOTOR-FT's backbone, which stopped at epoch 11 of a 20-epoch LINEAR schedule
    and so never received the low-LR tail of its own anneal. ``epochs_run: 11`` beside
    ``epoch_budget: 20`` does not say that unless the reader already knows how the scheduler is
    configured. Values are phase 1's, measured: NWICU pretrain 116644.
    """
    stopped = backend_stop(
        steps_run=40975, step_budget=74500, epochs_run=11.0, epoch_budget=20.0,
        max_steps_setting=0, patience_counter=3, patience=3, lr_at_stop=4.57e-6,
    )
    assert stopped["reason"] == "early_stopping"
    assert stopped["anneal_truncated"] is True
    assert stopped["schedule_completed_fraction"] == pytest.approx(0.55, abs=0.01)

    finished = backend_stop(
        steps_run=74500, step_budget=74500, epochs_run=20.0, epoch_budget=20.0,
        max_steps_setting=0, patience_counter=0, patience=3, lr_at_stop=0.0,
    )
    assert finished["anneal_truncated"] is False


# ----------------------------------------------------------------------------- work-block seams


# ---------------------------------------------------------------------------------- gpu reporting


def test_a_cpu_run_reports_no_gpu_measurement_and_says_why():
    block = backend.gpu_measurements("cpu")
    assert block["peak_allocated_bytes"] is None
    assert "not a GPU" in block["source"] and "cpu" in block["source"]


def test_predict_never_claims_a_gpu():
    """This stage is a matrix product. A manifest saying otherwise would be the wrong kind of
    surprising."""
    assert 'gpu_measurements("cpu")' in inspect.getsource(probe.run_predict)


# -------------------------------------------------------------------------------------- settings


def test_the_presets_publish_an_unconverged_probe_and_record_it():
    """Since 0.1.3 both presets standardise, raise max_iter to 5000 and publish an unconverged probe
    (recorded in the summaries); the package defaults keep the source's raw features and the gate."""
    for preset in ("demo_True.yaml", "demo_False.yaml"):
        loaded = cfg.MOTORConfig.from_file(PRESETS / preset)
        assert loaded.probe == cfg.ProbeSettings(
            uncovered_key_policy="asof", unreachable_key_policy="drop", standardize=True, max_iter=5000,
            require_convergence=False,
        )
        assert loaded.probe_predict.allow_unconverged is True
    assert cfg.ProbeSettings().standardize is False and cfg.ProbeSettings().require_convergence is True


def test_production_defaults_gate_on_convergence_at_both_ends():
    assert _build("supervised_train", {}).require_convergence is True
    assert _build("predict", {}).allow_unconverged is False


def test_the_pretraining_half_matches_motor_fts_settings():
    """Read out of prepare.py / pretrain.py at the pinned commit, and identical to MOTOR-FT's.
    A drift here means the two arms no longer share a backbone even in principle."""
    preprocess = _build("preprocess_data", {})
    assert (preprocess.vocab_size, preprocess.num_tasks, preprocess.num_bins) == (16384, 8192, 8)
    assert preprocess.final_layer_size == 512
    assert preprocess.min_fraction == 1 / 1000
    assert preprocess.num_numeric == 1000
    assert preprocess.tokens_per_batch == 8192
    assert preprocess.min_subjects_per_batch == 1
    assert preprocess.val_min_subjects_per_batch == 1
    assert preprocess.pretrain_splits == ("train",)
    assert preprocess.ontology == "flat"
    assert preprocess.motor_exclude_code_families == ()

    pretrain = _build("pretrain", {})
    assert (pretrain.n_layers, pretrain.hidden_size, pretrain.n_heads) == (11, 768, 12)
    assert (pretrain.intermediate_size, pretrain.attention_width) == (3072, 496)
    assert pretrain.learning_rate == 1e-5
    assert pretrain.weight_decay == 0.05
    assert pretrain.warmup_steps == 1000
    assert pretrain.adam_beta2 == 0.95
    assert pretrain.max_grad_norm == 1.0
    assert pretrain.save_total_limit == 10
    assert pretrain.bf16 is True
    assert pretrain.num_train_epochs == 20.0
    assert pretrain.early_stopping_patience == 3
    assert pretrain.early_stopping_threshold == 0.001


def test_infer_uses_the_same_context_window_as_motor_fts_supervised_stage():
    """8,192 both ways. MOTOR-FT gets there as 65,536/8 and this gets there as 8,192/1, so it looks
    like a difference and is not -- but a change to either would be one, silently."""
    settings = _build("infer", {})
    assert settings.tokens_per_batch // settings.min_subjects_per_batch == 8192
    assert 65536 // 8 == 8192


# ------------------------------------------------------- the estimator's defaults, in scikit-learn


def test_scikit_learns_defaults_are_still_the_ones_the_source_relies_on():
    """ORA specifies the readout by omission, so scikit-learn's defaults ARE the model.

    ``LogisticRegressionCV(scoring='roc_auc')`` passes one argument. If a scikit-learn release moved
    ``Cs``, ``cv``, ``max_iter``, the solver or ``refit``, this port would silently start fitting a
    different probe -- on a run that reports the same estimator name in its manifest. Checked against
    the installed signature rather than against a table in the report.
    """
    from sklearn.linear_model import LogisticRegressionCV

    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(LogisticRegressionCV.__init__).parameters.items()
    }
    assert defaults["Cs"] == 10
    assert defaults["cv"] is None, "cv=None is what makes it 5-fold StratifiedKFold"
    assert defaults["solver"] == "lbfgs"
    assert defaults["max_iter"] == 100
    assert defaults["refit"] is True, "refit=False would publish an average of fold models"
    assert defaults["class_weight"] is None
    assert defaults["fit_intercept"] is True
    recorded = _sources.PROBE_ESTIMATOR["sklearn_defaults_relied_on"]
    # max_iter is overridden (1000), so it is recorded under not_relied_on rather than here.
    for key in ("Cs", "solver", "refit", "class_weight", "fit_intercept"):
        assert recorded[key] == defaults[key], (
            f"config.PROBE_ESTIMATOR records {key}={recorded[key]!r} but scikit-learn's default is "
            f"{defaults[key]!r}; the manifest would describe a readout that is not the one that ran"
        )
    # `penalty` is the one that has already moved: scikit-learn 1.9 replaces it with the sentinel
    # 'deprecated' and expresses L2 through l1_ratio instead. Both regimes are accepted, and the
    # port stops passing the keyword in the second -- see `test_this_ports_construction_is_oras`,
    # which is what actually holds the estimator fixed.
    assert defaults["penalty"] in ("l2", "deprecated"), defaults["penalty"]


def test_the_default_cross_validator_is_five_fold_stratified_and_unshuffled():
    """The other half of `cv=None`. Shuffling would make the selection seed-dependent, which is why
    `random_state` being inert is checkable at all."""
    from sklearn.model_selection import StratifiedKFold

    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(StratifiedKFold.__init__).parameters.items()
    }
    assert defaults["n_splits"] == 5
    assert defaults["shuffle"] is False


def test_this_ports_construction_is_oras_bare_call():
    """**The assertion the whole readout claim rests on**, and the only one that survives a keyword
    moving underneath it.

    ``linear_probe.py`` writes ``LogisticRegressionCV(scoring='roc_auc')``. This port names every
    default so it can record them -- and naming them is exactly how a port drifts from its source
    while looking more careful than it is. So: fit ORA's literal call and this port's construction on
    the same data and require **identical coefficients**. A scikit-learn release that renames a
    parameter breaks the keyword assertions above and leaves this one true; a release that changes
    the model breaks this one, which is the direction that matters.
    """
    import warnings

    from sklearn.linear_model import LogisticRegressionCV

    y = _alternating()
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, 4))
    features[:, 0] += np.where(y, 2.0, -2.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = LogisticRegressionCV(scoring="roc_auc").fit(features, y)
    # max_iter=100 is the source's, passed explicitly here so this test isolates "the port builds
    # the same estimator" from "the port raises the iteration budget" -- which is a separate,
    # declared deviation with its own test. On this fixture lbfgs converges in single digits, so the
    # two questions do not interact; on MOTOR's representations they do.
    ours = _fit(y, max_iter=100)["model"]
    assert np.array_equal(theirs.coef_, ours.coef_), (
        "this port's LogisticRegressionCV does not reproduce ORA's bare "
        "LogisticRegressionCV(scoring='roc_auc') on identical data. One of the defaults named in "
        "ProbeSettings is no longer scikit-learn's, so the readout is not the source's."
    )
    assert np.array_equal(theirs.intercept_, ours.intercept_)
    assert float(theirs.C_[0]) == float(ours.C_[0])


def test_the_library_warnings_this_fit_produced_are_recorded():
    """scikit-learn 1.9 warns that `l1_ratios` and the fitted attributes THIS PORT READS both change
    in 1.10. A run whose artifact does not carry that gives a later reader nothing to notice."""
    fitted = _fit(_alternating())
    assert isinstance(fitted["library_warnings"], list)
    provenance = fitted["estimator_provenance"]
    assert provenance["sklearn_version"]
    assert provenance["passed"]["scoring"] == "roc_auc"
    assert provenance["passed"]["Cs"] == 10 and provenance["passed"]["cv"] == 5
    if not provenance["penalty_passed"]:
        assert provenance["penalty_note"]


# ---------------------------------------------------------------------------------- standardisation


def _badly_scaled(rows=400, seed=0):
    """Signal in a tiny-scale feature next to huge-scale noise: hard for lbfgs on raw features."""
    rng = np.random.default_rng(seed)
    y = np.arange(rows) % 2
    x = rng.normal(size=(rows, 6)) * np.array([1e-3, 1e3, 1e3, 1.0, 50.0, 1e2])
    x[:, 0] += np.where(y == 1, 2e-3, -2e-3)
    x[:, 5] = 7.0  # a constant feature
    return x, y


def test_standardised_probe_publishes_raw_space_coefficients_that_reproduce_the_scaled_fit():
    x, y = _badly_scaled()
    settings = _build("supervised_train", {"standardize": True, "max_iter": 5000})
    fitted = probe.fit_probe(x, y, validation_features=None, validation_labels=None, settings=settings)
    z = (x - x.mean(axis=0)) / np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
    np.testing.assert_allclose(
        probe.apply_probe(x, fitted["coefficients"], fitted["intercept"]),
        fitted["model"].predict_proba(z)[:, 1],
        atol=1e-9,
    )
    assert fitted["standardization"] == {
        "applied": True,
        "statistics_from": "the fitting matrix (train_splits), before cross-validation",
        "constant_features": 1,
    }
    assert fitted["convergence"]["converged"] is True


def test_standardisation_helps_where_the_raw_fit_does_not_converge():
    x, y = _badly_scaled()
    raw = probe.fit_probe(x, y, validation_features=None, validation_labels=None,
                          settings=_build("supervised_train", {"max_iter": 50}))
    scaled = probe.fit_probe(x, y, validation_features=None, validation_labels=None,
                             settings=_build("supervised_train", {"max_iter": 50, "standardize": True}))
    assert raw["convergence"]["converged"] is False
    assert scaled["convergence"]["converged"] is True
    assert raw["standardization"] == {"applied": False}


def test_validation_split_selection_scores_standardised_validation_features():
    x, y = _badly_scaled()
    settings = _build("supervised_train", {"standardize": True, "max_iter": 5000,
                                           "regularisation_selection": "validation_split"})
    fitted = probe.fit_probe(x[:300], y[:300], validation_features=x[300:], validation_labels=y[300:],
                             settings=settings)
    assert max(s for s in fitted["selection"]["validation_auroc_by_c"] if s is not None) > 0.9


def test_mean_cv_scores_reads_both_scikit_learn_layouts():
    """scores_ is a {class: (folds, Cs)} dict up to 1.9 and a (folds, l1_ratios, alphas) array from 1.10; both
    give the mean per C in Cs_ order (1.10: Cs_ == 1 / alphas_, same order, measured on 1.10.0)."""
    from motor._probe import _mean_cv_scores

    per_fold = np.array([[0.5, 0.7, 0.6], [0.7, 0.9, 0.8]])
    expected = per_fold.mean(axis=0)
    assert np.allclose(_mean_cv_scores({1: per_fold}), expected)
    assert np.allclose(_mean_cv_scores(per_fold[:, None, :]), expected)
    with pytest.raises(RuntimeError):
        _mean_cv_scores(np.zeros((2, 3, 3)))  # several l1 ratios: not the L2 probe this port fits


def test_scikit_learn_is_capped_below_the_release_that_moved_the_sources_defaults():
    import tomllib
    from pathlib import Path

    deps = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["dependencies"]
    assert any(d.replace(" ", "").startswith("scikit-learn") and "<1.10" in d for d in deps)


def test_a_run_stopped_by_its_time_budget_says_so():
    r = _stop(steps_run=4000, step_budget=960840, epochs_run=0.08, epoch_budget=20.0,
              time_budget_hours=40.0, time_budget_hit=True)
    assert r["reason"] == "time_budget"
    assert r["time_budget_hit"] is True and r["time_budget_hours"] == 40.0


def test_early_stopping_still_wins_over_a_time_budget_hit_on_the_same_step():
    r = _stop(steps_run=40, step_budget=100, epochs_run=4.0, patience_counter=3, patience=3, time_budget_hit=True)
    assert r["reason"] == "early_stopping"


def test_the_time_budget_evaluates_saves_and_stops_once_past_its_limit():
    import transformers

    now = [0.0]
    callback = backend.time_budget_callback(2.0, clock=lambda: now[0])
    args, state = None, transformers.TrainerState()
    callback.on_train_begin(args, state, transformers.TrainerControl())
    now[0] = 2 * 3600 - 1
    control = callback.on_step_end(args, state, transformers.TrainerControl())
    assert not (control.should_evaluate or control.should_save or control.should_training_stop)
    assert callback.hit is False
    now[0] = 2 * 3600
    control = callback.on_step_end(args, state, transformers.TrainerControl())
    assert control.should_evaluate and control.should_save and control.should_training_stop
    assert callback.hit is True


def test_no_time_budget_never_stops():
    import transformers

    now = [0.0]
    callback = backend.time_budget_callback(None, clock=lambda: now[0])
    callback.on_train_begin(None, transformers.TrainerState(), transformers.TrainerControl())
    now[0] = 1e9
    control = callback.on_step_end(None, transformers.TrainerState(), transformers.TrainerControl())
    assert not control.should_training_stop and callback.hit is False


def test_max_train_hours_must_be_positive():
    with pytest.raises(ValueError, match="max_train_hours"):
        cfg.PretrainSettings(max_train_hours=0).validate()
    cfg.PretrainSettings(max_train_hours=40).validate()


def test_the_full_preset_caps_training_at_40_hours():
    import yaml

    preset = yaml.safe_load((Path(cfg.__file__).parent / "presets" / "demo_False.yaml").read_text())
    assert preset["pretrain"] == {"max_train_hours": 40}
