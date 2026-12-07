# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/config.py
# and florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c src/motor_lp/config.py
# (source constants, target/feature semantics and the declared deviations). The settings dataclasses
# moved to motor.config; the old command-line settings parser and manifest helpers were removed
# because meds-algorithm core owns configuration loading, digests and manifests.
# Licensed under this package's MIT license.
"""Where every part of this algorithm comes from, and where it knowingly differs.

**Pretraining** (``preprocess_data``, ``pretrain``) runs ORA -- ``zilinjing/femr_chao_meds_v3`` at
``5adf7c6``, vendored as ``motor._ora`` with FEMR fixes 264eb13 and 37a9974 applied -- with
``loss_type="motor"``. Every default is read out of its ``prepare.py`` / ``pretrain.py``.

**Finetuning** (``train_finetune``, ``predict_finetune``) is ported from the same repository's
``original`` branch at ``9697ce7e``, ``src/femr/omop_meds_tutorial/finetune_script/``. ``main`` has no
MOTOR finetuning path; its downstream evaluation is linear probing throughout.

**Probing** (``infer_embeddings``, ``train_probe``, ``predict_probe``) is ORA ``main``'s own default
readout: ``generate_features.py`` then ``linear_probe.py``'s ``LogisticRegressionCV(scoring="roc_auc")``.
"""

from __future__ import annotations

from typing import Any

ORA_REPOSITORY = "https://github.com/zilinjing/femr_chao_meds_v3"
ORA_BRANCH = "main"
ORA_COMMIT = "5adf7c6428a61538ff498075954165b8de978b3c"
#: ORA's static distribution version; it identifies no commit, which is why the commit is recorded.
ORA_DISTRIBUTION_VERSION = "0.2.0"
ORA_PACKAGE = "motor._ora"
#: FEMR fixes from som-shahlab/femr main (not in any FEMR release) applied to the vendored copy.
FEMR_FIXES = (
    {"commit": "264eb13", "file": "motor/_ora/models/processor.py",
     "change": "convert_dataset: num_proc // 4 -> (num_proc + 3) // 4"},
    {"commit": "37a9974", "file": "motor/_ora/models/tasks/motor.py",
     "change": "MOTOR_Task.add_event: actually_add=False early return moved after the time-to-event lookup"},
)

#: ``pretrain.py --loss_type``. ``FEMRModel.create_task_head`` dispatches on it.
LOSS_TYPE = "motor"
#: The parameterless head used when the encoder is read out (probe) or wrapped (finetune).
FEATURE_LOSS_TYPE = "labeled_subjects"

FINETUNE_REPOSITORY = ORA_REPOSITORY
FINETUNE_BRANCH = "original"
FINETUNE_COMMIT = "9697ce7e4afb4e82ec364c95aa360105ffbbaa34"
FINETUNE_SOURCE_FILES = (
    "src/femr/omop_meds_tutorial/finetune_script/finetuning.py",
    "src/femr/omop_meds_tutorial/finetune_script/task_local.py",
    "src/femr/omop_meds_tutorial/finetune_script/dedup.py",
    "src/femr/omop_meds_tutorial/finetune_script/run_motor_finetune.sh",
)

PROBE_SOURCE_FILES = (
    "src/ora/omop_meds_tutorial/evaluation/classification_tte/linear_probe.py",
    "src/ora/omop_meds_tutorial/evaluation/classification_tte/run.sh",
    "src/ora/omop_meds_tutorial/evaluation/common/generate_features.py",
    "src/ora/featurizers/core.py",
    "src/ora/models/architecture/embedding.py",
)

PORTS = {
    "finetune": "https://github.com/florian6973/meds-model-motor-ft @ 9c250136eb4caeff233152b43fa09a41a2c5bd4e",
    "probe": "https://github.com/florian6973/meds-model-motor-lp @ d8cf883bdfd66c33dedb0370f29ac35777a0248c",
}

#: Code families some builds of this lineage drop from MOTOR's task set. ORA @ 5adf7c6 does NOT
#: (the ``SurvivalCalculator`` family filter is commented out); settable through
#: ``PreprocessSettings.motor_exclude_code_families``.
OPTIONAL_EXCLUDED_CODE_FAMILIES: tuple[str, ...] = ("LAB", "MEDICATION", "INFUSION_START", "INFUSION_END")

#: What MOTOR is and is not trained to predict here.
MOTOR_TARGET_SEMANTICS: tuple[dict[str, Any], ...] = (
    {
        "site": "models/tasks/motor.py :: MOTOR_SurvivalCalculator.__init__",
        "rule": "events carrying a numeric_value or a text_value are skipped before they can become "
        "survival outcomes",
        "active_here": True,
        "consequence": "MOTOR never predicts a value; the bare occurrence of a valueless event is a target.",
    },
    {
        "site": "models/tasks/motor.py :: MOTOR_SurvivalCalculator.__init__",
        "rule": "events whose code family is LAB/MEDICATION/INFUSION_START/INFUSION_END are skipped",
        "active_here": False,
        "consequence": "commented out at 5adf7c6, so valueless events in those families ARE eligible "
        "targets; set motor_exclude_code_families to restore the filter.",
    },
    {
        "site": "models/tokenizer/hierarchical_tokenizer.py :: get_feature_codes",
        "rule": "any event property that parses as a float contributes a quantile-bin token",
        "active_here": True,
        "consequence": "values are always model INPUTS, whatever the target-side rules say.",
    },
)

#: What the probe reads.
FEATURE_SEMANTICS: tuple[dict[str, Any], ...] = (
    {
        "site": "models/architecture/embedding.py :: FEMRTransformer.forward",
        "fact": "the representation is out_norm(x) after the last encoder layer, width hidden_size",
        "consequence": "the probe reads the same tensor the finetune's classification head reads.",
    },
    {
        "site": "models/architecture/embedding.py :: FEMRModel.forward",
        "fact": "features[label_indices, :] selects one position per label",
        "consequence": "the position is the LAST event at or before the label's prediction_time.",
    },
    {
        "site": "evaluation/classification_tte/linear_probe.py :: logistic_regression",
        "fact": "the feature matrix is handed to LogisticRegressionCV unscaled",
        "consequence": "no scaler, no PCA, no normalisation -- the source's choice.",
    },
    {
        "site": "models/architecture/embedding.py :: compute_features",
        "fact": "the head is built with loss_type='labeled_subjects', which has no parameters",
        "consequence": "nothing trained sits between the encoder output and the probe's input.",
    },
)

PROBE_ESTIMATOR = {
    "estimator": "sklearn.linear_model.LogisticRegressionCV",
    "explicit_in_source": {"scoring": "roc_auc"},
    "sklearn_defaults_relied_on": {
        "Cs": 10, "cv": "5-fold StratifiedKFold, shuffle=False", "penalty": "l2", "solver": "lbfgs",
        "refit": True, "class_weight": None, "fit_intercept": True,
    },
    "not_relied_on": {
        "max_iter": "raised from scikit-learn's 100 to 1000; 100 and ORA's own few-shot 500 both fail "
        "to converge on MOTOR's representations [measured in meds-model-motor-lp]",
    },
}


def source_revisions() -> dict[str, Any]:
    """Provenance recorded in every step summary."""
    return {
        "pretraining": {
            "repository": ORA_REPOSITORY,
            "branch": ORA_BRANCH,
            "commit": ORA_COMMIT,
            "vendored_as": ORA_PACKAGE,
            "femr_fixes": [dict(fix) for fix in FEMR_FIXES],
            "loss_type": LOSS_TYPE,
        },
        "finetuning": {
            "repository": FINETUNE_REPOSITORY,
            "branch": FINETUNE_BRANCH,
            "commit": FINETUNE_COMMIT,
            "files": list(FINETUNE_SOURCE_FILES),
        },
        "readout": {
            "repository": ORA_REPOSITORY,
            "branch": ORA_BRANCH,
            "commit": ORA_COMMIT,
            "files": list(PROBE_SOURCE_FILES),
            "estimator": dict(PROBE_ESTIMATOR),
        },
        "ports": dict(PORTS),
    }
