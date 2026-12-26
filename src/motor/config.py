# Settings ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e
# src/motor_ft/config.py (PreprocessSettings, PretrainSettings, SupervisedSettings, PredictSettings) and
# florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c src/motor_lp/config.py
# (InferSettings, ProbeSettings, PredictSettings). Changes: grouped under one frozen MOTORConfig; the
# per-command `demo` flag became packaged presets (motor preset demo_{demo}); `seed` comes from the
# runner's ExecutionOptions; trainer checkpoint/resume paths were removed with the old command layer.
# Licensed under this package's MIT license.
"""Typed MOTOR configuration.

Defaults are the sources' defaults (see ``motor._sources``): ORA ``prepare.py``/``pretrain.py`` @
5adf7c6 for pretraining, ``finetune_script/finetuning.py`` @ 9697ce7e (branch ``original``) for the
finetune, and ``linear_probe.py`` @ 5adf7c6 for the probe. One configuration covers every step; each
step reads only its own group.

``NNConfig`` is not used: MOTOR has distinct optimisers with distinct sources for pretraining
(HuggingFace ``Trainer``, lr 1e-5) and finetuning (a backbone/head learning-rate grid expressed as
ratios of ``pretraining_lr``), so a single ``learning_rate``/``batch_size``/``capacity`` would not map
onto either without inventing a rule. Batches are token budgets (``tokens_per_batch``), not example
counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from meds_algorithm import AlgorithmConfig

DEVICES_HELP = "'auto', 'cpu' or 'cuda[:n]'"


def _check_device(value: str, *, allow_auto: bool) -> None:
    if value == "cpu" or value.startswith("cuda") or (allow_auto and value == "auto"):
        return
    raise ValueError(f"device={value!r}; expected {DEVICES_HELP}")


@dataclass(frozen=True)
class PreprocessSettings:
    """``meds_reader_convert`` then ``prepare.py``: ontology, tokenizer, MOTOR task, batch caches."""

    #: meds_reader worker processes (``meds_reader_convert --num_threads``, ``SubjectDatabase``).
    num_threads: int = 16
    #: ``HierarchicalTokenizer.train(vocab_size=1024 * 16)``: the whole dictionary's budget.
    vocab_size: int = 16 * 1024
    #: ``HierarchicalTokenizer.train`` default: a code must be present in [0.1%, 99.9%] of subjects.
    min_fraction: float = 1 / 1000
    num_numeric: int = 1000
    #: ``MOTOR_Task.fit_pretraining_task_info(num_tasks=8 * 1024, num_bins=8, final_layer_size=512)``.
    num_tasks: int = 8 * 1024
    num_bins: int = 8
    final_layer_size: int = 512
    #: ``prepare.py --tokens_per_batch``; ``max_length = tokens_per_batch // min_subjects_per_batch``.
    tokens_per_batch: int = 8192
    min_subjects_per_batch: int = 1
    val_min_subjects_per_batch: int = 1
    #: Fraction of the pretraining subjects held out by ORA's hash split for the trainer's eval set.
    val_fraction: float = 0.05
    val_split_seed: int = 17
    #: SPEC 2.1: fitted statistics use the training split only. ``prepare.py`` uses train + tuning.
    pretrain_splits: tuple[str, ...] = ("train",)
    #: Optional parquet with a ``code`` column excluded from MOTOR's task set (``--motor_codes_to_skip``).
    motor_codes_to_skip: str | None = None
    #: Empty = ORA @ 5adf7c6 behaviour (family filter commented out).
    motor_exclude_code_families: tuple[str, ...] = ()
    #: Only ``flat`` is implemented: ``prepare.py``'s Athena ontology needs a licensed manual download.
    ontology: str = "flat"
    meds_reader_start_method: str = "default"
    meds_reader_convert_timeout_seconds: int = 4 * 60 * 60
    window_report: bool = True
    vocabulary_coverage_report: bool = True
    require_free_bytes: int = 0
    disk_sample_seconds: float = 10.0
    #: HuggingFace ``datasets`` cache for the batch build; unset, it lands in ``~/.cache``.
    hf_cache_dir: str | None = None
    drop_batch_cache: bool = True
    #: Subjects without a ``MEDS_BIRTH`` event, which ORA cannot process. ``exclude``: leave them out of
    #: pretraining (no representation). ``synthesize_if_absent``: if the dataset has no birth event at all (ALOTT),
    #: give every subject one at midnight the day before its first timed event, so age becomes time since the first
    #: record; a dataset with births is used unchanged. See ``_data.with_synthetic_births``.
    missing_birth: str = "exclude"

    def validate(self) -> None:
        for name in ("num_threads", "vocab_size", "num_tasks", "num_bins", "final_layer_size",
                     "tokens_per_batch", "min_subjects_per_batch", "val_min_subjects_per_batch"):
            if getattr(self, name) < 1:
                raise ValueError(f"preprocess.{name} must be positive")
        if not 0 < self.min_fraction < 0.5:
            raise ValueError("preprocess.min_fraction must be in (0, 0.5)")
        if not 0 < self.val_fraction < 1:
            raise ValueError("preprocess.val_fraction must be in (0, 1)")
        if not self.pretrain_splits:
            raise ValueError("preprocess.pretrain_splits must name at least one split")
        if self.ontology != "flat":
            raise ValueError("preprocess.ontology: only 'flat' is implemented")
        if self.missing_birth not in ("exclude", "synthesize_if_absent"):
            raise ValueError("preprocess.missing_birth must be 'exclude' or 'synthesize_if_absent'")


@dataclass(frozen=True)
class PretrainSettings:
    """``pretrain.py``: its argparser defaults plus the ``TrainingArguments`` it hardcodes."""

    n_layers: int = 11
    hidden_size: int = 768
    n_heads: int = 12
    intermediate_size: int = 3072
    attention_width: int = 496
    learning_rate: float = 1e-5
    weight_decay: float = 0.05
    adam_beta2: float = 0.95
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    #: A budget, not only a cap: the linear schedule decays to zero over the whole budget.
    num_train_epochs: float = 20.0
    max_steps: int = -1
    #: ``FEMRBatchProcessor.collate`` asserts exactly one batch.
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    #: Processes that build batches (``FEMRBatchProcessor.collate``). ``pretrain.py`` sets 40; the right value is
    #: the allocation's, so ``auto`` (see ``motor._loader.plan_dataloader``) uses every CPU of the process's
    #: affinity mask but one on a GPU run, and 0 on a CPU run. Workers run one torch and one BLAS thread each, and
    #: the training process keeps the CPUs left over. Until 0.1.10 the default was 0, which left the GPU idle.
    dataloader_num_workers: int | str = "auto"
    #: Batches each worker prepares ahead (torch's default, 2, when None). Only used with workers.
    dataloader_prefetch_factor: int | None = None
    #: How workers start. ``forkserver``: the training process has live threads (polars, the memory sampler, torch)
    #: by then, and a forked child inherits their locks; see ``apply_runtime_fixes``. ``fork`` is ORA's (the Linux
    #: default) and starts faster.
    dataloader_start_method: str = "forkserver"
    bf16: bool = True
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    eval_steps: int | None = None
    save_steps: int | None = None
    logging_steps: int = 100
    save_total_limit: int = 10
    #: ``CustomEarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.001)``, relative.
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    #: Wall-clock limit on the training loop, in hours (None: none). When it is reached the Trainer evaluates and
    #: saves at that step and stops, and the best checkpoint by validation loss is published, as at any other stop.
    #: It exists so a run ends inside its job's time limit with a model rather than being killed without one.
    max_train_hours: float | None = None
    #: ``auto`` lets HuggingFace pick; ``cpu`` forces ``use_cpu=True`` and disables bf16.
    device: str = "auto"

    def validate(self) -> None:
        for name in ("n_layers", "hidden_size", "n_heads", "intermediate_size", "attention_width"):
            if getattr(self, name) < 1:
                raise ValueError(f"pretrain.{name} must be positive")
        if self.hidden_size % self.n_heads:
            raise ValueError("pretrain.hidden_size must be divisible by pretrain.n_heads")
        if self.per_device_train_batch_size != 1 or self.per_device_eval_batch_size != 1:
            raise ValueError("pretrain batch sizes must be 1: FEMRBatchProcessor.collate takes one batch")
        if self.learning_rate <= 0:
            raise ValueError("pretrain.learning_rate must be positive")
        if self.max_train_hours is not None and not self.max_train_hours > 0:
            raise ValueError("pretrain.max_train_hours must be positive (or null for no limit)")
        workers = self.dataloader_num_workers
        if isinstance(workers, str) and workers != "auto":
            raise ValueError("pretrain.dataloader_num_workers must be 'auto' or a nonnegative integer")
        if isinstance(workers, int) and workers < 0:
            raise ValueError("pretrain.dataloader_num_workers must be 'auto' or a nonnegative integer")
        if self.dataloader_start_method not in ("fork", "spawn", "forkserver"):
            raise ValueError("pretrain.dataloader_start_method must be 'fork', 'spawn' or 'forkserver'")
        if self.dataloader_prefetch_factor is not None and self.dataloader_prefetch_factor < 1:
            raise ValueError("pretrain.dataloader_prefetch_factor must be positive (or null)")
        _check_device(self.device, allow_auto=True)


@dataclass(frozen=True)
class FinetuneSettings:
    """``finetune_script/finetuning.py``: LR grid, schedule and stopping rule (FoMoH Table 7)."""

    train_splits: tuple[str, ...] = ("train",)
    validation_splits: tuple[str, ...] = ("tuning",)
    #: The grid is expressed as ratios of this reference learning rate.
    pretraining_lr: float = 1e-5
    lr_ratios: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
    head_lr_ratios: tuple[float, ...] = (1.0, 2.0, 5.0)
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    num_epochs: int = 10
    patience: int = 3
    warmup_epochs: float = 1.0
    #: ``--tokens_per_batch 65536 --min_subjects_per_batch 8`` -> max_length 8192.
    tokens_per_batch: int = 65536
    min_subjects_per_batch: int = 8
    num_proc: int = 16
    #: Days of history before each prediction time; None = full history.
    observation_window: int | None = None
    device: str = "cuda:0"
    #: bf16 autocast, the regime the encoder was pretrained in; applied only on a CUDA device.
    amp: bool = True
    #: Refuse to publish a model whose selected cell never plateaued.
    require_plateau: bool = True
    plateau_threshold: float = 0.01
    batch_cache: bool = False
    hf_cache_dir: str | None = None
    meds_reader_start_method: str = "default"

    def validate(self) -> None:
        if set(self.train_splits) & set(self.validation_splits):
            raise ValueError("finetune.train_splits and finetune.validation_splits must not overlap")
        if not self.lr_ratios or not self.head_lr_ratios:
            raise ValueError("finetune learning-rate grids must be non-empty")
        if self.num_epochs < 1 or self.patience < 1:
            raise ValueError("finetune.num_epochs and finetune.patience must be positive")
        _check_device(self.device, allow_auto=True)


#: What predict may do with a requested key that no position was matched to exactly.
_PREDICT_UNCOVERED_POLICIES = ("error", "asof", "train_prevalence")


@dataclass(frozen=True)
class FinetunePredictSettings:
    """Apply the finetuned model to the requested evaluation index."""

    #: ``error`` refuses keys with no position; ``asof`` scores each with the latest position at or
    #: before its prediction time (the source's many-to-one rule) and refuses what is left;
    #: ``train_prevalence`` fills them; ``declared_exclusion`` is not offered here because the
    #: contract requires one prediction per requested key.
    uncovered_key_policy: str = "error"
    #: Under ``asof``: what to do with a key it cannot reach (no position of its subject at or before
    #: its prediction time). ``error`` refuses; ``train_prevalence`` fills it and counts it.
    unreachable_key_policy: str = "error"
    decision_threshold: float = 0.5
    tokens_per_batch: int = 65536
    min_subjects_per_batch: int = 8
    num_proc: int = 16
    observation_window: int | None = None
    device: str = "cuda:0"
    amp: bool = True
    meds_reader_start_method: str = "default"
    #: Publish predictions from a model that never plateaued (recorded in the summary).
    allow_unplateaued: bool = False
    check_dedup_against_source_rule: bool = True

    def validate(self) -> None:
        if self.uncovered_key_policy not in _PREDICT_UNCOVERED_POLICIES:
            raise ValueError("finetune_predict.uncovered_key_policy must be 'error', 'asof' or 'train_prevalence'")
        if self.unreachable_key_policy not in ("error", "train_prevalence"):
            raise ValueError("finetune_predict.unreachable_key_policy must be 'error' or 'train_prevalence'")
        _check_device(self.device, allow_auto=True)


@dataclass(frozen=True)
class EmbeddingsSettings:
    """``generate_features.py`` -> ``embedding.compute_features``: one frozen forward pass."""

    #: max_length 8192, the same context window the finetune uses.
    tokens_per_batch: int = 8192
    min_subjects_per_batch: int = 1
    num_proc: int = 16
    observation_window: int | None = None
    device: str = "cuda:0"
    #: ``compute_features`` runs under bf16 autocast unconditionally.
    amp: bool = True
    hf_cache_dir: str | None = None
    meds_reader_start_method: str = "default"
    check_dedup_against_source_rule: bool = True
    batch_cache: bool = False

    def validate(self) -> None:
        _check_device(self.device, allow_auto=True)


@dataclass(frozen=True)
class ProbeSettings:
    """``linear_probe.py``'s ``LogisticRegressionCV(scoring='roc_auc')`` and the defaults it relies on."""

    train_splits: tuple[str, ...] = ("train",)
    #: Reported on (or, with regularisation_selection=validation_split, selected on); never fitted on.
    validation_splits: tuple[str, ...] = ("tuning",)
    n_cs: int = 10
    cv_folds: int = 5
    scoring: str = "roc_auc"
    penalty: str = "l2"
    solver: str = "lbfgs"
    #: Raised from scikit-learn's 100: neither 100 nor ORA's few-shot 500 converges [measured].
    max_iter: int = 1000
    random_state: int | None = None
    #: ``internal_cv`` (source) or ``validation_split``.
    regularisation_selection: str = "internal_cv"
    require_convergence: bool = True
    #: Standardise each feature with the fitting split's mean and standard deviation before the
    #: estimator (the source hands it the raw representation). The scaling is folded back into the
    #: published coefficients, so prediction applies the same closed form either way.
    standardize: bool = False
    #: ``error``, ``asof`` (ORA's many-to-one rule for the leftovers) or ``drop``.
    uncovered_key_policy: str = "error"
    #: Under ``asof``: what to do with a label it cannot reach (no position of its subject at or
    #: before its prediction time). ``error`` refuses; ``drop`` leaves it out of the fit, as
    #: ``linear_probe.py`` does, and records it.
    unreachable_key_policy: str = "error"

    def validate(self) -> None:
        if set(self.train_splits) & set(self.validation_splits):
            raise ValueError("probe.train_splits and probe.validation_splits must not overlap")
        if self.regularisation_selection not in ("internal_cv", "validation_split"):
            raise ValueError("probe.regularisation_selection must be 'internal_cv' or 'validation_split'")
        if self.uncovered_key_policy not in ("error", "asof", "drop"):
            raise ValueError("probe.uncovered_key_policy must be 'error', 'asof' or 'drop'")
        if self.unreachable_key_policy not in ("error", "drop"):
            raise ValueError("probe.unreachable_key_policy must be 'error' or 'drop'")
        if self.n_cs < 1 or self.cv_folds < 2 or self.max_iter < 1:
            raise ValueError("probe.n_cs, probe.cv_folds (>= 2) and probe.max_iter must be positive")


@dataclass(frozen=True)
class ProbePredictSettings:
    """Apply the fitted probe to the requested evaluation index."""

    #: As ``FinetunePredictSettings.uncovered_key_policy`` and ``unreachable_key_policy``.
    uncovered_key_policy: str = "error"
    unreachable_key_policy: str = "error"
    decision_threshold: float = 0.5
    allow_unconverged: bool = False

    def validate(self) -> None:
        if self.uncovered_key_policy not in _PREDICT_UNCOVERED_POLICIES:
            raise ValueError("probe_predict.uncovered_key_policy must be 'error', 'asof' or 'train_prevalence'")
        if self.unreachable_key_policy not in ("error", "train_prevalence"):
            raise ValueError("probe_predict.unreachable_key_policy must be 'error' or 'train_prevalence'")


@dataclass(frozen=True)
class MOTORConfig(AlgorithmConfig):
    """One immutable configuration for every MOTOR step; each step reads its own group."""

    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    pretrain: PretrainSettings = field(default_factory=PretrainSettings)
    finetune: FinetuneSettings = field(default_factory=FinetuneSettings)
    finetune_predict: FinetunePredictSettings = field(default_factory=FinetunePredictSettings)
    embeddings: EmbeddingsSettings = field(default_factory=EmbeddingsSettings)
    probe: ProbeSettings = field(default_factory=ProbeSettings)
    probe_predict: ProbePredictSettings = field(default_factory=ProbePredictSettings)

    def validate(self):
        super().validate()
        for group in fields(self):
            value = getattr(self, group.name)
            if hasattr(value, "validate") and group.name != "additional_predicates_file":
                value.validate()
