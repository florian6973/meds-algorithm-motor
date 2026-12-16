# Implementation report: MOTOR

## Source

- Paper: Steinberg et al., "MOTOR: A Time-To-Event Foundation Model For Structured Medical Records", ICLR 2024,
  https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html.
  No paper-level fidelity claim is made beyond what the implementation inherits from ORA.
- Implementation source: ORA, https://github.com/zilinjing/femr_chao_meds_v3, a fork of FEMR
  (https://github.com/som-shahlab/femr) by way of Chao Pang's MEDS tutorial. Exact revisions:
  - pretraining, feature extraction and the linear probe: branch `main` at
    `5adf7c6428a61538ff498075954165b8de978b3c` (`florian6973/femr_chao_meds_v3` is identical at that commit).
    The 19 modules the step code needs (the transitive import closure of the ORA modules it calls, 5,861
    lines) are vendored as `motor._ora`, changed only as listed in each file's header and in `NOTICE`.
  - finetuning: branch `original` at `9697ce7e4afb4e82ec364c95aa360105ffbbaa34`,
    `src/femr/omop_meds_tutorial/finetune_script/{finetuning.py, task_local.py, dedup.py, run_motor_finetune.sh}`.
    `main` has no MOTOR finetuning path; its downstream evaluation is linear probing throughout.
- This repository ports two earlier old-contract ports, which hold the full measurement history:
  `florian6973/meds-model-motor-ft` @ `9c250136eb4caeff233152b43fa09a41a2c5bd4e` (finetune) and
  `florian6973/meds-model-motor-lp` @ `d8cf883bdfd66c33dedb0370f29ac35777a0248c` (probe). Every ported file
  names its source repository, commit and path in its header.
- FEMR fixes applied to the vendored copy. Both are on `som-shahlab/femr` `main` (`a67aad8`) and in no FEMR
  release (latest on PyPI: 0.2.4):
  - `264eb13`: `convert_dataset` passed `num_proc // 4`, which is 0 below four processes.
  - `37a9974`: `MOTOR_Task.add_event` returned early for `actually_add=False` before the time-to-event
    lookup, so batch-length estimates counted positions that later received no target.
- Template: `MEDS_algorithm_template` `560c1a8` (`v0.4.0a4-2-g560c1a8`, see `.copier-answers.yml`). Core:
  `meds-algorithm==0.4.0a7` (contract version 4).
- Licensing: package code is MIT. Vendored and adapted ORA/FEMR code stays Apache-2.0
  (`LICENSES/Apache-2.0.txt`, `NOTICE`). The distribution license expression is `MIT AND Apache-2.0`.

## Scientific assumptions and decisions

- Mode: confirmation required (the default). Exploratory mode was not enabled.
- Unresolved blocking questions: none for the local gate. The MIMIC-IV demo and full-data gates have not been
  run from this repository (see "Review gates").
- Provisional choices still requiring review before a faithful-reproduction claim: the rows marked
  *provisional* below. All are inherited from the two earlier ports, where they were made and measured.

| Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|
| Where the finetune comes from | ORA `main` (no finetune); branch `original` `finetune_script/` | Write a new finetune, or port the source's own | Port `original` @ `9697ce7e` with estimator, schedule, grid and stopping unchanged. Resolved from source | Inherited from meds-model-motor-ft, where it was operator-reviewed | `_finetune.py`, `_task.py`; deviation 1 |
| Readout for the probe profile | `linear_probe.py` (`LogisticRegressionCV(scoring='roc_auc')`) | Source estimator, or a tuned probe | Source estimator. Every scikit-learn default it relies on is recorded in `_sources.PROBE_ESTIMATOR` and tested. Resolved from source | Source | `_probe.py`; `test_probe_unit.py` |
| Probe `max_iter` | `linear_probe.py` (default 100); ORA's few-shot path (500) | Keep 100, which does not converge on MOTOR features, or raise it | 1000, with convergence required and recorded. Provisional | Non-convergence measured in meds-model-motor-lp | `ProbeSettings.max_iter`; deviation 6 |
| Ontology | `prepare.py` (pruned Athena hierarchy, which needs an operator download) | Athena (licence-gated download), or flat | Flat: `get_all_parents(code) == {code}`. Vocabulary coverage is measured and recorded. Provisional | Inherited; still open in the earlier ports (#14) | `_ontology.py`, `preprocess.ontology`; deviation 4 |
| MOTOR task family filter | `MOTOR_SurvivalCalculator` (filter commented out at `5adf7c6`) | Apply the filter, or follow the pinned build | Follow the build (no filter). `preprocess.motor_exclude_code_families` restores it. Resolved from source | Source | `_backend.reconcile_survival_family_filter`; deviation 3 |
| Requested keys the model cannot place | `dedup.py` (drops them and prints the count); `linear_probe.py` (drops them) | Drop (changes the evaluation index), refuse, or fill | Refuse by default (`uncovered_key_policy=error`). `asof` (every step; set in both MEDS-DEV presets since 0.1.1) applies the sources' many-to-one join; what it cannot reach follows `unreachable_key_policy` (since 0.1.2 the presets drop it from the probe's fit and fill it with the training prevalence at predict time). `train_prevalence` fills them and counts them. The probe's training step may use `drop`. Provisional | The contract requires one prediction per requested key | `motor._write_predictions`; deviation 5 |
| Label time arithmetic | `task_local.py` (float `total_seconds()`) | Float (wrong by up to 240 ns on 97% of realistic timestamps), or integer | Integer nanoseconds. Resolved (a correction) | Measured in meds-model-motor-ft | `_data.epoch_nanoseconds`; `test_label_times.py` |
| Reproducibility for a fixed seed | ORA `convert_dataset`, `pretrain.py` | Accept run-to-run variation, or make CPU runs bit-reproducible | Seed the model's initialisation, order windows deterministically, and seed label subsampling per subject. Resolved: what is computed does not change | Required by the conformance label-blind rerun | `_backend.run_pretrain`, `_ora/models/processor.py`; deviation 8 |
| `demo=true` settings | The earlier ports' `DEMO_OVERRIDES` | Smoke-test speed, or realism | `presets/demo_True.yaml`, a smoke test and never a result. Routine default | Earlier ports | `presets/demo_True.yaml` |

## Profile choices

### finetune

- Lifecycle justification: the source's own pipeline. Its steps:
  1. `preprocess_data`: `meds_reader_convert`, then `prepare.py --loss_type motor`.
  2. `pretrain`: `pretrain.py --loss_type motor`.
  3. `train_finetune`: `finetuning.py` from branch `original`. `FineTuneModel` wraps the MOTOR backbone with a
     two-class head, and every parameter is updated.
  4. `predict_finetune`.
- Implemented profile methods, algorithm-owned configuration and payload formats:
  - Methods: `preprocess_data`, `pretrain`, `train_finetune` and `predict_finetune` in `src/motor/motor.py`.
  - Configuration: the `preprocess`, `pretrain`, `finetune` and `finetune_predict` groups of `MOTORConfig`.
  - Payloads: `motor.prepared_data/v1`, `motor.pretrained_model/v1` and `motor.finetuned_model/v1`;
    predictions are `meds_evaluation.binary_predictions/v1`.
- Frozen/fitted parameters and permitted label access:
  - Nothing is frozen. The primary-behaviour test asserts that the encoder moved (`encoder_delta.any_changed`).
  - Training labels drive gradients on `finetune.train_splits`.
  - Early stopping and grid selection read `finetune.validation_splits` only; the two split sets may not
    overlap.
  - Prediction reads only index keys.
- Local and MEDS-DEV evidence for this profile: see "Verification".

### probe

- Lifecycle justification: ORA `main`'s own default evaluation. Its steps:
  1. `preprocess_data`.
  2. `pretrain`, identical to the finetune profile's.
  3. `infer_embeddings`: `generate_features.py`, which calls `compute_features`. The frozen encoder, with a
     parameterless `labeled_subjects` head, gives the final-layer representation at the last position at or
     before each prediction time.
  4. `train_probe`: `linear_probe.py`.
  5. `predict_probe`: the fitted coefficients are applied in closed form to the stored representations; the
     encoder is not rerun.
- Implemented profile methods, algorithm-owned configuration and payload formats:
  - Methods: `infer_embeddings`, `train_probe` and `predict_probe`, plus the shared steps.
  - Configuration: the `embeddings`, `probe` and `probe_predict` groups.
  - Payloads: `motor.embeddings/v1` and `motor.linear_probe/v1`.
- Frozen/fitted parameters and permitted label access:
  - The encoder is frozen (`requires_grad_(False)`, `eval()`, `torch.no_grad()`); the test asserts
    `trainable_parameters_after_freeze == 0`.
  - The published probe holds no encoder tensors; the test bounds its size.
  - Only the probe's coefficients and intercept are fitted, on `probe.train_splits`.
  - Regularisation is selected by internal cross-validation (the default) or on `probe.validation_splits`.
  - `held_out` is never read during fitting; the test asserts `selection.held_out_read == False`.
- Local and MEDS-DEV evidence for this profile: see "Verification".

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| ORA model, tokenizer, task, processor, ontology and splits modules | ported (vendored) | `src/motor/_ora/` | provenance header in each file; the two FEMR fixes and the determinism change are listed there |
| `meds_reader_convert` (tutorial step 1) | ported | `_backend.convert_meds_reader` | bounded and streamed; shards lacking `numeric_value` or `text_value` get all-null columns in a scratch copy |
| `prepare.py --loss_type motor` | ported | `_backend.run_preprocess` | calls the library API directly: no Hydra config discovery, no Athena download |
| `pretrain.py --loss_type motor`, `conf/model/transformer.yaml` | ported | `_backend.run_pretrain`, `PretrainSettings` | `report_to=[]` instead of W&B; the same log history is written to the artifact |
| `finetune_script/task_local.py` `LabeledSubjectTaskWithLabels` | ported | `_task.LabeledSubjectTaskWithLabels` | one label per position (the source's own `break`); label times computed in integers |
| `finetuning.py`: `FineTuneModel`, LR grid, warmup + linear decay, early stopping | ported | `_task.FineTuneModel`, `_finetune.run_supervised_train` | defaults are the source's |
| `finetuning.py` test evaluation | adapted | `_finetune.run_predict`, `MOTOR.predict_finetune` | split at the model boundary, as the contract requires |
| `dedup.py` as-of join | adapted; kept as a reference | `_dedup.select_best`, `_dedup.source_rule` | the keyed rule is cross-checked against the source rule in `test_dedup.py` |
| `generate_features.py` / `compute_features` | ported | `_embeddings.run_infer` | representations stored as a `.npy` matrix plus a parquet key index |
| `linear_probe.py` `logistic_regression` | ported | `_probe.fit_probe`, `_probe.run_supervised_train` | estimator unchanged except `max_iter` |
| `rewrite_stat_dict.load_ora_model_with_compat` | ported (used) | `_finetune.load_finetune_model`, `_embeddings.load_frozen_model` | the source's own loader |
| DDP, W&B, `--debug` subsampling | omitted | `presets/demo_True.yaml` | operator conveniences; a single process computes the same estimator |
| `finetune/finetuning_motor.py` | omitted | none | it imports modules that exist nowhere in that tree, so it cannot run |
| Old-contract settings parser, manifests, installed-commit assertion, trainer resume | omitted | none | meds-algorithm core owns configuration, manifests and staging |

## Inputs and predicates

- MEDS assumptions:
  - MEDS 0.3.3 data: `subject_id`, `time`, `code`, `numeric_value`, and optionally `text_value`.
  - Every subject needs a `MEDS_BIRTH` event (`pat_utils.get_subject_birthdate` raises otherwise).
  - `metadata/subject_splits.parquet` must exist, with splits `train`, `tuning` and `held_out`.
  - Pretraining reads `preprocess.pretrain_splits` (default `train`).
  - Events carrying a numeric or text value are model inputs but never MOTOR survival targets
    (`_sources.MOTOR_TARGET_SEMANTICS`).
- Required predicate names: none (`uses_predicates: false`).
- Predicate interpretation and derived features: not applicable; labels come from the task's label index.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| `preprocess_data` | `motor.prepared_data/v1` | MEDS layout and ORA preconditions checked before conversion | `meds_reader` database, flat ontology, tokenizer, MOTOR task, train/val batch caches, `summary.json` |
| `pretrain` | `motor.pretrained_model/v1` | input payload format checked in `validate_inputs` | best checkpoint as `motor_model/`, `trainer_state.json`; architecture and stop reason in `summary.json` |
| `train_finetune` | `motor.finetuned_model/v1` | payload formats; the fitted configuration must match (checked by core) | finetuned weights, grid history, plateau report, training prevalence |
| `predict_finetune` | `meds_evaluation.binary_predictions/v1` | every requested key covered | `predictions.parquet`; diagnostics `raw_positions.arrow` and `uncovered_keys.arrow` (Arrow, not Parquet, so they are never read as prediction shards) |
| `infer_embeddings` | `motor.embeddings/v1` | payload formats | `embeddings/features.npy` plus key index; encoder load report |
| `train_probe` | `motor.linear_probe/v1` | payload formats | coefficients, intercept, selection and convergence reports, fitting keys |
| `predict_probe` | `meds_evaluation.binary_predictions/v1` | every requested key covered | as for `predict_finetune` |

## Scientific deviations

1. The finetune is implemented from ORA's `original` branch (`9697ce7e`), not from `main` (`5adf7c6`), which
   deleted it.
2. FEMR fixes `264eb13` and `37a9974` are applied to the vendored ORA copy; neither is in any FEMR release.
3. MOTOR's task set includes valueless LAB, MEDICATION and INFUSION events, because the pinned build comments
   out the family filter. `preprocess.motor_exclude_code_families` restores it.
4. Ontology: flat, instead of `prepare.py`'s pruned Athena hierarchy.
5. When the model cannot place a requested key (no position at or before its prediction time), the step refuses
   by default instead of dropping the key. Filling with the training prevalence is opt-in and counted.
   Since 0.1.1 the MEDS-DEV presets set `asof` at every step: a key with no exact position takes the latest
   position at or before its prediction time, the sources' own join. Without it, the full CDSL run refused
   every task that had two labels in one event gap, and the two hourly tasks almost entirely.
   With 0.1.1 a few labels per task were still refused: their subject has no position at or before the
   prediction time, so the as-of join has nothing to borrow. Since 0.1.2 the presets drop those from the
   probe's fit (`unreachable_key_policy=drop`, what `linear_probe.py` does) and fill them with the training
   prevalence at predict time (`train_prevalence`, since MEDS-DEV needs one prediction per key); both
   counts are in the step summaries.
6. The probe's `max_iter` is 1000 instead of scikit-learn's 100; convergence is required and recorded.
   Since 0.1.3 the MEDS-DEV presets go further: the representation is standardised with the fitting split's
   statistics (the source passes it raw; the scaling is folded into the published coefficients, so predict is
   unchanged), `max_iter` is 5000, and an unconverged probe is published and scored rather than refused. On a
   full dataset, raw features with 1000 iterations left a task unconverged. Convergence stays recorded
   (`convergence` in the train summary and probe.json; `allow_unconverged` in the predict summary).
7. Label times are computed in integer nanoseconds, not through `total_seconds()`.
8. Reproducibility changes, with the same estimator; a fixed seed now gives bit-identical CPU results:
   - pretraining seeds Python, NumPy and torch before the model's random initialisation;
   - `convert_dataset` orders window rows by `(subject_id, start_index)`;
   - label subsampling uses a generator seeded by subject ID.
9. `pretrain.py`'s `report_to="wandb"` becomes `report_to=[]`. Trainer checkpoints live in a temporary directory
   and only the best model is published, so a preempted run cannot resume.
10. The finetune's `device` defaults to `cuda:0`, as in the source. CPU runs pass `device=auto` or `cpu` and use
    ORA's pure-PyTorch reference attention.
11. Batch-building workers (0.1.10). `pretrain.py` hardcodes `dataloader_num_workers=40`; the port had 0 so that the
    value would follow the node, and nothing set it, so the collate ran in the training process and the GPU waited.
    `auto` now resolves to the allocation's CPUs minus one on a GPU run (0 on CPU), with one torch and one BLAS thread
    per worker and the remaining CPUs for the training process; workers start with `forkserver` rather than ORA's
    fork. This changes speed, not the computation: for a fixed seed the loss history is identical with and without
    workers (`tests/test_dataloader_e2e.py`). Local synthetic benchmark (GTX 1080 8 GB, fp32, xformers cutlass, 8 CPUs;
    1,200 subjects of 1,000-2,000 events, 2,048 MOTOR tasks, 8,192-token batches; a 6-layer 512-wide model because the
    full one does not fit 8 GB in fp32; 300 steps): 0 workers 1.38-1.43 steps/s (GPU 61-62% mean utilization),
    `auto` (7 workers) 1.89 steps/s (85%), 6 workers 1.93 (86%), 4 workers 2.00 (89%). A single-threaded collate
    took about 0.3 s per batch. This GPU is the bottleneck once batches are parallel; where the collate dominates
    (the cluster run, ~1.2 steps/s with the GPU mostly idle), the gain from workers is larger.

## Verification

### Primary behavior

- Signal and expected behavior:
  - One code, `SIGNAL//POS`, alone determines the binary label. History length and the signal's position are
    randomised independently of it (`tests/motor_signal.py`; 400 train, 80 tuning and 200 held-out subjects).
  - Each profile must recover the label on held-out subjects, and the same pipeline with shuffled labels must
    not.
- How the signal enters the algorithm's selected codes/features (asserted from the published artifacts, not
  assumed):
  - `SIGNAL//POS` is in the trained tokenizer vocabulary (`vocabulary_codes.txt`) and in the fitted MOTOR
    pretraining task set (`motor_tasks.txt`).
  - Finetune: the encoder tensors are loaded and verified, and the encoder moved.
  - Probe: zero trainable parameters after freezing, published probe under 5 MB, convergence reached, and
    `held_out` never read during selection.
- Example generator used or adaptation made: core's `build_signal_dataset` cannot exercise MOTOR. It has no
  `MEDS_BIRTH` event, and its one-hour spacing puts every event on one day, which ORA's same-day rule skips.
  `tests/motor_signal.py` adds a birth event and daily spacing, and keeps every event valueless so it can be a
  survival target.
- Configuration:
  - The packaged MEDS-DEV smoke preset `presets/demo_True.yaml`: a 2-layer, 64-wide MOTOR with 60 pretraining
    steps.
  - The finetune also uses meds-model-motor-ft's test budget: 256-token batches, 40 epochs, patience 10. Fixture
    subjects are about 21 positions long, so larger batches leave the head too few optimizer steps.
  - On the 32-wide, 40-step conformance fixture, the probe scored 0.713 and the finetune 0.548.
- Positive-control result: held-out AUROC **1.0000** (finetune) and **0.9824** (probe), n = 200. The probe matches
  the 0.9823 measured in meds-model-motor-lp.
- Shuffled-label negative-control result: held-out AUROC **0.4659** (finetune) and **0.5295** (probe).
- Thresholds: positive AUROC ≥ 0.75, control ≤ 0.65, margin ≥ 0.15. Runs are bit-reproducible for the recorded
  seed (0), so these are single measurements, not best-of-n.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `OMP_NUM_THREADS=4 uv run pytest -rs` (WSL Ubuntu, Python 3.11.15, CPU only) | 64 passed, 4 skipped, 0 failed (418.9 s). The 4 skips are the opt-in MEDS-DEV and MIMIC-IV demo conformance cases (2 per profile): `explicitly select -m meds_dev or -m real_data`. | Both profiles pass, in conformance (end-to-end, label-blind rerun with bit-identical predictions, null world at chance, SLURM dry run, report) and in the primary-behaviour test above. `scripts/check_release.py` passes. `scripts/check_distribution.sh` passes: the sdist and wheel build, `twine check --strict` passes, the wheel installs into a fresh venv with and without `[orchestration]`, the wheel smoke tests pass, and `uv pip check` finds all 82 packages compatible. |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | not run | not run from this repository; needs a MEDS-DEV checkout with the MIMIC-IV demo |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run | awaiting the review gate below |
| Full target dataset (name/revision: none yet) | none | not run | awaiting the review gate below |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | not yet requested; local gate only | none yet |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | not yet requested | none yet |

## Resource measurements

Recorded by meds-algorithm core in each artifact's `manifest.yaml` during the primary-behaviour positive runs
(demo preset; CPU with `OMP_NUM_THREADS=4`; no GPU).

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| demo preset, finetune: `preprocess_data` | 9.1 | 709013504 | 759427072 | n/a (CPU) |
| demo preset, finetune: `pretrain` | 48.5 | 1149753344 | 1153097728 | n/a (CPU) |
| demo preset, finetune: `train_finetune` | 90.5 | 901739520 | 1428144128 | n/a (CPU) |
| demo preset, finetune: `predict_finetune` | 1.0 | 985384960 | 1513869312 | n/a (CPU) |
| demo preset, probe: `preprocess_data` | 0.9 | 951093248 | 1006358528 | n/a (CPU) |
| demo preset, probe: `pretrain` | 20.2 | 1105305600 | 1108709376 | n/a (CPU) |
| demo preset, probe: `infer_embeddings` | 1.8 | 1004447744 | 1541574656 | n/a (CPU) |
| demo preset, probe: `train_probe` | 1.5 | 903720960 | 907124736 | n/a (CPU) |
| demo preset, probe: `predict_probe` | 0.2 | 902705152 | 906108928 | n/a (CPU) |

## Environment and provenance

- Algorithm commit and dirty state: `14e8e69` (clean) for the local suite and release checks; this commit only adds their results to this file.
- Dataset/task identifiers: synthetic fixtures only (`tests/motor_signal.py`, and core's conformance and
  null-world datasets).
- Dataset, task, and predicate revisions: not applicable; the data is synthetic and generated per run with
  seed 0.
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that built it: not applicable; no task bundle used yet.
- Shared task-bundle identifier/path: not applicable.
- Digest of the bundle's task definitions: not applicable.
- Cluster checkout commit and job IDs: none; no cluster run from this repository.
- Structured-result branch/PR: none.
- Dependency/platform/hardware summary:
  - `uv.lock` (94 packages) includes torch 2.6.0, xformers 0.0.29.post3, meds 0.3.3, meds-reader 0.1.13,
    transformers 4.57.6, polars 2.2.0 and meds-algorithm 0.4.0a7.
  - Python `>=3.11,<3.13`: xformers 0.0.29.post3 has no wheel for 3.13 and later.
  - The model steps run on Linux x86_64 only (meds-reader and xformers wheels).
  - Tested on WSL Ubuntu with 12 cores and no GPU.

## Known limitations

- Linux x86_64 only: meds-reader 0.1.13 and xformers 0.0.29.post3 publish no wheels for other platforms.
- No GPU run from this repository yet; the earlier ports' A100/B200 measurements have not been re-established
  here. As in ORA, xformers' attention backend is pinned to `flash` (`ORA_ATTENTION_BACKEND`) for Blackwell.
- The demo preset is an execution test, never a scientific result.
- Deviations 3, 4 and 6 (the absent family filter, the flat ontology and the raised probe `max_iter`) are
  carried over from the earlier ports and still need a decision before a faithful-reproduction claim.
- ORA and meds-reader 0.1.13 pin `meds==0.3.3`. MEDS 0.4 datasets are converted through a scratch copy that adds
  any value columns ORA expects.
