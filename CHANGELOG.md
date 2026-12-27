# Changes

## 0.1.12

- **Fix: synthetic births broke meds_reader conversion on datasets with static rows.** 0.1.11 put each synthetic
  `MEDS_BIRTH` before all of its subject's rows, including the untimed (static) ones, but meds_reader requires
  those first, and `meds_reader_convert` aborted on ALOTT ("Should only get null times at the start of a subject").
  The birth now goes after the subject's untimed rows and before its timed ones. New tests check the order and run
  `meds_reader_convert` on such a dataset. Datasets with births are unaffected, as in 0.1.11.

## 0.1.11

- **Datasets without any birth event can be pretrained on** (`preprocess.missing_birth`). ORA reads every subject's
  birth date and raises without one, so subjects without a `MEDS_BIRTH` event are left out of pretraining. ALOTT has
  no birth event at all: every subject was left out and `preprocess_data` stopped with "pretrain_splits=['train']
  selected no subjects". With `synthesize_if_absent`, set by both packaged presets, a dataset with no birth event
  at all is copied with one `MEDS_BIRTH` per subject at midnight the day before its first timed event, and
  everything MOTOR derives from age then measures time since the subject's first record. It is the day before, not
  the first event itself, because ORA's batch processor folds every event dated on or before the birth date into
  one static first step, and MOTOR's task skips events dated on the birth date. A dataset with births is used
  unchanged, including the subjects without one (left out as before; ~0.07% of Zigong's). The input dataset is
  never modified. The preprocessing summary records it (`meds_reader.missing_birth`: mode, whether the dataset has
  a birth event, synthetic births added). `exclude`, the setting's default outside the presets, keeps 0.1.10's
  behaviour.

## 0.1.10

- **Pretraining builds batches in worker processes.** `pretrain.dataloader_num_workers` was 0, so
  `FEMRBatchProcessor.collate` (MOTOR's dense time-to-event labels) ran in the training process between optimizer
  steps, and on a full dataset the GPU was idle most of the time waiting for it. The new default, `auto`, uses every
  CPU of the process's affinity mask (what a SLURM allocation sets) but one on a GPU run, and 0 on a CPU run, whose
  training step needs those CPUs. ORA's `pretrain.py` hardcodes 40. An integer still sets the count.
- **No oversubscription.** Each worker runs one torch and one BLAS/OpenMP thread (`threadpoolctl`), and the training
  process keeps the CPUs left over (`max(1, cpus - workers)`) for the training loop only. Workers are persistent and
  start with `forkserver` (`pretrain.dataloader_start_method`; `fork` is ORA's), because by then the process runs
  threads whose locks a forked child would inherit. The resolved plan is in the pretraining summary (`dataloader`)
  and the job log.
- With a fixed seed the loss history is the same with and without workers: the sampler stays in the training
  process and the collate is deterministic (`tests/test_dataloader_e2e.py`).
- **The job log now carries the training loss**: step out of the planned total, epoch, loss, learning rate,
  throughput and elapsed time, at most once a minute, besides the per-evaluation validation loss.

## 0.1.9

- **The periodic stack dump is off by default** (`MOTOR_STACK_DUMP_SECONDS`, was 1800). It reads the other threads'
  frames while they run, which CPython does not make crash-safe. On MIMIC-IV, `pretrain` died with a segmentation
  fault 1808 s into the step, the time of the first dump, half an hour into a healthy training loop (loss falling,
  157 of 256 GB). Set the variable to opt back in.
- **Fatal signals print every thread's Python stack to stderr** (`faulthandler.enable`), which MEDS-DEV prints for a
  failed step, so a native crash names the Python call it happened under. `MOTOR_DIAGNOSTICS=0` turns it off.
- **`pretrain.max_train_hours`** (default none) stops the training loop at a wall-clock limit: the Trainer evaluates
  and saves at that step, the best checkpoint by validation loss is published, and the summary's `stopping.reason`
  is `time_budget`. The full preset (`demo_False`) sets 40 h, so the pretraining job (after ~3 h of preprocessing on
  MIMIC-IV) ends inside a 2-day limit with a model: MOTOR's 20-epoch budget is 960,840 steps of 8192 tokens on
  MIMIC-IV, ~130 h at the observed ~2 steps/s. Datasets whose pretraining finished inside 40 h are unaffected.

## 0.1.8

- `Date` columns are cast to `Datetime("us")` in the copy handed to `meds_reader_convert`. meds_reader 0.1.13
  aborts on them (`std::runtime_error: Unsupported type date32[day]`, exit -6), and MEDS allows them as extra
  columns: MIMIC-IV's MEDS has one, and `preprocess_data` died 12 s in. The copy is the one already made when
  value columns are missing, and the preprocessing summary lists the cast columns (`date_columns_cast`). A dataset
  that needs neither change is still read in place.

## 0.1.7

- Label times are int64 **microseconds** since 1970, not nanoseconds. Nanoseconds end in April 2262, and
  date-shifted datasets go past it: on MC-MED, whose prediction times reach the 2300s, every task failed in
  `infer_embeddings` with `OverflowError: Python int too large to convert to C long` when the task packed its
  batch into `np.int64`. `epoch_nanoseconds` becomes `epoch_microseconds`, the key columns
  `prediction_time_ns` / `event_time_ns` become `prediction_time_us` / `event_time_us`, and the label index is
  cast through `Datetime("us")`. Microseconds are the resolution of `datetime` and of MEDS times, so keys match
  exactly as before. Pretraining is unaffected; a pretrained artifact from 0.1.6 can be reused.

## 0.1.6 (unreleased)

- `scikit-learn>=1.4,<1.10`. scikit-learn 1.10 removed `LogisticRegressionCV`'s `penalty` parameter (the probe
  failed with `KeyError: 'penalty'` in a fresh environment) and moved the defaults ORA's bare
  `LogisticRegressionCV(scoring='roc_auc')` relies on (solver `lbfgs` to `auto`, `Cs` to `alphas`), so the
  readout would no longer be the source's bit for bit. The probe code now also reads `penalty` and `scores_`
  in both layouts, so a later upgrade fails the guard tests rather than the run.

## 0.1.5 (unreleased)

- A mapped function that raises in a `meds_reader` worker now fails the step instead of hanging it. The worker used
  to die without returning a result, and the parent waited on its queue forever (Zigong `preprocess_data`: 17 h 45,
  then 3 h, in `HierarchicalTokenizer.train`). The error names the exception type and code locations; its message
  is withheld, as ORA's can embed events.
- Subjects without a `MEDS_BIRTH` event, which ORA cannot process (`get_subject_birthdate` raises), are left out
  of pretraining and of embedding and fine-tuning batches instead of failing the step. Their labels get no
  representation and follow `unreachable_key_policy`. Counts are in the preprocessing summary
  (`pretrain_subjects_without_birth_left_out`, `held_out_subjects_without_birth`) and the batch reports
  (`subjects_without_birth_left_out`). On Zigong this is about 2 of 2,790 subjects.

## 0.1.4 (unreleased)

- Stage markers and periodic stack dumps in the job log (`motor._watch`). MEDS-DEV captures a step's output and
  prints it only when the step fails with an error, so a step killed at its time limit or hung left no trace of
  where it was (Zigong `preprocess_data`: 17 h 45, nothing logged). Each step now appends `[motor]` lines (step
  start and end, preprocessing stages, one line per pretraining evaluation) to the nearest ancestor's stderr when
  that is a regular file (the SLURM job log), and dumps the Python stack of every thread there every
  `MOTOR_STACK_DUMP_SECONDS` (default 1800; 0 disables). Only stage names, timings, losses and code locations are
  written. `MOTOR_DIAGNOSTIC_LOG` names the file; `MOTOR_DIAGNOSTICS=0` turns it off.

## 0.1.3 (unreleased)

- `probe.standardize` (default off, as in the source): z-score each representation feature with the fitting
  split's mean and standard deviation before `LogisticRegressionCV`; the scaling is folded into the published
  coefficients, so `predict_probe` is unchanged. Recorded in probe.json under `estimator.standardization`.
- The MEDS-DEV presets set `probe.standardize=true`, `probe.max_iter=5000`, `probe.require_convergence=false`
  and `probe_predict.allow_unconverged=true`: an unconverged probe is published and scored, and its
  convergence report is kept in the train and predict summaries.

## 0.1.2 (unreleased)

- New `unreachable_key_policy` for keys the as-of fallback cannot reach (no position of the subject at
  or before the prediction time): `error` (default) or `drop` for `probe`; `error` (default) or
  `train_prevalence` for `probe_predict` and `finetune_predict`. It applies under
  `uncovered_key_policy=asof`.
- The MEDS-DEV presets set `drop` for the probe's fit (as `linear_probe.py` does) and
  `train_prevalence` at predict time. With 0.1.1 a full dataset still refused a few labels per task.
  The counts are recorded in the step summaries.

## 0.1.1 (unreleased)

- `predict_probe` and `predict_finetune` accept `uncovered_key_policy=asof`, the rule `train_probe` already
  offered: a key no position was matched to exactly takes the latest position of its subject at or before
  its prediction time (the sources' many-to-one join), and a key with no earlier position is still refused.
  The summaries record `exactly_matched_keys` and `asof_rescued_keys`.
- The MEDS-DEV presets (`demo_True`, `demo_False`) set `asof` for `probe`, `probe_predict` and
  `finetune_predict`. On a full dataset, `error` refused every task with two labels between the same pair
  of events, and the hourly tasks almost entirely.
- The predict-time refusal no longer prints example subject IDs and prediction times; the keys are in
  `uncovered_keys.arrow` in the step's output.

## 0.1.0 (unreleased)

First release on the meds-algorithm 0.4.0a7 typed API.

- MOTOR pretrained with ORA's MOTOR loss (zilinjing/femr_chao_meds_v3 @ 5adf7c6, vendored as
  `motor._ora` with FEMR fixes 264eb13 and 37a9974).
- Two profiles sharing `preprocess_data` and `pretrain`:
  - `finetune`: `train_finetune` / `predict_finetune`, ported from meds-model-motor-ft @ 9c25013
    (finetuning path from the `original` branch @ 9697ce7e).
  - `probe`: `infer_embeddings` / `train_probe` / `predict_probe`, ported from
    meds-model-motor-lp @ d8cf883.
- Configuration as one frozen dataclass group per step; `demo_True` / `demo_False` presets for
  MEDS-DEV through `motor preset`.
- Kept from the ports: plateau and convergence gates, uncovered-key policies, dedup with the source-rule
  cross-check, integer label-time arithmetic, CPU execution through `device`.
- Removed with the old contract: per-command argument parsing, hand-written manifests, installed-commit
  assertions, trainer resume, and the persistent batch cache.
- Preprocessing adds all-null `numeric_value` / `text_value` columns (in a scratch copy) to MEDS shards
  that omit them, since ORA reads both by attribute.
- License `MIT AND Apache-2.0`.

Validation evidence is in `IMPLEMENTATION_REPORT.md`.
