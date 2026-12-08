# MOTOR

## Python API and named command

The implementation is `src/motor/motor.py`, with configuration in `config.py`.
Both concrete classes are public package exports:

```python
from motor import MOTOR, MOTORConfig

algorithm = MOTOR(MOTORConfig())
```

Run typed requests through `meds_algorithm.StepRunner.run(...)` so validation, measurements and
publication apply. Calling an implementation method directly bypasses that execution contract.
After installation, the algorithm's own `motor` command runs the CLI:

```bash
motor commands --profile finetune
```

MOTOR (time-to-event foundation model) pretrained with ORA's MOTOR loss, then fully finetuned with a task head (finetune) or read out by ORA's linear probe on frozen representations (probe).

This repository declares the **`finetune, probe`** profiles under version 4 of the minimal MEDS algorithm
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The algorithm owns every
computational choice and every intermediate payload.

## Where the code comes from

| Part | Source | Where it lives here |
|---|---|---|
| ORA (tokenizer, MOTOR task, transformer, trainer glue) | [zilinjing/femr_chao_meds_v3](https://github.com/zilinjing/femr_chao_meds_v3) `main` @ `5adf7c6`, Apache-2.0 | `src/motor/_ora/`, vendored with FEMR fixes `264eb13` and `37a9974` applied |
| Finetuning path (`train_finetune`, `predict_finetune`) | same repository, branch `original` @ `9697ce7e` (`finetune_script/`), via [meds-model-motor-ft](https://github.com/florian6973/meds-model-motor-ft) @ `9c25013` | `_finetune.py`, `_task.py`, `_dedup.py` |
| Linear probe (`infer_embeddings`, `train_probe`, `predict_probe`) | ORA `main`'s `generate_features.py` + `linear_probe.py`, via [meds-model-motor-lp](https://github.com/florian6973/meds-model-motor-lp) @ `d8cf883` | `_embeddings.py`, `_probe.py` |
| Shared pretraining (`preprocess_data`, `pretrain`) | ORA `prepare.py` / `pretrain.py`, via meds-model-motor-ft | `_backend.py`, `_data.py`, `_ontology.py` |

Every ported file starts with a header naming its source repository, commit and original path.
`motor._sources.source_revisions()` is written into every step's `summary.json`.

**License.** This package's own code is MIT (`LICENSE`). The vendored ORA code under
`src/motor/_ora/` keeps its Apache-2.0 license (`LICENSES/Apache-2.0.txt`, `NOTICE`); the package's
SPDX expression is `MIT AND Apache-2.0`.

## Installation

```bash
uv sync --extra test        # Python 3.11 or 3.12 (xformers 0.0.29.post3 has no 3.13 wheels)
```

Every dependency is on PyPI. torch is pinned to 2.6.0 with xformers 0.0.29.post3.

## Configuration and presets

`MOTORConfig` has one group per step: `preprocess`, `pretrain`, `finetune`, `finetune_predict`,
`embeddings`, `probe`, `probe_predict`. Defaults are the sources' own values (11-layer, 768-wide
transformer, 16,384-token vocabulary, 8,192 MOTOR tasks, 20-epoch pretraining with early stopping,
a 15-cell finetuning learning-rate grid, `LogisticRegressionCV(scoring="roc_auc")`).

Two packaged presets serve MEDS-DEV's `demo` flag:

```bash
motor preset demo_True     # prints the path of a smoke-sized config (2 layers, 60 steps)
motor preset demo_False    # the sources' defaults
motor pretrain --profile probe config_file="$(motor preset demo_True)" ...
```

Devices: `pretrain.device` defaults to `auto` (CUDA if visible, else CPU). Finetuning and embedding
default to `cuda:0`; set `device=cpu` (or `auto`) to run on CPU, where ORA's pure-PyTorch reference
attention is used and bf16 autocast is skipped. CPU runs are slow but complete and bit-reproducible.

Scientific guards kept from the ports:

- `finetune.require_plateau` / `finetune_predict.allow_unplateaued`: a finetune whose tuning loss
  never plateaued is refused at predict time unless explicitly allowed (recorded in the summary).
- `probe.require_convergence` / `probe_predict.allow_unconverged`: the same for the probe's solver. The
  MEDS-DEV presets turn both off since 0.1.3, so an unconverged probe is still scored; `convergence` stays
  recorded in the train and predict summaries.
- `probe.standardize`: z-score the representation with the fitting split's statistics before the
  estimator, folded back into the published coefficients (off by default, as in the source; on in the
  MEDS-DEV presets since 0.1.3, with `probe.max_iter=5000`).
- `*.uncovered_key_policy`: a requested key that no model position was matched to is an error by
  default. This happens to a second label between the same two events (one position per gap), which is
  most labels of an hourly task, and to a label before the subject's first in-vocabulary event. `asof`
  (every step, and what the MEDS-DEV presets use) scores the key from the latest position at or before
  its prediction time, the sources' many-to-one join. A key with no earlier position at all is handled
  by `*.unreachable_key_policy`: `error` (the default), `drop` from the probe's fit (as
  `linear_probe.py` does), or `train_prevalence` at predict time; the MEDS-DEV presets use the last two.
  `train_prevalence` (predict steps) fills it with the training prevalence; `drop` (the probe's training
  step) leaves it out of the fit. Counts are always recorded.
- Duplicate representations of one key are resolved by `_dedup` (most history wins) and cross-checked
  against the source's as-of rule; the disagreement is reported.

## Algorithm profile commands

- `finetune`: `preprocess_data → pretrain → train_finetune → predict_finetune`
- `probe`: `preprocess_data → pretrain → infer_embeddings → train_probe → predict_probe`

```bash
motor profiles
motor commands --profile finetune
motor <step> --profile <profile> key=value ...
```

Each profile has `algorithms/<profile>/model.yaml`. Multiple profiles share one Python package and one
registry; select one explicitly for each run. `STUB_PROFILES` tracks implementation status separately.
Read [Software contract](SPEC.md) for exact class responsibilities and step inputs.

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Profile runner (prototype)

Install `uv sync --extra orchestration --extra test`, then fill the input paths and new output directory
in `configs/runs/run.yaml`. Algorithm settings belong under `algorithm`; core validates them using
this repository's concrete Config class.

```bash
uv run motor run --dry-run
uv run motor run execution=local
# Use a NEW output_dir and configure your cluster's resources before submission:
uv run motor run execution=slurm output_dir=/runs/new-cluster-run
```

A dry run prints all resolved arguments, paths, configuration and resources without writing files or
submitting jobs. Local execution uses fresh subprocesses; Submitit submits separate dependent SLURM
jobs. See the [shared runner guide](https://meds-algorithm.readthedocs.io/en/latest/running/#profile-runner-prototype)
for stage subsets, artifact reuse, resource configuration and prototype limitations. The existing
per-step CLI and shell launcher remain available for comparison. This prototype does not implement
Hydra multirun, multi-node training or checkpoint/resume.

## Publishing this algorithm

Follow [the release guide](RELEASING.md) for package metadata, one-time PyPI Trusted Publisher setup,
installed-wheel checks, and version-tag publication. All profiles ship in the `meds-algorithm-motor`
distribution. Tests run in CI; publishing is an explicit workflow dispatch after implementation.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_index_dir` supplies only `(subject_id, prediction_time)` to inference and scoring.
- `external_labels_dir` supplies permitted training targets or explicit in-context examples.
- `external_evaluation_labels_dir`, when supplied, is used only to attach truth after scores are fixed.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the algorithm

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
https://github.com/zilinjing/femr_chao_meds_v3 @ 5adf7c6 (ORA, vendored as motor._ora); ports of florian6973/meds-model-motor-ft and florian6973/meds-model-motor-lp; MOTOR paper https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
```

The algorithm-owned surface is `src/motor/motor.py` (the typed algorithm), `src/motor/config.py`
(its immutable configuration), `algorithms/<profile>/model.yaml`, and
`tests/e2e.py`. Implement the selected profile methods, define exact intermediate compatibility checks in
`validate_inputs`,
finalize MEDS-DEV command strings, and complete the report. Remove a profile from `STUB_PROFILES` only after it runs end to end. Complete every declared profile.

For each generated test and its purpose, read [the test guide](docs/TESTING.md).

## Configuration and execution ownership

Declare typed fields/defaults in `MOTORConfig`, with `validate()` for constraints. Pass
`config_file=/path/config.yaml` to a step for a JSON/YAML values mapping; unknown fields fail. Core saves
the complete resolved config and original typed request as `config.json` and `request.json` in each
published artifact. These JSON envelopes can be reloaded with the corresponding explicit classes.

Algorithm methods receive typed requests, write payloads into `request.output.directory` (staging), and
return `PayloadMetadata`. `create_repository().run(...)` constructs a fresh algorithm and delegates to
core's runner. It owns measurements, prediction validation, optional post-score truth attachment,
metadata and publication. Never publish from inside algorithm methods or write the reserved metadata files.
Reopen fitted artifacts on each step. Test config/request round trips and execution in a fresh process.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `algorithms/<profile>/model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and executes MEDS-DEV's real command slots.
- `real_data` runs the full selected algorithm profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins MEDS-DEV PR #330's tested commit, which has the `{predicates_path}`
passthrough (PR #325). Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `algorithm_stub`-skip until implementation is complete. A completed port
must have zero `algorithm_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
task bundle for the selected dataset (for example, MIMIC-IV or NWICU in MEDS format), built upstream from
clinical ACES tasks or randomly sampled code-by-horizon tasks. The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

Final predictions must conform to MEDS evaluation, contain unique `(subject_id, prediction_time)` keys,
and exactly cover the requested evaluation index. Tests compare the actual key sets; self-reported manifest
counts are not accepted as evidence. Row order is never an association mechanism.

## Measurements

Every command manifest records monotonic wall time and sampled live process-tree memory. On Linux, peak
PSS from `/proc/*/smaps_rollup` is the primary comparison metric; aggregate RSS is retained as a
diagnostic. The measurement method and sampling interval are explicit. GPU measurements and SLURM
`MaxRSS`, when available, are separate metrics. Missing measurements are `null`; observed zero is `0`.
Time and memory are evidence, not portable test thresholds.

## Cluster execution and GitHub communication

```bash
$EDITOR slurm/config.sh
PROFILE=finetune ./slurm/submit.sh --dry-run
PROFILE=finetune ./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected algorithm profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/motor/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
