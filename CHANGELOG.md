# Changes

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
