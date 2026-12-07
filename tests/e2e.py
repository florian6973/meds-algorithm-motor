"""Algorithm-owned profile execution and fitted-feature inspection adapters."""

from collections.abc import Mapping
from pathlib import Path

from meds_algorithm.algorithms import request_type
from meds_algorithm.conformance.signal import add_split_canaries
from meds_algorithm.conformance.types import E2EResult, MEDSDevRun

from motor.config import (
    EmbeddingsSettings,
    FinetunePredictSettings,
    FinetuneSettings,
    MOTORConfig,
    PreprocessSettings,
    PretrainSettings,
    ProbePredictSettings,
    ProbeSettings,
)
from motor.motor import create_repository

from .motor_signal import build_motor_signal_dataset

SPLITS = ("train", "tuning", "held_out")

# Small, deterministic CPU configuration. CPU runs use ORA's pure-PyTorch reference attention, so
# reruns with one seed are bit-reproducible. Uncovered keys are filled/dropped rather than refused
# because core's null-world fixture places some prediction times before a subject's first
# in-vocabulary event and gives training subjects two keys that can share one inter-event gap.
FIXTURE_CONFIG = MOTORConfig(
    preprocess=PreprocessSettings(
        num_threads=1,
        vocab_size=2048,  # as presets/demo_True.yaml; 512 is all numeric bins on the null world
        num_tasks=256,
        num_bins=4,
        final_layer_size=32,
        tokens_per_batch=1024,
        val_fraction=0.2,
        window_report=False,
        meds_reader_convert_timeout_seconds=600,
    ),
    pretrain=PretrainSettings(
        n_layers=2,
        hidden_size=32,
        n_heads=2,
        intermediate_size=64,
        attention_width=32,
        learning_rate=1e-3,
        warmup_steps=2,
        max_steps=40,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=20,
        save_steps=20,
        logging_steps=10,
        bf16=False,
        device="cpu",
    ),
    finetune=FinetuneSettings(
        pretraining_lr=1e-3,
        lr_ratios=(1.0,),
        head_lr_ratios=(5.0,),
        num_epochs=6,
        patience=3,
        tokens_per_batch=1024,
        min_subjects_per_batch=1,
        num_proc=1,
        require_plateau=False,
        amp=False,
        device="cpu",
    ),
    finetune_predict=FinetunePredictSettings(
        uncovered_key_policy="train_prevalence",
        tokens_per_batch=1024,
        min_subjects_per_batch=1,
        num_proc=1,
        amp=False,
        device="cpu",
        allow_unplateaued=True,
    ),
    embeddings=EmbeddingsSettings(tokens_per_batch=1024, min_subjects_per_batch=1, num_proc=1, amp=False, device="cpu"),
    probe=ProbeSettings(uncovered_key_policy="drop"),
    probe_predict=ProbePredictSettings(uncovered_key_policy="train_prevalence"),
)


def build_fixture(root: Path, **kwargs) -> tuple[Path, Path, dict[str, str]]:
    """MOTOR-shaped signal dataset (birth event, irregular daily spacing) with split canaries."""
    meds, labels = build_motor_signal_dataset(Path(root), **kwargs)
    return meds, labels, add_split_canaries(meds)


def run_e2e(tmp_path, *, profile: str, seed: int = 0, config: MOTORConfig = FIXTURE_CONFIG, fixture_kwargs=None, **inputs):
    """Run every step of ``profile`` through the core runner, one fresh algorithm instance per step."""
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    canaries = {}
    if "external_meds_dir" not in inputs:
        meds, labels, canaries = build_fixture(tmp_path / "fixture", **(fixture_kwargs or {}))
        inputs = {"external_meds_dir": meds, "external_labels_dir": labels, **inputs}
    if "config_file" not in inputs:
        inputs["config_file"] = config.save(tmp_path / "config.json")
    splits = list(inputs.pop("splits", None) or ["held_out"])
    inputs = {**inputs, "seed": seed}
    labels = inputs["external_labels_dir"]
    index = inputs.get("external_index_dir") or labels
    evaluation = inputs.get("external_evaluation_labels_dir") or labels
    predicates = inputs.get("external_predicates_file")
    common = {"config_file": inputs["config_file"], "seed": seed}
    out = {
        "preprocess_data": tmp_path / "data",
        "pretrain": tmp_path / "pretrained",
        "train_finetune": tmp_path / "algorithm",
        "train_probe": tmp_path / "algorithm",
        "infer_embeddings": tmp_path / "embeddings",
        "predict_finetune": tmp_path / "predictions",
        "predict_probe": tmp_path / "predictions",
    }
    predicted = {"external_index_dir": index, "splits": splits, "external_evaluation_labels_dir": evaluation}
    arguments = {
        "preprocess_data": {"external_meds_dir": inputs["external_meds_dir"]}
        | ({"external_predicates_file": predicates} if predicates else {}),
        "pretrain": {"input_data_dir": out["preprocess_data"]},
        "train_finetune": {
            "input_data_dir": out["preprocess_data"],
            "input_pretrained_algorithm_dir": out["pretrain"],
            "external_labels_dir": labels,
        },
        "predict_finetune": {
            "input_data_dir": out["preprocess_data"],
            "input_finetuned_algorithm_dir": out["train_finetune"],
            **predicted,
        },
        "infer_embeddings": {
            "input_data_dir": out["preprocess_data"],
            "input_pretrained_algorithm_dir": out["pretrain"],
            "external_index_dir": index,
            "splits": list(dict.fromkeys(["train", "tuning", *splits])),
        },
        "train_probe": {"input_embeddings_dir": out["infer_embeddings"], "external_labels_dir": labels},
        "predict_probe": {
            "input_embeddings_dir": out["infer_embeddings"],
            "input_probe_algorithm_dir": out["train_probe"],
            **predicted,
        },
    }
    repository = create_repository()
    artifacts = {}
    for step in repository.profile_commands(profile):
        args = {k: v for k, v in arguments[step].items() if v is not None}
        output_argument = request_type(profile, step).output_argument
        artifacts[step] = repository.run(step, {**args, **common, output_argument: out[step]}, profile=profile).directory
    return E2EResult(artifacts=artifacts, labels_dir=Path(evaluation), splits=splits, inputs=inputs, canaries=canaries)


def fitted_codes(artifacts: Mapping[str, Path]) -> set[str]:
    """Codes the train-only fit selected: the tokenizer vocabulary and MOTOR's pretraining task set."""
    data = Path(artifacts["preprocess_data"])
    codes = set()
    for name in ("vocabulary_codes.txt", "motor_tasks.txt"):
        codes |= {line for line in (data / name).read_text(encoding="utf-8").splitlines() if line}
    return codes


def prepare_meds_dev_run(meds_dev, tmp_path, *, profile: str):
    """One ``meds-dev-model mode=full`` run of the registered descriptor on the synthetic fixture."""
    meds, labels, _ = build_fixture(Path(tmp_path) / "fixture")
    output = Path(tmp_path) / "meds-dev-run"
    args = [
        f"dataset_dir={meds}",
        f"labels_dir={labels}",
        f"output_dir={output}",
        "dataset_name=synthetic",
        "task_name=signal",
        "dataset_type=full",
        "mode=full",
        "demo=true",
    ]
    return MEDSDevRun(
        args=args,
        predictions_dir=output / "synthetic" / "signal" / "predict" / "predictions",
        labels_dir=labels,
        splits=["held_out"],
    )
