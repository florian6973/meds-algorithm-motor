"""MOTOR on the meds-algorithm typed API: one pretraining, then a finetune or a linear-probe readout.

Step bodies are ports of the two old-contract repositories' command classes
(florian6973/meds-model-motor-ft@9c25013 ``src/motor_ft/commands.py`` and
florian6973/meds-model-motor-lp@d8cf883 ``src/motor_lp/commands.py``): the scientific checks they made
(plateau, convergence, uncovered keys, dedup cross-checks) are kept; manifests, staging, argument
parsing and measurements now belong to meds-algorithm core. Heavy imports (torch, xformers,
meds_reader, ORA) stay inside the step helpers so the contract layer imports anywhere.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from meds_algorithm import AlgorithmRepository, FinetuneAlgorithm, PayloadMetadata, ProbeAlgorithm
from meds_algorithm.requests import (
    InferEmbeddingsRequest,
    PredictFinetuneRequest,
    PredictProbeRequest,
    PreprocessDataRequest,
    PretrainRequest,
    TrainFinetuneRequest,
    TrainProbeRequest,
)

from . import _data as io
from . import _sources
from .config import MOTORConfig

logger = logging.getLogger(__name__)

PAYLOAD_VERSION = 1
FORMATS = {
    "patients": "motor.prepared_data",  # keyed by meds_algorithm.ArtifactType value
    "pretrained_algorithm": "motor.pretrained_model",
    "finetuned_algorithm": "motor.finetuned_model",
    "embeddings": "motor.embeddings",
    "probe_algorithm": "motor.linear_probe",
}
PREDICTIONS = PayloadMetadata("meds_evaluation.binary_predictions", 1)
KEYS = ("subject_id", "prediction_time")
PROBABILITY = "predicted_boolean_probability"
SUMMARY_FILE = "summary.json"
# Arrow IPC, not Parquet: every *.parquet in a predictions artifact is read as a prediction shard.
UNCOVERED_FILE = "uncovered_keys.arrow"


def _payload(kind: str) -> PayloadMetadata:
    return PayloadMetadata(FORMATS[kind], PAYLOAD_VERSION)


def _summarize(directory: Path, step: str, summary: dict[str, Any]) -> None:
    summary = {"step": step, "source": _sources.source_revisions(), **summary}
    io.write_json(Path(directory) / SUMMARY_FILE, summary)


def _labels(labels, splits) -> Any:
    """Training/tuning labels for ``splits``, normalized the way the ported code expects."""
    import polars as pl

    frames = [labels.read(split) for split in splits]
    frame = pl.concat([f.select(*KEYS, io.LABEL_VALUE_COLUMN) for f in frames], how="vertical_relaxed")
    frame = frame.with_columns(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("prediction_time").cast(pl.Datetime("us")),
        pl.col(io.LABEL_VALUE_COLUMN).cast(pl.Boolean),
    )
    if frame.height == 0:
        raise ValueError(f"splits {list(splits)} selected no labels")
    if frame[io.LABEL_VALUE_COLUMN].null_count():
        raise ValueError(f"splits {list(splits)} carry null {io.LABEL_VALUE_COLUMN} values")
    return frame.unique(subset=list(KEYS), keep="first").sort(list(KEYS))


def _requested(index) -> Any:
    """The requested evaluation keys only; the model never sees an outcome at prediction time."""
    import polars as pl

    return (
        index.read()
        .select(*KEYS)
        .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))
        .unique(keep="first")
        .sort(list(KEYS))
    )


def _write_predictions(
    directory: Path,
    requested,
    covered,
    uncovered,
    *,
    policy: str,
    fallback: float,
    threshold: float,
    stage: str,
    unreachable: str = "error",
) -> dict[str, Any]:
    """Exactly one row per requested key, joined on the key (never by row order)."""
    import polars as pl

    # Under `asof`, what is still uncovered had no position at or before it; `unreachable` decides
    # whether that refuses or is filled with the training prevalence like `train_prevalence` does.
    if uncovered.height and (policy == "error" or (policy == "asof" and unreachable != "train_prevalence")):
        uncovered.select(*KEYS).write_ipc(Path(directory) / UNCOVERED_FILE)
        # `asof` refuses its remainder, as it does in train_probe: a key whose subject has no
        # position at or before it has nothing to borrow, and scoring it anyway would be a fill.
        applied = " even after the as-of fallback" if policy == "asof" else ""
        raise RuntimeError(
            f"{stage}: {uncovered.height} of {requested.height} requested keys received no "
            f"prediction{applied} (listed in {UNCOVERED_FILE}). A key goes unpredicted when no batch "
            "window placed a position at its prediction time. uncovered_key_policy=asof scores it "
            "from the latest position at or before that time (the source's rule); "
            "uncovered_key_policy=train_prevalence fills it with the training prevalence, and with "
            "asof, unreachable_key_policy=train_prevalence fills only what asof cannot reach. Counts "
            "are recorded either way."
        )
    scored = covered.select(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("prediction_time").cast(pl.Datetime("us")),
        pl.col("probability").cast(pl.Float64).alias(PROBABILITY),
    )
    frame = requested.join(scored, on=list(KEYS), how="left")
    filled = frame[PROBABILITY].null_count()
    frame = frame.with_columns(pl.col(PROBABILITY).fill_null(float(fallback))).with_columns(
        (pl.col(PROBABILITY) >= threshold).alias("predicted_boolean_value")
    )
    if frame.height != requested.height:
        raise RuntimeError(f"wrote {frame.height} predictions for {requested.height} requested keys")
    frame.select(*KEYS, "predicted_boolean_value", PROBABILITY).write_parquet(Path(directory) / "predictions.parquet")
    if uncovered.height:
        uncovered.select(*KEYS).write_ipc(Path(directory) / UNCOVERED_FILE)
    return {
        "requested_keys": requested.height,
        "scored_keys": covered.height,
        "uncovered_keys": uncovered.height,
        "filled_keys": int(filled),
        "uncovered_key_policy": policy,
        "unreachable_key_policy": unreachable,
        "fill_value": float(fallback) if filled else None,
        "decision_threshold": threshold,
    }


class MOTOR(FinetuneAlgorithm, ProbeAlgorithm):
    name = "motor"
    config_type = MOTORConfig

    def validate_inputs(self, request) -> None:
        super().validate_inputs(request)
        for argument, artifact in request.artifact_inputs():
            manifest = artifact.read_manifest()
            kind = manifest["artifact"]["type"]
            expected = f"{FORMATS[kind]}/v{PAYLOAD_VERSION}" if kind in FORMATS else None
            if expected and manifest["artifact"]["payload_format"] != expected:
                raise ValueError(f"{argument}: expected payload {expected}, got {manifest['artifact']['payload_format']}")
        if isinstance(request, PreprocessDataRequest):
            io.assert_meds_dataset(request.meds_dir)

    # ------------------------------------------------------------------ shared steps

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """``meds_reader_convert`` + ``prepare.py``: flat ontology, tokenizer, MOTOR task, batches."""
        from . import _backend

        out = request.output.directory
        settings = self.config.preprocess
        logger.info("preprocess_data: converting %s and fitting on splits %s", request.meds_dir, settings.pretrain_splits)
        summary = _backend.run_preprocess(meds_dir=request.meds_dir, destination=out, settings=settings)
        logger.info(
            "preprocess_data: vocabulary %s, MOTOR tasks %s, train/val batches %s/%s",
            summary["tokenizer"]["vocab_size"],
            summary["motor_task"]["fitted_tasks"],
            summary["batches"]["train"],
            summary["batches"]["val"],
        )
        _summarize(out, "preprocess_data", summary)
        return _payload("patients")

    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        """``pretrain.py --loss_type motor``; publishes the best checkpoint as ``motor_model``."""
        from . import _backend

        out = request.output.directory
        with tempfile.TemporaryDirectory(prefix="motor-trainer-") as checkpoints:
            summary = _backend.run_pretrain(
                data_dir=request.data.directory,
                destination=out,
                checkpoint_dir=Path(checkpoints),
                settings=self.config.pretrain,
                seed=request.execution.seed,
            )
        summary.pop("checkpoint_dir", None)
        logger.info(
            "pretrain: %s steps, stop reason %s, best eval loss %s",
            summary["steps"],
            summary["stopping"]["reason"],
            summary["best_eval_loss"],
        )
        _summarize(out, "pretrain", summary)
        return _payload("pretrained_algorithm")

    # ------------------------------------------------------------------ finetune

    def train_finetune(self, request: TrainFinetuneRequest) -> PayloadMetadata:
        """``finetuning.py`` (branch ``original``): LR grid, early stopping on tuning log-loss."""
        from . import _finetune

        settings = self.config.finetune
        out = request.output.directory
        summary = _finetune.run_supervised_train(
            data_dir=request.data.directory,
            pretrained_dir=request.pretrained.directory,
            destination=out,
            train_labels=_labels(request.labels, settings.train_splits),
            validation_labels=_labels(request.labels, settings.validation_splits),
            settings=settings,
            seed=request.execution.seed,
        )
        logger.info("train_finetune: selected %s, plateau %s", summary["selected"], summary["plateau"]["plateaued"])
        _summarize(out, "train_finetune", summary)
        return _payload("finetuned_algorithm")

    def predict_finetune(self, request: PredictFinetuneRequest) -> PayloadMetadata:
        from . import _backend, _finetune

        settings = self.config.finetune_predict
        out = request.output.directory
        requested = _requested(request.index)
        covered, uncovered, summary = _finetune.run_predict(
            model_dir=request.fitted_algorithm.directory,
            reader_dir=request.data.directory / _backend.MEDS_READER_DIR,
            requested_labels=requested,
            destination=out,
            settings=settings,
        )
        plateau = summary.get("plateau") or {}
        if not plateau.get("plateaued") and not settings.allow_unplateaued:
            raise RuntimeError(
                "the finetuned model this prediction would come from never plateaued, so its score cannot "
                f"be told apart from an undertrained one: {plateau.get('reason')}. Raise the epoch budget "
                "and re-run train_finetune, or set finetune_predict.allow_unplateaued=true (recorded)."
            )
        summary["coverage"] = _write_predictions(
            out,
            requested,
            covered,
            uncovered,
            policy=settings.uncovered_key_policy,
            fallback=float(summary["train_prevalence"]),
            threshold=settings.decision_threshold,
            stage="predict_finetune",
            unreachable=settings.unreachable_key_policy,
        )
        summary["allow_unplateaued"] = settings.allow_unplateaued
        _summarize(out, "predict_finetune", summary)
        return PREDICTIONS

    # ------------------------------------------------------------------ probe

    def infer_embeddings(self, request: InferEmbeddingsRequest) -> PayloadMetadata:
        """``generate_features.py``: frozen final-layer representations at every requested key."""
        from . import _embeddings

        out = request.output.directory
        summary = _embeddings.run_infer(
            data_dir=request.data.directory,
            pretrained_dir=request.pretrained.directory,
            destination=out,
            labels=_requested(request.index),
            settings=self.config.embeddings,
        )
        logger.info("infer_embeddings: %s", summary["coverage"])
        _summarize(out, "infer_embeddings", summary)
        return _payload("embeddings")

    def train_probe(self, request: TrainProbeRequest) -> PayloadMetadata:
        """``linear_probe.py``: ``LogisticRegressionCV(scoring='roc_auc')`` on the frozen representations."""
        from . import _probe

        settings = self.config.probe
        out = request.output.directory
        summary = _probe.run_supervised_train(
            inference_dir=request.embeddings.directory,
            destination=out,
            train_labels=_labels(request.labels, settings.train_splits),
            validation_labels=_labels(request.labels, settings.validation_splits),
            settings=settings,
        )
        logger.info("train_probe: selected C %s, converged %s", summary["selection"]["selected_c"], summary["convergence"]["converged"])
        _summarize(out, "train_probe", summary)
        return _payload("probe_algorithm")

    def predict_probe(self, request: PredictProbeRequest) -> PayloadMetadata:
        from . import _probe

        settings = self.config.probe_predict
        out = request.output.directory
        requested = _requested(request.index)
        covered, uncovered, summary = _probe.run_predict(
            model_dir=request.fitted_algorithm.directory,
            requested_labels=requested,
            destination=out,
            settings=settings,
            inference_dir=request.embeddings.directory,
        )
        summary["coverage"] = _write_predictions(
            out,
            requested,
            covered,
            uncovered,
            policy=settings.uncovered_key_policy,
            fallback=float(summary["train_prevalence"]),
            threshold=settings.decision_threshold,
            stage="predict_probe",
            unreachable=settings.unreachable_key_policy,
        )
        summary["allow_unconverged"] = settings.allow_unconverged
        _summarize(out, "predict_probe", summary)
        return PREDICTIONS


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "finetune": MOTOR,
    "probe": MOTOR,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
