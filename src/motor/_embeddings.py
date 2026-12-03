# Ported from florian6973/meds-model-motor-lp@d8cf883bdfd66c33dedb0370f29ac35777a0248c src/motor_lp/embeddings.py
# (originally ported from ORA (zilinjing/femr_chao_meds_v3@5adf7c6) src/ora/omop_meds_tutorial/evaluation/common/generate_features.py and src/ora/models/architecture/embedding.py::compute_features).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Licensed under this package's MIT license.
"""``infer``: one frozen forward pass, and the representation store it publishes.

Ported from ``florian6973/femr_chao_meds_v3`` @ ``5adf7c6``,
``src/ora/omop_meds_tutorial/evaluation/common/generate_features.py`` and the
``motor._ora.models.architecture.embedding.compute_features`` it calls. That is ORA's own feature
extraction for its own linear probe: load the pretrained encoder with a parameterless
``labeled_subjects`` head, run the batches under ``torch.no_grad()``, and keep
``result["representations"]`` -- the encoder's final-layer output at each label's position.

Two things differ from that script, both recorded in ``config.STATIC_DEVIATIONS["infer"]``: the task
is MOTOR-FT's ``LabeledSubjectTaskWithLabels`` so every emitted position carries the
``prediction_time`` it was matched to, and the output is a memory-mappable ``.npy`` matrix beside a
parquet key index rather than one pickled dict.

**The gradient never flows here and there is no optimiser.** That is the whole difference from
MOTOR-FT's ``supervised_train``, and the instrument that proves the encoder is the same one is
``verify_encoder_weights`` plus the checkpoint digest recorded in the artifact.

Imports are inside functions: this module is reachable on aarch64, where the stack is not.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import _sources as cfg  # noqa: F401  (kept for symmetry with motor_lp.probe)
from . import _data as io
from . import _dedup as dedup_module

#: What ``FEMRModel.create_task_head`` must be told to build: a head with no parameters, so nothing
#: sits between the encoder's final layer and the stored representation. ``run.sh`` passes exactly
#: this to ``generate_features.py``. The dispatch is on ``loss_type``, not on
#: ``task_config.task_type``, so this value -- not the task config -- is what decides which head
#: exists.
FEATURE_LOSS_TYPE = "labeled_subjects"

EMBEDDINGS_DIR = "embeddings"
FEATURES_FILE = "features.npy"
INDEX_FILE = "index.parquet"
METADATA_FILE = "embeddings.json"

#: Columns of the published key index. One row per emitted position, before any deduplication:
#: overlapping windows mean one label can appear more than once, and collapsing that here would
#: destroy the only evidence it happened.
INDEX_COLUMNS = (
    "subject_id",
    "prediction_time_ns",
    "event_time_ns",
    "context_positions",
    "row_order",
)


# ------------------------------------------------------------------------------- weight integrity


def _read_checkpoint_tensors(model_path: Path) -> dict[str, Any]:
    """Read the published checkpoint's tensors, whichever format it was written in."""
    import torch

    safetensors_path = Path(model_path) / "model.safetensors"
    if safetensors_path.is_file():
        from safetensors.torch import load_file

        return load_file(str(safetensors_path))
    binary_path = Path(model_path) / "pytorch_model.bin"
    if binary_path.is_file():
        return torch.load(str(binary_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"no model.safetensors or pytorch_model.bin under {model_path}")


def checkpoint_identity(model_path: Path) -> dict[str, Any]:
    """**Protocol condition 3.** The backbone checkpoint, by content.

    "MOTOR-LP used the same weights as MOTOR-FT" is the load-bearing claim of this whole arm, and a
    directory path is not evidence for it: the run directory can be copied, re-run or re-pointed
    without anything downstream noticing. A SHA-256 of the weights file is evidence, it is cheap,
    and it travels in every artifact from ``infer`` onwards so a reader holding only the predictions
    manifest can still check it against MOTOR-FT's.
    """
    model_path = Path(model_path)
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_path / name
        if not candidate.is_file():
            continue
        digest = hashlib.sha256()
        with open(candidate, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        return {
            "path": str(candidate.resolve()),
            "file": name,
            "bytes": candidate.stat().st_size,
            "sha256": "sha256:" + digest.hexdigest(),
        }
    raise FileNotFoundError(f"no model.safetensors or pytorch_model.bin under {model_path}")


def verify_encoder_weights(model, encoder_attribute: str, model_path: Path) -> dict[str, Any]:
    """Prove the pretrained encoder actually reached the model in memory.

    Ported unchanged from MOTOR-FT, where it guards a finetune. It matters at least as much here: an
    untrained backbone and a correctly loaded one produce the same shapes, the same log lines and a
    plausible AUROC, and a probe on random features is exactly the kind of result that would be read
    as "the readout does not explain the gap". ``from_pretrained`` reports mismatched keys only as a
    warning, and this port hands it a ``task_config`` that deliberately does not match the
    checkpoint's MOTOR head, so "unexpected keys" is the *expected* message and a real encoder
    mismatch would be invisible in it.

    So the encoder's tensors are compared against the file's, element by element.
    """
    import torch

    checkpoint = _read_checkpoint_tensors(model_path)
    prefix = f"{encoder_attribute}."
    expected = {key: value for key, value in checkpoint.items() if key.startswith(prefix)}
    if not expected:
        raise RuntimeError(
            f"the checkpoint at {model_path} holds no tensors under {prefix!r}; its keys start with "
            f"{sorted({key.split('.')[0] for key in checkpoint})}. The encoder cannot be verified, "
            "and an unverified encoder is indistinguishable from an untrained one."
        )
    loaded = dict(model.state_dict())
    mismatched: list[str] = []
    missing: list[str] = []
    for key, value in expected.items():
        actual = loaded.get(key)
        if actual is None:
            missing.append(key)
        elif actual.shape != value.shape or not torch.equal(actual.detach().cpu(), value.cpu()):
            mismatched.append(key)
    if missing or mismatched:
        raise RuntimeError(
            f"the pretrained encoder did not load: {len(missing)} of {len(expected)} tensors are "
            f"absent from the model and {len(mismatched)} differ from the checkpoint.\n"
            f"First absent: {missing[:5]}\nFirst differing: {mismatched[:5]}\n"
            "Extracting representations from randomly initialised weights produces a complete, "
            "plausible score that nothing downstream can distinguish from a real one, so this is "
            "refused."
        )
    dropped = sorted({key.split(".")[0] for key in checkpoint if not key.startswith(prefix)})
    return {
        "encoder_attribute": encoder_attribute,
        "checkpoint": str(Path(model_path).resolve()),
        "encoder_tensors_verified": len(expected),
        "encoder_parameters": int(sum(value.numel() for value in expected.values())),
        "checkpoint_top_level_keys_not_loaded": dropped,
        "basis": "element-wise torch.equal against the checkpoint file, not a from_pretrained warning",
    }


def load_frozen_model(model_path: Path, task):
    """Load the pretrained encoder with a parameterless head and freeze it.

    Uses the repository's own ``load_ora_model_with_compat`` rather than ``from_pretrained``, which
    is what ``compute_features`` does [read]. Three things it handles that ``from_pretrained`` does
    not: it passes ``loss_type`` through to the constructor -- and ``FEMRModel.create_task_head``
    dispatches on ``loss_type``, not on ``task_config.task_type``, so a head chosen any other way is
    the wrong head; it drops the checkpoint's MOTOR ``task_model.*`` tensors explicitly
    (``drop_task_head=True``, which ``compute_features`` also passes); and it renames legacy
    ``transformer.*`` keys to ``backbone.*``.
    """
    from motor._ora.models.architecture.embedding import FEMRModel
    from motor._ora.models.architecture.rewrite_stat_dict import load_ora_model_with_compat

    from ._task import FrozenEncoderModel

    model, load_report = load_ora_model_with_compat(
        str(model_path),
        model_cls=FEMRModel,
        task_config=task.get_task_config(),
        loss_type=FEATURE_LOSS_TYPE,
        drop_task_head=True,
    )
    hidden_size = int(model.hidden_size)
    frozen = FrozenEncoderModel(model, hidden_size)
    report = verify_encoder_weights(model, frozen.encoder_attribute, Path(model_path))
    report["hidden_size"] = hidden_size
    report["loss_type"] = FEATURE_LOSS_TYPE
    report["renamed_keys"] = len(load_report.renamed_keys)
    report["dropped_task_head_keys"] = len(load_report.dropped_keys)
    report["missing_keys"] = list(load_report.missing_keys)[:10]
    report["unexpected_keys"] = list(load_report.unexpected_keys)[:10]
    # Frozen in fact, not only in intent. requires_grad=False everywhere and eval() means a
    # forward pass cannot accumulate a gradient even if a caller wrapped it in one.
    trainable = 0
    for parameter in frozen.parameters():
        if parameter.requires_grad:
            trainable += 1
        parameter.requires_grad_(False)
    frozen.eval()
    report["parameters_frozen"] = trainable
    report["trainable_parameters_after_freeze"] = sum(
        1 for parameter in frozen.parameters() if parameter.requires_grad
    )
    return frozen, report


# ------------------------------------------------------------------------------------- batching


def build_batches(
    *,
    reader_dir: Path,
    model_path: Path,
    ontology_path: Path,
    labels_frame,
    observation_window: int | None,
    tokens_per_batch: int,
    min_subjects_per_batch: int,
    num_proc: int,
    cache_dir: Path | None,
    name: str,
):
    """Tokenise and window one label set. Returns ``(batches, processor, task, report)``.

    Identical to MOTOR-FT's, and deliberately so: the batches decide which positions exist, and a
    readout ablation that windowed differently would not be a readout ablation.
    """
    import pickle

    import datasets

    import motor._ora.models.processor
    import motor._ora.models.tokenizer

    from . import _backend as backend
    from ._task import LabeledSubjectTaskWithLabels, labels_from_frame

    with open(ontology_path, "rb") as handle:
        ontology = pickle.load(handle)
    tokenizer = motor._ora.models.tokenizer.HierarchicalTokenizer.from_pretrained(
        str(model_path), ontology=ontology
    )
    labels = labels_from_frame(labels_frame)
    task = LabeledSubjectTaskWithLabels(labels, observation_window=observation_window)
    processor = motor._ora.models.processor.FEMRBatchProcessor(tokenizer, task=task)

    cached = None if cache_dir is None else Path(cache_dir) / f"{name}_batches"
    if cached is not None and cached.is_dir():
        batches = datasets.Dataset.load_from_disk(str(cached))
        source = f"cache:{cached}"
    else:
        convert_procs = backend.convert_num_proc(num_proc)
        with backend.subject_database(reader_dir, num_proc) as database:
            filtered = database.filter(sorted({int(label["subject_id"]) for label in labels}))
            batches = processor.convert_dataset(
                filtered,
                tokens_per_batch=tokens_per_batch,
                min_subjects_per_batch=min_subjects_per_batch,
                num_proc=convert_procs,
            )
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            batches.save_to_disk(str(cached))
        source = "built"
    batches.set_format("pt")
    report = {
        "name": name,
        "requested_labels": int(labels_frame.height),
        "subjects": len({int(label["subject_id"]) for label in labels}),
        "batches": len(batches),
        "tokens_per_batch": tokens_per_batch,
        "min_subjects_per_batch": min_subjects_per_batch,
        "max_length": tokens_per_batch // min_subjects_per_batch,
        "observation_window": observation_window,
        "source": source,
        "tokenizer_digest": io.directory_digest(Path(model_path), ("dictionary.msgpack",)),
    }
    return batches, processor, task, report


def make_loader(batches, processor, num_workers: int):
    import torch.utils.data

    return torch.utils.data.DataLoader(
        batches,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=processor.collate,
        shuffle=False,
    )


def _context_positions(batch):
    """Positions of this subject's history in front of each label, within its window.

    Attention is block-diagonal per subject, so a label at index ``i`` inside a subject block that
    starts at ``b`` can see ``i - b + 1`` positions. That is what distinguishes two copies of the
    same label emitted by two overlapping windows, and it is why this is computed here rather than
    reconstructed later from event times, which are identical across those copies.
    """
    import numpy as np

    lengths = np.asarray(batch["transformer"]["subject_lengths"]).reshape(-1)
    label_indices = np.asarray(batch["transformer"]["label_indices"]).reshape(-1)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]) if lengths.size else np.zeros(0, dtype=int)
    block = np.searchsorted(np.cumsum(lengths), label_indices, side="right")
    block = np.clip(block, 0, max(len(starts) - 1, 0))
    return (label_indices - starts[block] + 1).astype("int64")


def extract(model, loader, device, *, use_amp: bool) -> dict[str, Any]:
    """One frozen forward pass over every batch. Returns the raw per-position output."""
    import numpy as np
    import torch

    from ._task import to_device

    model.eval()
    representations: list[Any] = []
    subject_ids: list[int] = []
    prediction_times: list[int] = []
    event_times: list[int] = []
    contexts: list[int] = []

    with torch.no_grad():
        for batch in loader:
            if "batch" in batch:
                batch = batch["batch"]
            task = batch["task"]

            def _column(name, task=task):
                value = task[name]
                if hasattr(value, "cpu"):
                    value = value.cpu().numpy()
                return np.asarray(value).reshape(-1)

            subject_ids.extend(int(value) for value in _column("subject_ids"))
            prediction_times.extend(int(value) for value in _column("prediction_timestamps"))
            event_times.extend(int(value) for value in _column("event_timestamps"))
            contexts.extend(int(value) for value in _context_positions(batch))

            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                features = model(batch)
            # float() before leaving the device: numpy has no bfloat16, and a silent failure here
            # would be an exception rather than a wrong number -- but the cast is also where the
            # autocast regime stops, so it is done in one place.
            representations.append(features.float().cpu().numpy())

    if not representations:
        raise RuntimeError(
            "the inference loader yielded no labelled positions. The batch generator silently skips "
            "any batch whose task data is empty, so an empty pass means no requested label survived "
            "windowing -- check the cohort against the extract rather than the loop."
        )
    matrix = np.concatenate(representations, axis=0)
    if matrix.shape[0] != len(subject_ids):
        raise RuntimeError(
            f"the encoder returned {matrix.shape[0]} representations for {len(subject_ids)} label "
            "positions; the batch's label_indices and its task bookkeeping have come apart"
        )
    return {
        "features": matrix,
        "subject_ids": subject_ids,
        "prediction_times": prediction_times,
        "event_times": event_times,
        "context_positions": contexts,
    }


# ---------------------------------------------------------------------------- representation store


def write_embeddings(destination: Path, extracted: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """Publish the representation matrix and its key index.

    One ``.npy`` matrix plus a parquet index rather than the source's pickled dict: the matrix is
    memory-mappable, the index is inspectable on its own, and neither needs an unpickler that
    happens to have numpy's version.
    """
    import numpy as np
    import polars as pl

    payload = Path(destination) / EMBEDDINGS_DIR
    payload.mkdir(parents=True, exist_ok=True)
    features = np.ascontiguousarray(np.asarray(extracted["features"], dtype=np.float32))
    np.save(payload / FEATURES_FILE, features, allow_pickle=False)
    index = pl.DataFrame(
        {
            "subject_id": pl.Series(extracted["subject_ids"], dtype=pl.Int64),
            "prediction_time_ns": pl.Series(extracted["prediction_times"], dtype=pl.Int64),
            "event_time_ns": pl.Series(extracted["event_times"], dtype=pl.Int64),
            "context_positions": pl.Series(extracted["context_positions"], dtype=pl.Int64),
        }
    ).with_row_index("row_order").with_columns(pl.col("row_order").cast(pl.Int64))
    index.write_parquet(payload / INDEX_FILE)
    io.write_json(payload / METADATA_FILE, metadata)
    return {"rows": int(features.shape[0]), "feature_dim": int(features.shape[1])}


def read_embeddings(inference_dir: Path | str):
    """``(index, features, metadata)`` from a published inference artifact.

    ``features`` is memory-mapped: a probe reads a few thousand rows out of it and there is no
    reason to page in a matrix that a full extract can make large.
    """
    import numpy as np
    import polars as pl

    payload = Path(inference_dir) / EMBEDDINGS_DIR
    if not payload.is_dir():
        raise FileNotFoundError(
            f"{payload} does not exist; {inference_dir} is not a published inference artifact"
        )
    index = pl.read_parquet(payload / INDEX_FILE)
    missing = [column for column in INDEX_COLUMNS if column not in index.columns]
    if missing:
        raise RuntimeError(f"{payload / INDEX_FILE} is missing {missing}; got {index.columns}")
    features = np.load(payload / FEATURES_FILE, mmap_mode="r")
    metadata = json.loads((payload / METADATA_FILE).read_text())
    if features.shape[0] != index.height:
        raise RuntimeError(
            f"{FEATURES_FILE} has {features.shape[0]} rows and {INDEX_FILE} has {index.height}; the "
            "matrix and its keys disagree, and row order is not an association mechanism"
        )
    # ``row_order`` is what associates a key with a matrix row, and every consumer gathers by it.
    # That only holds while the index is stored in matrix order, which is how it is written -- so
    # the invariant is asserted here rather than assumed, because the failure would be a complete,
    # plausible set of probabilities attached to the wrong keys.
    expected = np.arange(index.height, dtype="int64")
    if index.height and not np.array_equal(index["row_order"].to_numpy(), expected):
        raise RuntimeError(
            f"{INDEX_FILE}'s row_order is not 0..{index.height - 1} in order, so it no longer "
            f"indexes {FEATURES_FILE}. Re-run infer; do not reorder a published inference artifact."
        )
    return index, features, metadata


def asof_fallback(index, uncovered):
    """The source's own rule, for labels no position was matched to exactly.

    ``featurizers.core.join_labels`` (and ``femr``'s identical copy) map each label to the latest
    representation of that subject whose event time does not exceed the label's prediction time.
    That join is **many-to-one**: one position can serve several labels. This port's primary rule is
    one-to-one -- each position records the single ``prediction_time`` it was matched to -- which is
    what lets predictions be keyed on equality, and is also why it can leave a label with nothing.

    The gap is narrow and real. Two labels for one subject that fall between the SAME pair of
    consecutive events produce **one** position: the base class consumes both labels there and the
    subclass consumes one, so under an as-of join both are covered and under an equality join the
    second is not. `[measured against the installed classes; see
    tests/test_ora_api_contract.py::test_two_labels_in_one_event_gap_emit_a_single_position]`

    Returns the uncovered keys with a ``row_order`` where one could be found, and null where not:
    a label before the subject's first representable event has no earlier position to borrow.
    """
    import polars as pl

    if uncovered.height == 0:
        return uncovered.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("row_order"),
            pl.lit(None, dtype=pl.Int64).alias("context_positions"),
        )
    # Among several positions at the same event time, prefer the most-conditioned one -- the same
    # tie-break the primary rule uses, so a rescued label is scored from the window a matched label
    # would have been scored from.
    candidates = (
        index.sort(["subject_id", "event_time_ns", "context_positions", "row_order"])
        .group_by(["subject_id", "event_time_ns"], maintain_order=True)
        .last()
        .sort(["subject_id", "event_time_ns"])
    )
    import inspect

    options = {}
    if "check_sortedness" in inspect.signature(pl.DataFrame.join_asof).parameters:
        # polars cannot verify sortedness when `by` groups are given and says so. Both frames are
        # sorted immediately above, so the check is declined explicitly rather than left as a
        # warning nobody reads -- and the assertion below is what actually guards it.
        options["check_sortedness"] = False
    rescued = uncovered.sort(["subject_id", "prediction_time_ns"]).join_asof(
        candidates.select("subject_id", "event_time_ns", "row_order", "context_positions"),
        left_on="prediction_time_ns",
        right_on="event_time_ns",
        by="subject_id",
        strategy="backward",
        **options,
    )
    # **The temporal boundary, on the rescue path too.** `join_asof` on unsorted input returns the
    # wrong row rather than raising, so the property the join exists to provide is asserted rather
    # than assumed: a borrowed representation must never come from after its own label's prediction
    # time. This is the same guarantee `tests/test_label_horizon.py` holds for the primary path, and
    # it is the one whose failure would be leakage rather than an error.
    matched = rescued.filter(pl.col("row_order").is_not_null())
    if matched.height:
        late = matched.filter(pl.col("event_time_ns") > pl.col("prediction_time_ns"))
        if late.height:
            raise RuntimeError(
                f"the as-of fallback matched {late.height} label(s) to a representation computed "
                "AFTER their own prediction time, which is leakage. join_asof returns the wrong row "
                "rather than raising when its inputs are not sorted within `by` groups.\n"
                f"First: {late.head(3).select('subject_id', 'prediction_time_ns', 'event_time_ns').to_dicts()}"
            )
    return rescued.drop("event_time_ns")


def select_representations(index, features, keys, *, fallback: str = "none"):
    """One representation per requested key, or the key is reported uncovered.

    ``keys`` is a frame with ``subject_id`` and ``prediction_time_ns``. Deduplication is
    ``motor_lp.dedup.select_best`` -- the same rule MOTOR-FT applies to its per-position
    probabilities, applied here to per-position representations, so the two arms score the same
    window for each label.

    Returns ``(covered, matrix, uncovered)`` where ``covered`` carries the key columns plus
    ``row_order``, ``matrix`` is the gathered feature rows in ``covered``'s order, and ``uncovered``
    holds the requested keys that no window produced.
    """
    import numpy as np
    import polars as pl

    selected = dedup_module.select_best(index)
    joined = keys.join(
        selected.select("subject_id", "prediction_time_ns", "row_order", "context_positions"),
        on=["subject_id", "prediction_time_ns"],
        how="left",
    )
    covered = joined.filter(pl.col("row_order").is_not_null())
    uncovered = joined.filter(pl.col("row_order").is_null()).drop(
        ["row_order", "context_positions"]
    )
    if fallback == "asof" and uncovered.height:
        rescued = asof_fallback(index, uncovered)
        covered = pl.concat(
            [covered, rescued.filter(pl.col("row_order").is_not_null())], how="vertical_relaxed"
        )
        uncovered = rescued.filter(pl.col("row_order").is_null()).drop(
            ["row_order", "context_positions"]
        )
    elif fallback not in ("none", "asof"):
        raise ValueError(f"unknown fallback={fallback!r}; accepted values are 'none' and 'asof'")
    rows = covered["row_order"].to_numpy().astype("int64")
    matrix = (
        np.ascontiguousarray(np.asarray(features[rows, :], dtype=np.float32))
        if rows.size
        else np.zeros((0, int(features.shape[1])), dtype="float32")
    )
    return covered, matrix, uncovered



def duplicate_feature_spread(index, destination: Path) -> dict[str, Any] | None:
    """How far apart two windows' representations of the SAME label are.

    MOTOR-FT's duplicate report measures the spread in *probability*, which is the quantity that
    matters once a head exists. Here there is no head yet, so the same question is asked of the
    representation: for each label emitted by more than one window, the largest Euclidean distance
    between its copies, relative to their norm.

    It answers something a probability spread cannot: whether the extra history the tie-break
    prefers changes the representation at all. A spread of zero would mean the window choice is
    inert and the tie-break is decoration; a large one means it is load-bearing and the two arms
    must make the same choice, which is why they share ``dedup.select_best``.
    """
    import numpy as np
    import polars as pl

    if index.height == 0:
        return None
    counts = index.group_by(["subject_id", "prediction_time_ns"]).len()
    duplicated = counts.filter(pl.col("len") > 1)
    if duplicated.height == 0:
        return {"duplicated_keys": 0, "max_relative_distance": None, "mean_relative_distance": None}
    features = np.load(Path(destination) / EMBEDDINGS_DIR / FEATURES_FILE, mmap_mode="r")
    joined = index.join(
        duplicated.select("subject_id", "prediction_time_ns"),
        on=["subject_id", "prediction_time_ns"],
        how="semi",
    ).sort(["subject_id", "prediction_time_ns", "row_order"])
    relative: list[float] = []
    for (_, _), group in joined.group_by(
        ["subject_id", "prediction_time_ns"], maintain_order=True
    ):
        rows = group["row_order"].to_numpy().astype("int64")
        block = np.asarray(features[rows, :], dtype=np.float64)
        centre = np.linalg.norm(block, axis=1).mean()
        distances = np.linalg.norm(block[:, None, :] - block[None, :, :], axis=-1)
        relative.append(float(distances.max() / centre) if centre else 0.0)
    return {
        "duplicated_keys": int(duplicated.height),
        "max_relative_distance": float(np.max(relative)),
        "mean_relative_distance": float(np.mean(relative)),
        "basis": "max pairwise L2 distance between a label's duplicate representations, divided by "
        "their mean L2 norm",
    }


# ------------------------------------------------------------------------------------------ infer


def run_infer(
    *,
    data_dir: Path,
    pretrained_dir: Path,
    destination: Path,
    labels,
    settings,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Materialise frozen representations at every requested prediction time."""
    import torch

    from . import _backend as backend

    backend.apply_runtime_fixes(settings.meds_reader_start_method)
    if settings.hf_cache_dir:
        import os

        cache_root = Path(settings.hf_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_root)
        os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")

    device = torch.device(backend.resolve_device(settings.device))
    use_amp = bool(settings.amp) and device.type == "cuda"
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={settings.device!r} but no CUDA device is visible to this process. The "
            "attention path is xformers' memory_efficient_attention, which has no CPU kernel for "
            "this model's block-diagonal local-attention bias; run this stage on a GPU node."
        )

    model_path = backend.model_weights_path(pretrained_dir)
    ontology_path = model_path / backend.ONTOLOGY_FILE
    if not ontology_path.is_file():
        ontology_path = Path(data_dir) / backend.ONTOLOGY_FILE
    reader_dir = Path(data_dir) / backend.MEDS_READER_DIR
    if not reader_dir.is_dir():
        raise RuntimeError(
            f"{reader_dir} is missing; preprocess_data must publish the meds_reader database"
        )

    # The caller supplies this, keyed on the FINAL artifact path. Deriving it from `destination`
    # would key it on the staging directory, whose name carries the process id -- so the cache
    # would be unique per run and could never hit, which is its whole purpose.
    cache_dir = Path(cache_dir) if (cache_dir and settings.batch_cache) else None
    batches, processor, task, batch_report = build_batches(
        reader_dir=reader_dir,
        model_path=model_path,
        ontology_path=ontology_path,
        labels_frame=labels,
        observation_window=settings.observation_window,
        tokens_per_batch=settings.tokens_per_batch,
        min_subjects_per_batch=settings.min_subjects_per_batch,
        num_proc=settings.num_proc,
        cache_dir=cache_dir,
        name="infer",
    )
    model, load_report = load_frozen_model(model_path, task)
    model = model.to(device)
    loader = make_loader(batches, processor, settings.num_proc)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    extracted = extract(model, loader, device, use_amp=use_amp)

    checkpoint = checkpoint_identity(model_path)
    written = write_embeddings(
        destination,
        extracted,
        {
            "feature_dim": int(extracted["features"].shape[1]),
            "rows": int(extracted["features"].shape[0]),
            "requested_labels": int(labels.height),
            "observation_window": settings.observation_window,
            "amp": use_amp,
            "device": settings.device,
            "backbone_checkpoint": checkpoint,
            "pretrained_model_dir": str(Path(pretrained_dir).resolve()),
            "patients_dir": str(Path(data_dir).resolve()),
            "meds_reader_dir": str(reader_dir.resolve()),
            "tokenizer_digest": batch_report["tokenizer_digest"],
            "encoder_load": load_report,
            "feature_semantics": list(cfg.FEATURE_SEMANTICS),
            "position_rule": (
                "the encoder's final-layer output (FEMRTransformer.out_norm) at the last event at "
                "or before each label's prediction_time, gathered at label_indices"
            ),
        },
    )

    import polars as pl

    index = pl.read_parquet(Path(destination) / EMBEDDINGS_DIR / INDEX_FILE)
    requested_ns = labels.select("subject_id", "prediction_time").with_columns(
        pl.col("prediction_time").cast(pl.Datetime("ns")).cast(pl.Int64).alias("prediction_time_ns")
    )
    duplicates = dedup_module.duplicate_report(index)
    selected = dedup_module.select_best(index)
    duplicates["representation_spread_within_duplicated_keys"] = duplicate_feature_spread(
        index, Path(destination)
    )
    agreement = (
        dedup_module.compare_with_source_rule(
            index,
            requested_ns.select("subject_id", "prediction_time_ns"),
            selected,
        )
        if settings.check_dedup_against_source_rule
        else {"skipped": True}
    )
    covered_keys = requested_ns.join(
        selected.select("subject_id", "prediction_time_ns"),
        on=["subject_id", "prediction_time_ns"],
        how="semi",
    )
    coverage = {
        "requested_keys": int(requested_ns.height),
        "represented_keys": int(covered_keys.height),
        "uncovered_keys": int(requested_ns.height - covered_keys.height),
        "raw_positions": int(index.height),
    }

    return {
        "runtime": backend.runtime_info(),
        "batches": batch_report,
        "embeddings": written,
        "coverage": coverage,
        "duplicates": duplicates,
        "dedup_agreement": agreement,
        "backbone_checkpoint": checkpoint,
        "encoder_load": load_report,
        "observation_window": settings.observation_window,
        "gpu": backend.gpu_measurements(str(device)),
        "work": {
            "requested_labels": int(labels.height),
            "raw_positions": int(index.height),
            "represented_keys": int(covered_keys.height),
            "feature_dim": written["feature_dim"],
            "batches": batch_report["batches"],
        },
    }
