# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/finetune.py
# (originally ported from zilinjing/femr_chao_meds_v3@9697ce7e (branch `original`) src/femr/omop_meds_tutorial/finetune_script/finetuning.py).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Our changes are licensed under this package's MIT license; the code adapted from ORA/FEMR remains under
# the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt). See NOTICE.
"""The supervised half: full finetuning of the MOTOR backbone, and prediction from it.

Ported from ``zilinjing/femr_chao_meds_v3`` branch ``original`` at ``9697ce7e``,
``src/femr/omop_meds_tutorial/finetune_script/finetuning.py``. The public fork's ``main`` has no
MOTOR finetuning path; that branch is the source and it is recorded as a first-rank deviation in
every manifest.

``finetuning.py`` does the whole thing in one process -- build batches, grid-search, early-stop,
evaluate the test split, write a parquet -- and the contract splits that at the model boundary:
``supervised_train`` produces the finetuned model, ``predict`` applies it to a requested evaluation
index. The estimator, its schedule, its stopping rule and its selection criterion are unchanged; only
the packaging differs.

Imports are inside functions: this module is reachable on aarch64, where the stack is not.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from . import _sources as cfg
from . import _data as io
from . import _dedup as dedup_module

#: What ``FEMRModel.create_task_head`` must be told to build for the finetune: a head with no
#: parameters, so ``FineTuneModel``'s two-class classifier is the only thing on top of the encoder.
#: The dispatch is on ``loss_type``, not on ``task_config.task_type``, so this value -- not the task
#: config -- is what decides which head exists.
FINETUNE_LOSS_TYPE = "labeled_subjects"

FINETUNED_DIR = "finetuned_model"
STATE_FILE = "model.pt"
METADATA_FILE = "finetune.json"
# Arrow IPC, not Parquet: every *.parquet in a predictions artifact is read as a prediction shard.
RAW_PREDICTIONS_FILE = "raw_positions.arrow"
ONTOLOGY_FILE = "ontology.pkl"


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


def verify_encoder_weights(model, encoder_attribute: str, model_path: Path) -> dict[str, Any]:
    """Prove the pretrained encoder actually reached the model in memory.

    An untrained backbone and a correctly loaded one produce the same shapes, the same log lines and
    a plausible AUROC. ``from_pretrained`` reports mismatched keys only as a warning, and this port
    hands it a ``task_config`` that deliberately does not match the checkpoint's MOTOR head, so
    "unexpected keys" is the *expected* message and a real encoder mismatch would be invisible in it.

    So the encoder's tensors are compared against the file's, element by element. This is the check
    that would fail if the weights did not load, and it is the reason a score from this stage means
    anything.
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
            "Finetuning from randomly initialised weights produces a complete, plausible score that "
            "nothing downstream can distinguish from a real one, so this is refused."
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


def encoder_delta(state, encoder_attribute: str, model_path: Path) -> dict[str, Any]:
    """How far the finetune moved the encoder away from the pretrained checkpoint.

    This is the measurement that separates a finetune from a probe. A probe freezes the encoder and
    fits a classifier on its output; this port claims to put gradient through it. A finetune whose backbone learning
    rate never took effect -- a param group that did not reach the optimizer, a scheduler that
    decayed to zero before the first step, a checkpoint reloaded over the trained weights -- produces
    a working pipeline, a plausible AUROC, and *the probe's answer*. Nothing else in the run would
    say so.

    Reported on every run rather than asserted in a test, because the quantity is interesting in
    itself: how much a backbone has to move to gain what it gains is part of what this arm measures.
    """
    import torch

    checkpoint = _read_checkpoint_tensors(model_path)
    prefix = f"{encoder_attribute}."
    changed = 0
    total = 0
    max_abs = 0.0
    numerator = 0.0
    denominator = 0.0
    unchanged: list[str] = []
    for key, before in checkpoint.items():
        if not key.startswith(prefix):
            continue
        after = state.get(f"backbone.{key}")
        if after is None:
            continue
        total += 1
        before = before.float().cpu()
        after = after.float().cpu()
        difference = (after - before).abs()
        if bool(difference.max() > 0):
            changed += 1
        else:
            unchanged.append(key)
        max_abs = max(max_abs, float(difference.max()))
        numerator += float((difference**2).sum())
        denominator += float((before**2).sum())
    return {
        "encoder_tensors": total,
        "encoder_tensors_changed": changed,
        "encoder_tensors_unchanged": unchanged[:10],
        "any_changed": changed > 0,
        "all_changed": total > 0 and changed == total,
        "max_abs_change": max_abs,
        "relative_frobenius_change": (numerator**0.5 / denominator**0.5) if denominator else None,
        "basis": "published finetuned state versus the pretrained checkpoint on disk",
        "note": (
            "zero changed tensors means the encoder was frozen in fact whatever the configuration "
            "said, which would make this arm a probe wearing a finetune's name. A few unchanged "
            "tensors at the smallest grid cell is not that: at backbone_lr 5e-7 the decoupled "
            "weight-decay factor is 1 - 5e-8, which is below fp32's epsilon and rounds away, so a "
            "tensor whose gradient is also zero can legitimately come back bit-identical."
        ),
    }


def load_finetune_model(model_path: Path, task, *, num_classes: int = 2):
    """Load the pretrained encoder with a labeled-subjects head, wrapped in the finetune model.

    Uses the repository's own ``load_ora_model_with_compat`` rather than ``from_pretrained``, which
    is what ``finetuning.py`` does [read]. Three things it handles that ``from_pretrained`` does not:
    it passes ``loss_type`` through to the constructor -- and ``FEMRModel.create_task_head``
    dispatches on ``loss_type``, not on ``task_config.task_type``, so a head chosen any other way is
    the wrong head; it drops the checkpoint's MOTOR ``task_model.*`` tensors explicitly; and it
    renames legacy ``transformer.*`` keys to ``backbone.*``, a no-op for a checkpoint this port
    produced and the reason one from the older femr lineage would still load.
    """
    from motor._ora.models.architecture.embedding import FEMRModel
    from motor._ora.models.architecture.rewrite_stat_dict import load_ora_model_with_compat

    from ._task import FineTuneModel

    model, load_report = load_ora_model_with_compat(
        str(model_path),
        model_cls=FEMRModel,
        task_config=task.get_task_config(),
        loss_type=FINETUNE_LOSS_TYPE,
        drop_task_head=True,
    )
    hidden_size = int(model.hidden_size)
    finetune_model = FineTuneModel(model, hidden_size, num_classes=num_classes)
    report = verify_encoder_weights(model, finetune_model.encoder_attribute, Path(model_path))
    report["hidden_size"] = hidden_size
    report["loss_type"] = FINETUNE_LOSS_TYPE
    report["renamed_keys"] = len(load_report.renamed_keys)
    report["dropped_task_head_keys"] = len(load_report.dropped_keys)
    report["missing_keys"] = list(load_report.missing_keys)[:10]
    report["unexpected_keys"] = list(load_report.unexpected_keys)[:10]
    return finetune_model, report


# ------------------------------------------------------------------------------------- batching


def requested_label_keys(labels) -> set[tuple[int, int]]:
    """The ``(subject_id, prediction_time_us)`` pairs asked for.

    Separate from :func:`covered_label_keys` so the two can be tested against each other. They must
    key identically or every label reads as uncovered -- and the units are the trap: ``ora_task``
    stores ``_epoch_microseconds(label["prediction_time"])``, so this must use the same function
    rather than any other integer rendering of a timestamp.
    """
    return {
        (int(label["subject_id"]), io.epoch_microseconds(label["prediction_time"])) for label in labels
    }


def covered_label_keys(batches) -> set[tuple[int, int]]:
    """The ``(subject_id, prediction_time_us)`` pairs that actually reached a batch.

    A label is *requested* when it is in the labels frame and *covered* when some emitted position
    was matched to it. The two can differ, and until this existed nothing here counted the gap:
    ``build_batches`` recorded ``requested_labels`` alone, so a completed run could not distinguish
    "represented all of them" from "fitted one fewer and said nothing".

    Two ways a label is lost here, both silent:

    * its subject is absent from the meds_reader database, so ``database.filter`` simply returns
      fewer subjects;
    * it attaches to no event at all -- ``add_event`` returns 0 throughout, which happens when the
      prediction time precedes the subject's first event. ``tests/test_label_horizon.py`` measures
      that case.

    Emissions are not labels: the exact windowing branch overlaps windows and emits duplicates,
    which is what ``motor_ft.dedup`` resolves. So this counts DISTINCT keys, not rows.
    """
    covered: set[tuple[int, int]] = set()
    for batch in batches:
        task = batch.get("task")
        if not task:
            continue
        subject_ids = task["subject_ids"]
        prediction_times = task["prediction_timestamps"]
        for subject_id, prediction_time in zip(subject_ids, prediction_times):
            covered.add((int(subject_id), int(prediction_time)))
    return covered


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
    """Tokenise and window one label set. Returns ``(batches, processor, task, report)``."""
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
        without_birth = None
    else:
        convert_procs = backend.convert_num_proc(num_proc)
        with backend.subject_database(reader_dir, num_proc) as database:
            filtered, without_birth = backend.labelled_subjects(database, labels)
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
    requested_keys = requested_label_keys(labels)
    covered_keys = covered_label_keys(batches) & requested_keys
    report = {
        "name": name,
        "requested_labels": int(labels_frame.height),
        # What was actually fitted, not what was asked for. Three sibling ports record this pair and
        # this one recorded only the first, which made a same-cohort premise unverifiable from a
        # completed run [raised by meds-model-master while comparing MOTOR-LP against this arm].
        "covered_labels": len(covered_keys),
        "uncovered_labels": len(requested_keys) - len(covered_keys),
        "subjects": len({int(label["subject_id"]) for label in labels}),
        "subjects_without_birth_left_out": without_birth,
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


# --------------------------------------------------------------------------------- training loop


def linear_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int):
    """Warmup then linear decay to zero. Ported verbatim from ``finetuning.py``."""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


def _batch_labels(batch):
    import numpy as np
    import torch

    labels = batch["task"]["labels"]
    if isinstance(labels, np.ndarray):
        labels = torch.tensor(labels)
    if len(labels.shape) > 1 and labels.shape[0] == 1:
        labels = labels.squeeze(0)
    return labels.long()


def train_epoch(model, loader, optimizer, scheduler, device, *, use_amp: bool) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    from ._task import to_device

    model.train()
    total_loss = 0.0
    total_samples = 0
    grad_norms: list[float] = []
    for batch in loader:
        if "batch" in batch:
            batch = batch["batch"]
        labels = _batch_labels(batch)
        batch_size = int(labels.shape[0])
        batch = to_device(batch, device)
        labels = labels.to(device)

        optimizer.zero_grad()
        # bf16 autocast; bf16 shares fp32's exponent range so no GradScaler is needed.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _ = model(batch)
            if logits.shape[0] != labels.shape[0]:
                raise RuntimeError(
                    f"the head produced {logits.shape[0]} logits for {labels.shape[0]} labels; the "
                    "batch's label_indices and its task labels disagree, which means the window and "
                    "the label bookkeeping have come apart"
                )
            loss = F.cross_entropy(logits, labels)
        loss.backward()
        # Measured, not clipped: max_norm=inf leaves gradients untouched. The source does the same.
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))))
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    if total_samples == 0:
        raise RuntimeError(
            "the training loader yielded no labelled positions. The batch generator silently "
            "skips any batch whose task data is empty, so an empty epoch means no label survived "
            "windowing -- check the cohort against the extract rather than the loop."
        )
    return {
        "loss": total_loss / total_samples,
        "samples": total_samples,
        "grad_norm_mean": sum(grad_norms) / len(grad_norms) if grad_norms else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
    }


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
    # Which subject block each label index falls in.
    block = np.searchsorted(np.cumsum(lengths), label_indices, side="right")
    block = np.clip(block, 0, max(len(starts) - 1, 0))
    return (label_indices - starts[block] + 1).astype("int64")


def evaluate(model, loader, device, *, use_amp: bool, collect: bool = False) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from ._task import to_device

    model.eval()
    total_loss = 0.0
    total_samples = 0
    probabilities: list[float] = []
    truth: list[int] = []
    subject_ids: list[int] = []
    prediction_times: list[int] = []
    event_times: list[int] = []
    contexts: list[int] = []

    with torch.no_grad():
        for batch in loader:
            if "batch" in batch:
                batch = batch["batch"]
            labels = _batch_labels(batch)
            batch_size = int(labels.shape[0])
            if collect:
                task = batch["task"]

                def _column(name):
                    value = task[name]
                    if hasattr(value, "cpu"):
                        value = value.cpu().numpy()
                    value = np.asarray(value)
                    return value.reshape(-1)

                subject_ids.extend(int(value) for value in _column("subject_ids"))
                prediction_times.extend(int(value) for value in _column("prediction_timestamps"))
                event_times.extend(int(value) for value in _column("event_timestamps"))
                contexts.extend(int(value) for value in _context_positions(batch))

            batch = to_device(batch, device)
            labels_device = labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(batch)
                loss = F.cross_entropy(logits, labels_device)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            # fp32 softmax: the probabilities are the product, and bf16 rounding is visible in them.
            probabilities.extend(F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy().tolist())
            truth.extend(int(value) for value in labels.cpu().numpy())

    if total_samples == 0:
        raise RuntimeError(
            "the evaluation loader yielded no labelled positions; every batch was skipped for "
            "having no task data"
        )
    result: dict[str, Any] = {
        "loss": total_loss / total_samples,
        "samples": total_samples,
        "probabilities": probabilities,
        "labels": truth,
    }
    if collect:
        result.update(
            {
                "subject_ids": subject_ids,
                "prediction_times": prediction_times,
                "event_times": event_times,
                "context_positions": contexts,
            }
        )
    return result


def auroc(truth, probabilities) -> float | None:
    from sklearn.metrics import roc_auc_score

    try:
        return float(roc_auc_score(truth, probabilities))
    except ValueError:
        # A single-class split. None, not 0.0: the source returns 0.0 here, which is a real AUROC
        # value and reads as catastrophically wrong rather than as not computable.
        return None


# ------------------------------------------------------------------------------------- plateau


#: Below this, a validation log-loss improvement is not an improvement, whatever its ratio to a
#: near-zero baseline. See the `converged` branch in plateau_report.
ABSOLUTE_IMPROVEMENT_FLOOR = 1e-4


def progress(message: str) -> None:
    """One flushed line to stdout, for a run nobody can otherwise see.

    ``flush`` is the entire point rather than a detail: under SLURM stdout is redirected to a file
    and therefore block-buffered, so unflushed progress appears only when the buffer fills or the
    process exits -- which for a multi-day grid means "at the end", which is the state this exists
    to fix. Thirteen MIMIC trainings ran two days with a 95-byte ``.out`` and no progress signal of
    any kind, and were reported to the pilot as stalled when they were not
    `[measured by meds-model-cluster on 20260831-mimic-ft-shared]`.

    The only working meter anyone found there was an accident: a DataLoader ``UserWarning`` that
    fires about once per epoch, so ``grep -c UserWarning`` approximated the epoch count -- within
    +/-1 on seven of eight tasks, and completely wrong on the eighth, which ran 63 epochs and
    emitted none. Progress that depends on a warning's side effect is not progress.
    """
    print(message, flush=True)


def fit_quality(*, history, train_prevalence: float, val_prevalence: float) -> dict[str, Any]:
    """How far the selected cell got from simply predicting the base rate.

    ``plateau_report`` answers "did it stop improving"; this answers "did it get anywhere". They are
    different questions and a run can pass the first while failing the second -- which is exactly
    what happened on NWICU phase 1, where the selected cell plateaued cleanly at a validation
    log-loss of 0.4785 against a base rate of 0.6627, a 27.8% reduction, while a sibling arm reached
    0.977 AUROC on the same rows.

    Nobody could see that from the artifact: the summary recorded ``best_val_loss`` with nothing to
    compare it to, so the number looked like a result rather than like a weak fit. A reader had to
    know the prevalence and do the arithmetic. That is what this block removes.

    The baseline is a model that always predicts the TRAINING prevalence, scored on the validation
    set -- which is what a useless model actually achieves, and is not the validation set's own
    entropy unless the two prevalences agree.
    """
    import math

    p = min(max(train_prevalence, 1e-12), 1 - 1e-12)
    q = val_prevalence
    base = -(q * math.log(p) + (1 - q) * math.log(1 - p))

    def _reduction(loss: float | None) -> float | None:
        if loss is None or base <= 0:
            return None
        return (base - loss) / base

    best_val = min((float(e["val_loss"]) for e in history), default=None)
    final_train = float(history[-1]["train_loss"]) if history else None
    return {
        "base_rate_log_loss": base,
        "base_rate_prediction": p,
        "val_prevalence": q,
        "best_val_loss": best_val,
        "val_reduction_from_base_rate": _reduction(best_val),
        "final_train_loss": final_train,
        "train_reduction_from_base_rate": _reduction(final_train),
        "note": "A small reduction means the supervised stage barely fit, whatever the plateau "
        "verdict says. Before reading a low score as evidence about the READOUT (probe versus "
        "finetune), check this: an undertrained head and a readout that does not suit the task "
        "produce the same AUROC.",
    }


def plateau_report(history, *, patience: int, max_epochs: int, threshold: float) -> dict[str, Any]:
    """Did the selected configuration stop improving, or did it just run out of budget?

    This is the instrument the whole comparison rests on. A finetune at a probe's step budget and a
    finetune that does not help are the same picture, so "the supervised stage plateaued" has to be
    a computed fact with a stated rule rather than an impression from a curve.
    """
    losses = [float(entry["val_loss"]) for entry in history]
    epochs_run = len(losses)
    if epochs_run == 0:
        return {"plateaued": False, "reason": "no epochs ran", "epochs_run": 0}
    best_epoch = int(min(range(epochs_run), key=lambda index: losses[index]) + 1)
    early_stopped = (epochs_run - best_epoch) >= patience
    tail = None
    absolute_tail = None
    if epochs_run >= 2:
        reference_index = max(0, epochs_run - patience - 1)
        reference = losses[reference_index]
        best_tail = min(losses[reference_index + 1 :]) if reference_index + 1 < epochs_run else reference
        absolute_tail = reference - best_tail
        tail = absolute_tail / abs(reference) if reference else 0.0
    # A *relative* threshold alone misreads a converged run. Measured: a finetune that solved its
    # task reached a validation log-loss of 2e-6 while still halving it each epoch, so the relative
    # improvement stayed enormous and the run reported `plateaued: false` -- and `predict` would
    # have refused to score a model that could not fit its data any better. An absolute floor is the
    # missing half: a log-loss improvement below 1e-4 is not a real improvement whatever its ratio.
    converged = absolute_tail is not None and absolute_tail < ABSOLUTE_IMPROVEMENT_FLOOR
    plateaued = bool(early_stopped or (tail is not None and tail < threshold) or converged)
    if early_stopped:
        reason = f"validation log-loss did not improve for {epochs_run - best_epoch} epochs after epoch {best_epoch}"
    elif converged:
        reason = (
            f"validation log-loss improved by {absolute_tail:.2g} in absolute terms over the last "
            f"epochs, below {ABSOLUTE_IMPROVEMENT_FLOOR:g}; the run has converged even though the "
            "relative improvement is still large, which is what a near-zero loss does to a ratio"
        )
    elif plateaued:
        reason = (
            f"the last {min(patience, epochs_run - 1)} epochs improved validation log-loss by "
            f"{tail:.4%}, below the {threshold:.2%} plateau threshold"
        )
    elif epochs_run < 2:
        reason = (
            f"only {epochs_run} epoch ran, which is too few to tell a converged finetune from an "
            "undertrained one whatever the loss was"
        )
    elif best_epoch == epochs_run == max_epochs:
        reason = (
            f"the best epoch was the last one ({best_epoch} of a {max_epochs}-epoch budget): the "
            "finetune was still improving when the budget ran out, so a score from it cannot be "
            "distinguished from an undertrained one"
        )
    else:
        reason = (
            f"validation log-loss improved {tail:.4%} over the last epochs, above the "
            f"{threshold:.2%} threshold, and early stopping did not fire"
        )
    return {
        "plateaued": plateaued,
        "reason": reason,
        "epochs_run": epochs_run,
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "patience": patience,
        "early_stopping_triggered": bool(early_stopped),
        "tail_relative_improvement": tail,
        "tail_absolute_improvement": absolute_tail,
        "converged": bool(converged),
        "plateau_threshold": threshold,
        "validation_log_loss_by_epoch": losses,
        "rule": (
            "plateaued when early stopping fired, or when the last `patience` epochs improved "
            "validation log-loss by less than `plateau_threshold` relative"
        ),
    }


# ------------------------------------------------------------------------------ supervised_train


def run_supervised_train(
    *,
    data_dir: Path,
    pretrained_dir: Path,
    destination: Path,
    train_labels,
    validation_labels,
    settings,
    seed: int,
) -> dict[str, Any]:
    """Grid-search learning rates, finetune, early-stop on validation log-loss, publish the best."""
    import shutil

    import torch

    from . import _backend as backend

    backend.apply_runtime_fixes(settings.meds_reader_start_method)
    if settings.hf_cache_dir:
        cache_root = Path(settings.hf_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        import os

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

    cache_dir = (destination.parent / f".{destination.name}.batches") if settings.batch_cache else None
    common = dict(
        reader_dir=reader_dir,
        model_path=model_path,
        ontology_path=ontology_path,
        observation_window=settings.observation_window,
        tokens_per_batch=settings.tokens_per_batch,
        min_subjects_per_batch=settings.min_subjects_per_batch,
        num_proc=settings.num_proc,
        cache_dir=cache_dir,
    )
    train_batches, train_processor, train_task, train_report = build_batches(
        labels_frame=train_labels, name="train", **common
    )
    val_batches, val_processor, _, val_report = build_batches(
        labels_frame=validation_labels, name="val", **common
    )
    if train_report["tokenizer_digest"] != val_report["tokenizer_digest"]:
        raise RuntimeError("the train and validation batches were built from different tokenizers")

    train_loader = make_loader(train_batches, train_processor, settings.num_proc)
    val_loader = make_loader(val_batches, val_processor, settings.num_proc)

    if settings.num_epochs < 1:
        raise ValueError(f"num_epochs={settings.num_epochs} trains nothing")
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise RuntimeError(
            "the training label set produced zero batches. Every batch built had no task data, "
            "so no requested training label survived windowing."
        )
    total_steps = steps_per_epoch * settings.num_epochs
    warmup_steps = int(round(steps_per_epoch * settings.warmup_epochs))

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    grid: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    load_report: dict[str, Any] | None = None

    total_cells = len(settings.lr_ratios) * len(settings.head_lr_ratios)
    cell_index = 0
    for lr_ratio in settings.lr_ratios:
        for head_lr_ratio in settings.head_lr_ratios:
            cell_index += 1
            backbone_lr = settings.pretraining_lr * lr_ratio
            head_lr = backbone_lr * head_lr_ratio
            # Reload from the checkpoint for every cell. The source does the same, and it is what
            # makes the cells independent rather than a sequence of continued finetunes.
            model, load_report = load_finetune_model(model_path, train_task)
            model = model.to(device)
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": backbone_lr},
                    {"params": model.classifier.parameters(), "lr": head_lr},
                ],
                weight_decay=settings.weight_decay,
                betas=(settings.adam_beta1, settings.adam_beta2),
            )
            scheduler = linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

            history: list[dict[str, Any]] = []
            cell_best_loss = math.inf
            cell_best_state = None
            patience_counter = 0
            for epoch in range(settings.num_epochs):
                train_metrics = train_epoch(
                    model, train_loader, optimizer, scheduler, device, use_amp=use_amp
                )
                validation = evaluate(model, val_loader, device, use_amp=use_amp)
                entry = {
                    "epoch": epoch + 1,
                    "train_loss": train_metrics["loss"],
                    "train_samples": train_metrics["samples"],
                    "grad_norm_mean": train_metrics["grad_norm_mean"],
                    "val_loss": validation["loss"],
                    "val_samples": validation["samples"],
                    "val_auroc": auroc(validation["labels"], validation["probabilities"]),
                    "backbone_lr": scheduler.get_last_lr()[0],
                    "head_lr": scheduler.get_last_lr()[-1],
                }
                history.append(entry)
                progress(
                    f"[motor] cell {cell_index}/{total_cells} "
                    f"epoch {epoch + 1}/{settings.num_epochs} "
                    f"train_loss {entry['train_loss']:.5f} val_loss {entry['val_loss']:.5f} "
                    f"val_auroc {entry['val_auroc']:.4f} backbone_lr {entry['backbone_lr']:.3e}"
                )
                if validation["loss"] < cell_best_loss:
                    cell_best_loss = validation["loss"]
                    cell_best_state = {
                        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= settings.patience:
                    break

            progress(
                f"[motor] cell {cell_index}/{total_cells} DONE "
                f"backbone_lr {backbone_lr:.3e} head_lr_ratio {head_lr_ratio} "
                f"best_val_loss {cell_best_loss:.6f} "
                f"epochs {len(history)}/{settings.num_epochs} "
                f"early_stopped {len(history) < settings.num_epochs}"
            )
            cell = {
                "lr_ratio": lr_ratio,
                "head_lr_ratio": head_lr_ratio,
                "backbone_lr": float(backbone_lr),
                "head_lr": float(head_lr),
                "best_val_loss": float(cell_best_loss),
                "history": history,
                "plateau": plateau_report(
                    history,
                    patience=settings.patience,
                    max_epochs=settings.num_epochs,
                    threshold=settings.plateau_threshold,
                ),
            }
            grid.append(cell)
            if best is None or cell_best_loss < best["cell"]["best_val_loss"]:
                best = {"cell": cell, "state": cell_best_state}
            del model, optimizer, scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert best is not None and load_report is not None
    plateau = best["cell"]["plateau"]
    if settings.require_plateau and not plateau["plateaued"]:
        raise RuntimeError(
            "the selected finetuning configuration never plateaued, so a score from it cannot be "
            "told apart from an undertrained one.\n"
            f"{plateau['reason']}\n"
            f"validation log-loss by epoch: {[round(value, 5) for value in plateau['validation_log_loss_by_epoch']]}\n"
            "Raise num_epochs (and record that the arms differ in step count, which is honest and "
            "interpretable), or pass require_plateau=false having read the curve above."
        )

    # Publish everything predict needs, so a prediction does not depend on the pretrain artifact
    # still being on disk. The payload is large by nature -- a finetuned backbone is per task, where
    # a probe is a vector -- and that is a real cost of this arm rather than an accident.
    payload = destination / FINETUNED_DIR
    payload.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], payload / STATE_FILE)
    for name in ("config.json", "dictionary.msgpack"):
        source = model_path / name
        if source.is_file():
            shutil.copy2(source, payload / name)
    shutil.copy2(ontology_path, payload / ONTOLOGY_FILE)

    delta = encoder_delta(best["state"], load_report["encoder_attribute"], model_path)
    if not delta["any_changed"]:
        raise RuntimeError(
            f"not one of the {delta['encoder_tensors']} encoder tensors differs from the pretrained "
            "checkpoint, so gradient never reached the encoder. A frozen backbone with a trained "
            "head is a linear probe, and publishing it as a finetune would misname the experiment "
            "with nothing in the run saying so. Check that the backbone parameter group reached the "
            "optimizer and that the backbone learning rate is nonzero."
        )

    train_prevalence = float(train_labels[io.LABEL_VALUE_COLUMN].mean())
    metadata = {
        "hidden_size": load_report["hidden_size"],
        "num_classes": 2,
        "observation_window": settings.observation_window,
        "train_prevalence": train_prevalence,
        "fit_quality": fit_quality(
            history=best["cell"]["history"],
            train_prevalence=train_prevalence,
            val_prevalence=float(validation_labels[io.LABEL_VALUE_COLUMN].mean()),
        ),
        "train_splits": list(settings.train_splits),
        "validation_splits": list(settings.validation_splits),
        "best_config": {
            key: best["cell"][key]
            for key in ("lr_ratio", "head_lr_ratio", "backbone_lr", "head_lr", "best_val_loss")
        },
        "plateau": plateau,
        "encoder_delta": delta,
        "seed": seed,
        "amp": use_amp,
        "pretrained_model_dir": str(Path(pretrained_dir).resolve()),
        "patients_dir": str(Path(data_dir).resolve()),
        "meds_reader_dir": str(reader_dir.resolve()),
        "model_weights_path": str(model_path.resolve()),
        "tokenizer_digest": train_report["tokenizer_digest"],
        "encoder_load": load_report,
    }
    io.write_json(payload / METADATA_FILE, metadata)

    return {
        "runtime": backend.runtime_info(),
        "batches": {"train": train_report, "val": val_report},
        "schedule": {
            "steps_per_epoch": steps_per_epoch,
            "total_training_steps": total_steps,
            "warmup_steps": warmup_steps,
            "max_epochs": settings.num_epochs,
        },
        "grid": grid,
        "grid_size": len(grid),
        "selected": metadata["best_config"],
        "plateau": plateau,
        "encoder_load": load_report,
        "encoder_delta": delta,
        "train_prevalence": train_prevalence,
        "requested_train_labels": int(train_labels.height),
        "covered_train_labels": train_report["covered_labels"],
        "uncovered_train_labels": train_report["uncovered_labels"],
        "requested_validation_labels": int(validation_labels.height),
        "covered_validation_labels": val_report["covered_labels"],
        "uncovered_validation_labels": val_report["uncovered_labels"],
        "gpu": backend.gpu_measurements(str(device)),
        "work": {
            "grid_cells": len(grid),
            "optimizer_steps": sum(
                len(cell["history"]) * steps_per_epoch for cell in grid
            ),
            "train_labels": int(train_labels.height),
            "validation_labels": int(validation_labels.height),
        },
    }


def load_supervised_model(model_dir: Path, task):
    """Rebuild the finetuned model from a published ``supervised_model`` artifact."""
    import torch

    from motor._ora.models.architecture.embedding import FEMRModel

    from ._task import FineTuneModel

    payload = Path(model_dir) / FINETUNED_DIR
    metadata = json.loads((payload / METADATA_FILE).read_text())
    config = FEMRModel.config_class.from_pretrained(str(payload))
    config.task_config = task.get_task_config()
    base = FEMRModel(config, task_config=task.get_task_config(), loss_type=FINETUNE_LOSS_TYPE)
    model = FineTuneModel(base, int(metadata["hidden_size"]), num_classes=int(metadata["num_classes"]))
    state = torch.load(str(payload / STATE_FILE), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(
            f"the finetuned checkpoint is missing {len(missing)} tensors the model needs, first "
            f"{list(missing)[:5]}; predicting from a partially loaded model would produce a "
            "complete, plausible, wrong answer"
        )
    return model, metadata, {"unexpected_keys": list(unexpected)}


# ------------------------------------------------------------------------------------- predict


def _asof_rescue(raw, covered, uncovered):
    """Score uncovered keys by the source's many-to-one rule, as ``probe_predict`` does.

    Each key takes the probability of its subject's latest position at or before its prediction time,
    with ``asof_fallback``'s tie-break and its assertion that nothing is borrowed from after the key.
    Returns ``(covered, uncovered)``; what is still uncovered had no earlier position.
    """
    import polars as pl

    from . import _embeddings as emb

    rescued = emb.asof_fallback(raw, uncovered.with_columns(pl.col("subject_id").cast(pl.Int64)))
    borrowed = rescued.filter(pl.col("row_order").is_not_null()).join(
        raw.select("row_order", "probability"), on="row_order", how="left"
    )
    covered = pl.concat([covered, borrowed.select(covered.columns)], how="vertical_relaxed")
    return covered, rescued.filter(pl.col("row_order").is_null()).select(uncovered.columns)


def run_predict(
    *,
    model_dir: Path,
    reader_dir: Path,
    requested_labels,
    destination: Path,
    settings,
) -> tuple[Any, Any, dict[str, Any]]:
    """Apply the finetuned model to the requested evaluation index.

    Returns ``(covered, uncovered, summary)``: the requested keys that received a probability, the
    requested keys that did not, and what the run measured. Deciding what happens to the second is
    ``predict``'s job, not this function's.
    """
    import polars as pl
    import torch

    from . import _backend as backend

    backend.apply_runtime_fixes(settings.meds_reader_start_method)
    device = torch.device(backend.resolve_device(settings.device))
    use_amp = bool(settings.amp) and device.type == "cuda"
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={settings.device!r} but no CUDA device is visible; the attention path has no "
            "CPU kernel for this model's attention bias"
        )

    payload = Path(model_dir) / FINETUNED_DIR
    metadata = json.loads((payload / METADATA_FILE).read_text())
    observation_window = (
        settings.observation_window
        if settings.observation_window is not None
        else metadata.get("observation_window")
    )
    reader_dir = Path(reader_dir)
    if not reader_dir.is_dir():
        raise RuntimeError(f"{reader_dir} is missing; preprocess_data publishes the meds_reader database")

    tokenizer_digest = io.directory_digest(payload, ("dictionary.msgpack",))
    if tokenizer_digest != metadata["tokenizer_digest"]:
        raise RuntimeError(
            "the tokenizer inside the supervised model artifact does not match the one "
            "supervised_train recorded.\n"
            f"  recorded: {metadata['tokenizer_digest']}\n  present:  {tokenizer_digest}\n"
            "Training and prediction must tokenise identically; the library has a dead "
            "`use_ntp == \"yes\"` "
            "branch that can silently load a different dictionary, so this is checked by digest "
            "rather than by construction."
        )

    # Keys only. The model never sees ground truth; it is joined back afterwards because the MEDS
    # evaluation schema carries the column. The placeholder value column exists because the fork's
    # Label type requires one and the task stores it; predict never reads it back, and the
    # cross-entropy `evaluate` computes against it is discarded rather than reported.
    keys = requested_labels.select("subject_id", "prediction_time")
    scoring_frame = keys.with_columns(pl.lit(False).alias(io.LABEL_VALUE_COLUMN))

    batches, processor, task, batch_report = build_batches(
        reader_dir=reader_dir,
        model_path=payload,
        ontology_path=payload / ONTOLOGY_FILE,
        labels_frame=scoring_frame,
        observation_window=observation_window,
        tokens_per_batch=settings.tokens_per_batch,
        min_subjects_per_batch=settings.min_subjects_per_batch,
        num_proc=settings.num_proc,
        cache_dir=None,
        name="predict",
    )
    model, metadata, load_note = load_supervised_model(model_dir, task)
    model = model.to(device)
    loader = make_loader(batches, processor, settings.num_proc)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scored = evaluate(model, loader, device, use_amp=use_amp, collect=True)

    raw = pl.DataFrame(
        {
            "subject_id": pl.Series(scored["subject_ids"], dtype=pl.Int64),
            "prediction_time_us": pl.Series(scored["prediction_times"], dtype=pl.Int64),
            "event_time_us": pl.Series(scored["event_times"], dtype=pl.Int64),
            "probability": pl.Series(scored["probabilities"], dtype=pl.Float64),
            "context_positions": pl.Series(scored["context_positions"], dtype=pl.Int64),
        }
    ).with_row_index("row_order").with_columns(pl.col("row_order").cast(pl.Int64))

    requested_us = keys.with_columns(
        pl.col("prediction_time").cast(pl.Datetime("us")).cast(pl.Int64).alias("prediction_time_us")
    )
    selected = dedup_module.select_best(raw)
    duplicates = dedup_module.duplicate_report(raw)
    agreement = (
        dedup_module.compare_with_source_rule(raw, requested_us, selected)
        if settings.check_dedup_against_source_rule
        else {"skipped": True}
    )

    # The per-position output, before any selection. This is what the source writes as its `_raw`
    # parquet and feeds to dedup.py, and it is the only place the duplicate windows are visible --
    # once a key has one probability, nothing downstream can show that it had three.
    raw.write_ipc(Path(destination) / RAW_PREDICTIONS_FILE)

    predicted = requested_us.join(
        selected.select("subject_id", "prediction_time_us", "probability"),
        on=["subject_id", "prediction_time_us"],
        how="left",
    )
    covered = predicted.filter(pl.col("probability").is_not_null())
    uncovered = predicted.filter(pl.col("probability").is_null()).drop("probability")
    exact = covered.height
    if settings.uncovered_key_policy == "asof" and uncovered.height:
        covered, uncovered = _asof_rescue(raw, covered, uncovered)
    uncovered = uncovered.select("subject_id", "prediction_time")
    summary = {
        "runtime": backend.runtime_info(),
        "batches": batch_report,
        "duplicates": duplicates,
        "dedup_agreement": agreement,
        "load_note": load_note,
        "observation_window": observation_window,
        "gpu": backend.gpu_measurements(str(device)),
        "plateau": metadata.get("plateau"),
        "train_prevalence": metadata.get("train_prevalence"),
        "meds_reader_dir": str(reader_dir.resolve()),
        "tokenizer_digest": tokenizer_digest,
        "raw_positions_file": RAW_PREDICTIONS_FILE,
        "exactly_matched_keys": int(exact),
        "asof_rescued_keys": int(covered.height - exact),
    }
    return covered, uncovered, summary
