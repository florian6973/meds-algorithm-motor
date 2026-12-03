# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/ora_task.py
# (originally LabeledSubjectTaskWithLabels from zilinjing/femr_chao_meds_v3@9697ce7e (branch `original`) src/femr/omop_meds_tutorial/finetune_script/task_local.py, FineTuneModel from finetuning.py; FrozenEncoderModel from florian6973/meds-model-motor-lp@d8cf883 src/motor_lp/ora_task.py).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Licensed under this package's MIT license.
"""The two classes that must exist at module scope, ported from zilin's ``finetune_script``.

Source: ``zilinjing/femr_chao_meds_v3`` branch ``original`` at ``9697ce7e``, files
``src/femr/omop_meds_tutorial/finetune_script/task_local.py`` (``LabeledSubjectTaskWithLabels``) and
``finetuning.py`` (``FineTuneModel``). ``main`` has no MOTOR finetuning path at all; see
``motor._sources.FINETUNE_*`` and IMPLEMENTATION_REPORT.md. The
package it imported was called ``femr`` on that branch and is called ``ora`` on ``main``; the
classes below subclass ``main``'s, vendored here as ``motor._ora``.

**Why this is a separate module.** These classes have to be defined at module scope, not inside a
factory function, because ``LabeledSubjectTaskWithLabels`` travels to ``meds_reader``'s worker
processes and to the DataLoader's: ``FEMRBatchProcessor.collate`` is a bound method holding
``creator.task``, and ``convert_dataset`` maps over a ``SubjectDatabase`` whose workers are spawned.
A class defined in a closure cannot be pickled, and the failure only appears above one worker -- it
runs clean single-threaded and then hangs or raises at ``num_proc > 1``, which is the worst place for
it to first appear.

But module scope for these classes means module scope for ``ora`` and ``torch``, which do not
install on aarch64. So they live here, in a module nothing imports until the stack is actually
present. ``motor._finetune`` and ``motor._embeddings`` import it from inside functions.
"""

from __future__ import annotations

import collections
import datetime
from typing import Any, List, Mapping, Optional, Sequence

import meds
import meds_reader
import numpy as np
import torch
import torch.nn as nn

import motor._ora.models.config
import motor._ora.models.tasks.motor
import motor._ora.ontology

from ._data import EPOCH, epoch_nanoseconds as _epoch_nanoseconds  # noqa: F401

class LabeledSubjectTaskWithLabels(motor._ora.models.tasks.motor.LabeledSubjectTask):
    """``LabeledSubjectTask`` that also returns the labels, so a head can be trained on them.

    Subclasses the fork's own class rather than reimplementing it: ``__init__`` (the label map, the
    per-subject sort, the observation-window assertion) and ``get_task_config`` are inherited
    verbatim, so the finetune's cohort handling cannot drift from the probe's.

    What is added is the per-position bookkeeping the base class does not need, because it produces
    representations rather than a training signal: the label value, and -- the part that decides
    whether predictions can be keyed at all -- the ``prediction_time`` each emitted position was
    matched to, alongside the event time it was emitted at.

    ``needs_exact()`` is inherited and is **True**, so ``map_preliminary_batch_stats`` takes its
    exact branch and emits as many windows per subject as it takes to cover every label. That is the
    opposite of ``MOTOR_Task``, whose ``needs_exact()`` is False and which therefore gets exactly one
    end-anchored window per subject during pretraining. ``tests/test_windowing.py`` counts the
    anchors both ways against the fork's own source rather than trusting this paragraph.
    """

    def start_subject(
        self, subject: meds_reader.Subject, _ontology: Optional[motor._ora.ontology.Ontology]
    ) -> None:
        self.current_labels = self.label_map[subject.subject_id]
        self.current_label_index = 0
        self.per_subject_labels: List[int] = []
        self.per_subject_subject_ids: List[int] = []
        self.per_subject_prediction_timestamps: List[int] = []
        self.per_subject_event_timestamps: List[int] = []

    def start_batch(self) -> None:
        self.batch_labels: List[int] = []
        self.batch_subject_ids: List[int] = []
        self.batch_prediction_timestamps: List[int] = []
        self.batch_event_timestamps: List[int] = []

    def add_subject_labels(self, subject_label_offsets: List[int]) -> None:
        self.batch_labels.extend(self.per_subject_labels[i] for i in subject_label_offsets)
        self.batch_subject_ids.extend(self.per_subject_subject_ids[i] for i in subject_label_offsets)
        self.batch_prediction_timestamps.extend(
            self.per_subject_prediction_timestamps[i] for i in subject_label_offsets
        )
        self.batch_event_timestamps.extend(
            self.per_subject_event_timestamps[i] for i in subject_label_offsets
        )

    def add_event(
        self,
        current_date: datetime.datetime,
        next_date: Optional[datetime.datetime],
        next_features: Optional[Sequence[int]] = None,
        actually_add: Optional[bool] = True,
    ) -> int:
        """Match at most one label to this position.

        The matching rule is the base class's, unchanged. The one behavioural difference is the
        ``break`` after a match: the fork's ``LabeledSubjectTask`` keeps looping and can consume
        several labels while still returning ``1``, so the extra ones are counted as handled and
        never produce a position. Taking one per position leaves the rest to be matched at the next
        event, and anything still unmatched at the end surfaces as an uncovered key rather than
        disappearing. Ported from ``task_local.py``, where the ``break`` is the source's own.
        """
        has_label = False
        label_value = None
        matched_label = None

        while True:
            if self.current_label_index == len(self.current_labels):
                break

            current_label = self.current_labels[self.current_label_index]

            if self.observation_window is not None:
                observation_start_time = current_label["prediction_time"] - datetime.timedelta(
                    days=self.observation_window
                )
                is_valid = observation_start_time <= current_date <= current_label["prediction_time"]
                next_valid = (
                    next_date is not None
                    and observation_start_time <= next_date <= current_label["prediction_time"]
                )
            else:
                is_valid = current_date <= current_label["prediction_time"]
                next_valid = next_date is not None and next_date <= current_label["prediction_time"]

            if next_valid:
                # A later position is also inside the window, so give it the chance instead: the
                # representation there has strictly more history.
                break

            if is_valid:
                has_label = True
                label_value = current_label["boolean_value"]
                matched_label = current_label
                self.current_label_index += 1
                break
            break

        if not has_label:
            return 0

        self.per_subject_labels.append(int(bool(label_value)))
        self.per_subject_subject_ids.append(int(matched_label["subject_id"]))
        self.per_subject_prediction_timestamps.append(
            _epoch_nanoseconds(matched_label["prediction_time"])
        )
        self.per_subject_event_timestamps.append(_epoch_nanoseconds(current_date))
        return 1

    def get_batch_data(self) -> Mapping[str, np.ndarray]:
        return {
            "labels": np.array(self.batch_labels, dtype=np.int32),
            "subject_ids": np.array(self.batch_subject_ids, dtype=np.int64),
            "prediction_timestamps": np.array(self.batch_prediction_timestamps, dtype=np.int64),
            "event_timestamps": np.array(self.batch_event_timestamps, dtype=np.int64),
        }

    def get_sampled_labels(self, length: int) -> int:
        return length


def labels_from_frame(frame) -> list[dict[str, Any]]:
    """``meds.Label`` dicts from a polars label index, in the shape the task's ``__init__`` expects."""
    return [
        meds.Label(
            subject_id=int(row["subject_id"]),
            prediction_time=row["prediction_time"],
            boolean_value=bool(row["boolean_value"]) if row.get("boolean_value") is not None else False,
        )
        for row in frame.iter_rows(named=True)
    ]


#: The attribute on ``FEMRModel`` holding the encoder. This repository calls it ``backbone``; the
#: femr lineage it descends from called it ``transformer``, which is why ``rewrite_stat_dict`` exists
#: to rename checkpoint keys. Resolved by name rather than assumed, so this code is correct against
#: either and *says* which one it found instead of failing with an AttributeError three frames down.
BACKBONE_ATTRIBUTES = ("backbone", "transformer")


def resolve_encoder_attribute(model: nn.Module) -> str:
    """The NAME of the encoder attribute, never the module itself.

    Deliberately a string. Assigning the encoder to a second attribute of ``FineTuneModel`` would
    register it as a second child module, and ``state_dict()`` -- unlike ``parameters()`` -- does not
    deduplicate: the published checkpoint would carry every encoder tensor twice, under two prefixes,
    at twice the size, and ``encoder_delta`` would be comparing against a copy of itself.
    """
    for name in BACKBONE_ATTRIBUTES:
        if isinstance(getattr(model, name, None), nn.Module):
            return name
    raise RuntimeError(
        f"{type(model).__name__} has no encoder under any of {list(BACKBONE_ATTRIBUTES)}; "
        "the installed package is not a build of this lineage"
    )


class FineTuneModel(nn.Module):
    """MOTOR's encoder plus a two-class linear head, trained end to end.

    Ported from ``finetuning.py``. The head reads the encoder output at the label positions --
    exactly the tensor ``compute_features`` hands a linear probe -- so a probe and this finetune
    consume the same representation and differ only in whether the encoder receives gradient.
    """

    def __init__(self, model: nn.Module, hidden_size: int, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = model
        # A string, not a module. See resolve_encoder_attribute.
        self.encoder_attribute = resolve_encoder_attribute(model)
        self.classifier = nn.Linear(hidden_size, num_classes)

    @property
    def encoder(self) -> nn.Module:
        return getattr(self.backbone, self.encoder_attribute)

    def forward(self, batch):
        batch = remove_first_dimension(batch)
        subject_ids = batch["subject_ids"]
        s = torch.zeros_like(subject_ids, device=subject_ids.device)
        s[1:] = subject_ids[1:] != subject_ids[:-1]
        s = torch.cumsum(s, dim=0).type(torch.uint8)
        features = self.encoder(batch["transformer"], s)
        features = features.reshape(-1, features.shape[-1])
        features = features[batch["transformer"]["label_indices"], :]
        return self.classifier(features), features


class FrozenEncoderModel(nn.Module):
    """MOTOR's encoder, with nothing on top of it.

    MOTOR-FT's ``FineTuneModel`` is this plus ``nn.Linear(hidden_size, 2)`` and gradient. Removing
    those two things is the entire difference between the arms, so the class is kept in the same
    shape -- same attribute name for the encoder, same ``forward`` up to the final projection -- and
    the head is simply absent rather than present-and-frozen. A frozen head would still be a tensor
    in the checkpoint that somebody could later train by accident.

    The returned tensor is exactly what ``FEMRModel.forward(..., return_reprs=True)`` puts in
    ``result["representations"]``: ``FEMRTransformer``'s ``out_norm`` output after the last encoder
    layer, gathered at ``label_indices``. ``tests/test_ora_api_contract.py`` holds that against the
    installed package rather than against this docstring.
    """

    def __init__(self, model: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.backbone = model
        # A string, not a module. See resolve_encoder_attribute.
        self.encoder_attribute = resolve_encoder_attribute(model)
        self.hidden_size = int(hidden_size)

    @property
    def encoder(self) -> nn.Module:
        return getattr(self.backbone, self.encoder_attribute)

    def forward(self, batch):
        batch = remove_first_dimension(batch)
        subject_ids = batch["subject_ids"]
        s = torch.zeros_like(subject_ids, device=subject_ids.device)
        s[1:] = subject_ids[1:] != subject_ids[:-1]
        s = torch.cumsum(s, dim=0).type(torch.uint8)
        features = self.encoder(batch["transformer"], s)
        features = features.reshape(-1, features.shape[-1])
        return features[batch["transformer"]["label_indices"], :]


def remove_first_dimension(data: Any) -> Any:
    """Undo ``processor.collate``'s ``_add_dimension``. Ported verbatim; femr's own is private to
    ``FEMRModel.forward``, which this model deliberately does not go through."""
    if isinstance(data, collections.abc.Mapping):
        return {key: remove_first_dimension(value) for key, value in data.items()}
    if isinstance(data, torch.Tensor):
        return data.squeeze(dim=0) if data.shape[0] == 1 else data
    if isinstance(data, np.ndarray):
        return np.squeeze(data, axis=0) if data.shape[0] == 1 else data
    return data


def to_device(data: Any, device) -> Any:
    import motor._ora.models.architecture.embedding

    return motor._ora.models.architecture.embedding.to_device(data, device)
