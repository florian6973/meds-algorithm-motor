# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/backend.py
# (originally calls ORA (zilinjing/femr_chao_meds_v3@5adf7c6) src/ora/omop_meds_tutorial/prepare.py and pretrain.py logic through the library API, with loss_type=motor).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Our changes are licensed under this package's MIT license; the code adapted from ORA/FEMR remains under
# the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt). See NOTICE.
"""The pretraining half: everything that needs ``ora``, torch or meds_reader.

``preprocess_data`` and ``pretrain`` live here. They call the library API of
``florian6973/femr_chao_meds_v3`` (the ``ora`` package) directly, in the order and with the
hyperparameters its ``prepare.py`` and ``pretrain.py`` use, with ``loss_type="motor"``. Calling the
library rather than the scripts avoids their operator-facing scaffolding -- hydra config discovery,
wandb, an Athena ontology download -- while leaving the computation the same.
``motor_ft.finetune`` holds the supervised half.

Imports are inside functions on purpose. ``meds_reader`` ships no linux-aarch64 wheel and
``xformers`` -- which ``motor._ora.models.architecture.embedding`` imports at module scope -- ships none at
all, so this stack installs on x86_64 only. Keeping it out of import time lets the contract tests,
command discovery, the windowing tests, the SLURM dry run and prediction assembly run anywhere.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import _sources as cfg
from . import _data as io
from . import _loader
from . import _watch
from . import _workers
from .config import PreprocessSettings, PretrainSettings
from ._ontology import build_ontology

ONTOLOGY_FILE = "ontology.pkl"
TOKENIZER_DIR = "tokenizer"
TASK_FILE = "motor_task.pkl"
TRAIN_BATCHES = "train_batches"
VAL_BATCHES = "val_batches"
SPLIT_FILE = "main_split.csv"
VOCAB_FILE = "vocabulary_codes.txt"
TASKS_FILE = "motor_tasks.txt"
MEDS_READER_DIR = "meds_reader"
MODEL_DIR = "motor_model"


def apply_runtime_fixes(start_method: str = "default") -> dict[str, Any]:
    """Optionally change how ``meds_reader`` starts its worker processes.

    ``meds_reader/__init__.py`` sets ``mp = multiprocessing.get_context("spawn")`` at module scope and
    ``SubjectDatabase`` reads that global when ``num_threads != 1``, forking one worker per thread and
    talking to them over ``SimpleQueue`` pipes [read, 0.1.13]. So ``mp`` is a real hook, and it must be
    set before the first ``SubjectDatabase``.

    **The default is to leave it alone, and that is a correction.** An earlier revision forced
    ``fork`` unconditionally, on a peer session's report that spawn fails on this cluster. Forcing it
    was wrong for this port even if the report is right for theirs: by the time a database is opened
    here, the process already has polars' thread pool and the artifact memory sampler running, and
    forking a process with live threads gives children that inherit locks no thread in the child
    holds. The observed symptom was ``num_threads`` children dying instantly with zero CPU while the
    parent blocked forever in ``pipe_read`` -- exactly that shape, on a 64K fixture.

    ``fork`` remains available for anyone who establishes that spawn genuinely fails for them. Either
    way the choice is recorded in the artifact rather than applied silently.
    """
    import multiprocessing

    import meds_reader

    if start_method == "default":
        return {"meds_reader_start_method": "default (library's own)", "patched": False}
    if start_method not in ("fork", "spawn", "forkserver"):
        raise ValueError(
            f"meds_reader_start_method={start_method!r}; expected 'default', 'fork', 'spawn' or "
            "'forkserver'"
        )
    if not hasattr(meds_reader, "mp"):
        return {
            "meds_reader_start_method": start_method,
            "patched": False,
            "note": "installed meds_reader has no `mp` attribute to patch",
        }
    meds_reader.mp = multiprocessing.get_context(start_method)
    return {"meds_reader_start_method": start_method, "patched": True}


def runtime_info() -> dict[str, Any]:
    """Identify the code that actually ran.

    ORA is vendored as ``motor._ora`` from a fixed commit (see NOTICE), so the package version of
    this distribution identifies it; the resolved third-party set is recorded because ORA's own
    dependency bounds are open-ended.
    """
    from importlib.metadata import PackageNotFoundError, distributions, version

    info: dict[str, Any] = {"expected": cfg.source_revisions()}
    try:
        info["meds_algorithm_motor"] = version("meds-algorithm-motor")
    except PackageNotFoundError:  # pragma: no cover - source checkout without install metadata
        info["meds_algorithm_motor"] = None
    try:
        info["environment"] = {
            dist.metadata["Name"].lower(): dist.version
            for dist in distributions()
            if dist.metadata.get("Name")
        }
    except Exception as error:  # pragma: no cover
        info["environment"] = f"unavailable: {error}"
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count())
    except Exception:  # pragma: no cover
        info["cuda_available"] = None
    return info


def gpu_measurements(device: str | None = None) -> dict[str, Any]:
    """Peak device memory for the device this command actually used, or a stated reason there is none.

    Never returns an unexplained null. Three different situations -- no CUDA device, torch raising,
    and a genuine zero -- once produced the identical block with ``source: None``, so a reader could
    not tell them apart. ``source`` always says which case it was.

    **``device`` is not optional in spirit, and here is why.** An earlier revision measured whenever
    ``torch.cuda.is_available()``, without asking whether the run used the GPU. On a CPU run on a
    host that has one, every manifest came back with ``peak_allocated_bytes: 512``,
    ``peak_reserved_bytes: 2097152`` and ``device: NVIDIA GB10`` [measured] -- which reads as "this
    stage ran on a GB10 and used 2 MB", for a stage that never put a tensor on it. Those bytes are
    torch's incidental CUDA context. 512 bytes for an 11-layer transformer's forward and backward is
    implausible on its face, and that implausibility was the only thing distinguishing the record
    from a true one.
    """
    if device is not None and not str(device).startswith("cuda") and str(device) != "auto":
        return {
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
            "source": f"not measured: this command ran on device={device!r}, not a GPU",
            "device": str(device),
        }
    try:
        import torch
    except Exception as error:  # pragma: no cover
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None,
                "source": f"torch unavailable: {type(error).__name__}: {error}"}
    try:
        if not torch.cuda.is_available():
            return {"peak_allocated_bytes": None, "peak_reserved_bytes": None,
                    "source": "no CUDA device visible to this process"}
        return {
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "source": "torch.cuda.max_memory_allocated",
            "device": torch.cuda.get_device_name(0),
        }
    except Exception as error:  # pragma: no cover
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None,
                "source": f"query failed: {type(error).__name__}: {error}"}


def meds_reader_convert_executable() -> str:
    """Locate ``meds_reader_convert``, beside this interpreter before anywhere on PATH.

    ``meds_reader`` installs its converter into the same ``bin/`` as the interpreter that has the
    package, and that directory is not necessarily on ``PATH`` -- notably when the model is invoked
    as ``<venv>/bin/python -m motor_ft`` from a process whose PATH belongs to a different
    environment, which is exactly how ``tests/e2e.py`` and SLURM both call it. A bare
    ``shutil.which`` finds nothing there and reports the package as missing when it is installed.

    Preferring the interpreter's own ``bin/`` also removes a subtler hazard: with several
    environments on PATH, ``which`` can return a converter from a *different* meds_reader than the
    one this process will read the database with.
    """
    import sysconfig

    # NOT Path(sys.executable).resolve(): a venv's bin/python is a symlink to the base interpreter,
    # and resolving it walks out of the venv and past the scripts that were installed into it.
    candidates = [
        Path(sys.executable).parent / "meds_reader_convert",
        Path(sysconfig.get_path("scripts")) / "meds_reader_convert",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("meds_reader_convert")
    if found is not None:
        return found
    raise RuntimeError(
        "meds_reader_convert is neither beside this interpreter nor on PATH.\n"
        f"  interpreter: {sys.executable}\n"
        + "".join(f"  looked for:  {candidate}\n" for candidate in candidates)
        + "It ships with the meds_reader package; install requirements.txt into the interpreter "
        "that runs this model."
    )


def convert_meds_reader(
    meds_dir: Path, destination: Path, num_threads: int, timeout_seconds: int
) -> dict[str, Any]:
    """``meds_reader_convert $OMOP_MEDS $OMOP_MEDS_READER --num_threads 16`` (tutorial step 1).

    Output is streamed rather than captured, and the call is bounded. Capturing it meant no progress
    was visible for however long the conversion took -- 22 minutes on a full extract [transcribed from
    #9] -- and an unbounded ``subprocess.run`` turned any hang into an indefinite one that had to be
    diagnosed from ``ps`` and ``/proc`` after the fact. Both are the same mistake: trading away
    visibility for tidiness at the one moment it is needed.
    """
    executable = meds_reader_convert_executable()
    if destination.exists():
        shutil.rmtree(destination)
    command = [executable, str(meds_dir), str(destination), "--num_threads", str(num_threads)]
    print(f"motor: {' '.join(command)}", file=sys.stderr, flush=True)
    started = time.monotonic()
    try:
        completed = subprocess.run(command, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"meds_reader_convert did not finish within {timeout_seconds}s.\n"
            f"$ {' '.join(command)}\n"
            "It is a native binary, so a hang here is inside meds_reader rather than in Python. "
            "Bisect with num_threads=1, which skips its worker path entirely. Raise "
            "meds_reader_convert_timeout_seconds if the extract is simply large."
        ) from None
    if completed.returncode:
        raise RuntimeError(
            f"meds_reader_convert failed ({completed.returncode})\n$ {' '.join(command)}\n"
            "Its output is above, streamed rather than captured."
        )
    return {
        "command": command,
        "destination": str(destination),
        "seconds": round(time.monotonic() - started, 3),
    }


#: Event properties this library reads by direct attribute access, so a database lacking them
#: raises. ``MOTOR_SurvivalCalculator.__init__`` does ``event.numeric_value``/``event.text_value``
#: where upstream femr 0.2.4 used ``getattr(event, ..., None)`` [read]. meds_reader exposes only the
#: properties its converter found, and MEDS treats ``text_value`` as optional, so a valid MEDS
#: dataset can be unusable here.
#:
#: These two are also what decides whether an event can be a MOTOR *target* at all: the calculator
#: skips any event carrying either. See ``config.MOTOR_TARGET_SEMANTICS``.
ORA_REQUIRED_EVENT_PROPERTIES = ("numeric_value", "text_value")


def assert_ora_preconditions(database) -> dict[str, Any]:
    """Fail before the prefit, in the parent, rather than inside a worker.

    This matters more than the message it produces. ``MOTORTask.fit_pretraining_task_info`` reaches
    ``SurvivalCalculator`` through ``db.map``, which runs in ``num_threads`` worker processes; when a
    worker raises, meds_reader's parent blocks forever on the result queue instead of propagating it.
    A clean ``AttributeError`` at ``num_threads=1`` becomes an indefinite hang with no output at
    ``num_threads=4`` [measured by meds-model-cluster: identical error, one exits 1, four deadlock].
    Checking here converts that class of failure into a message.
    """
    properties = dict(getattr(database, "properties", {}) or {})
    missing = [name for name in ORA_REQUIRED_EVENT_PROPERTIES if name not in properties]
    if missing:
        raise RuntimeError(
            f"the meds_reader database exposes no {missing} on its events, and this library reads "
            "them by direct attribute access.\n"
            "ora/models/tasks/motor.py MOTOR_SurvivalCalculator.__init__ does `event.numeric_value "
            "is not None or event.text_value is not None`; upstream femr 0.2.4 used getattr(..., "
            "None) there, so this is a property of this lineage rather than a problem with your "
            "data.\n"
            "meds_reader exposes only the properties its converter found, so the fix is a column: "
            "give the MEDS shards an all-null column of the right type for each missing property and "
            "re-convert. MEDS treats text_value as optional; this library does not.\n"
            f"Properties present: {sorted(properties)}"
        )
    return {"checked": list(ORA_REQUIRED_EVENT_PROPERTIES), "properties": sorted(properties)}


def assert_tokenizer_time_statistics(tokenizer) -> dict[str, Any]:
    """Reject a degenerate time-statistics fit before the batch build reaches it.

    ``HierarchicalTokenizer.get_time_data`` computes ``(value - mean) / std`` with **no guard on a
    zero denominator** [read], and ``std`` is exactly 0 whenever every observation in a bucket is
    identical -- a cohort whose events are perfectly regularly spaced gives every ``delta`` the same
    value. ``get_time_data`` is reached from ``BatchCreator.add_subject`` inside ``convert_dataset``'s
    workers, so the resulting ``ZeroDivisionError`` arrives as a deadlock rather than a traceback.

    Checked here, in the parent, immediately after the tokenizer is fitted and before any batch is
    built. Same reasoning as :func:`assert_ora_preconditions`: the failures that cost the most are
    the ones that reach a worker.
    """
    stats = dict(tokenizer.dictionary.get("age_stats", {}))
    degenerate = sorted(name for name, value in stats.items() if not value.get("std"))
    if degenerate:
        raise RuntimeError(
            f"the fitted time statistics have zero standard deviation for {degenerate}, and "
            "HierarchicalTokenizer.get_time_data divides by it without a guard, so batch "
            "construction would raise ZeroDivisionError inside a worker and hang.\n"
            "A bucket collapses when every observation in it is identical: `delta` when events are "
            "perfectly regularly spaced, `age` when every subject has the same age at every event. "
            "Real cohorts have spread; synthetic ones need it written in deliberately.\n"
            f"Fitted: { {k: round(v.get('std', 0.0), 6) for k, v in stats.items()} }"
        )
    return {
        "buckets": sorted(stats),
        "min_std": min((v.get("std", 0.0) for v in stats.values()), default=None),
    }


#: ``FEMRBatchProcessor.convert_dataset`` used to pass ``num_proc // 4`` to
#: ``datasets.Dataset.from_generator`` [processor.py:587], so anything below 4 asked datasets for zero
#: workers. The vendored copy carries FEMR's fix 264eb13 (``(num_proc + 3) // 4``), so one is enough.
FEMR_CONVERT_MIN_PROC = 1


def parameter_counts(model) -> dict[str, int]:
    """Trunk, head and total, counted off the constructed model rather than derived from shapes.

    The head's size is a property of the RUN, not of the settings: ``task_layer`` is
    ``Linear(final_layer_size, num_tasks)`` and ``num_tasks`` is whatever
    ``fit_pretraining_task_info`` returned after its rarity filter -- 7,370 on NWICU against the
    8,192 requested. Two arms with identical architecture settings therefore have different
    parameter counts, which is exactly the question a cross-arm comparison needs answered and
    cannot answer from a config.
    """
    total = sum(p.numel() for p in model.parameters())
    trunk = sum(p.numel() for name, p in model.named_parameters() if "task" not in name)
    return {"total": int(total), "trunk": int(trunk), "task_head": int(total - trunk)}


def stop_reason(
    *,
    steps_run: int,
    step_budget: int,
    epochs_run: float,
    epoch_budget: float,
    max_steps_setting: int,
    patience_counter: int,
    patience: int,
    lr_at_stop: float | None = None,
    time_budget_hours: float | None = None,
    time_budget_hit: bool = False,
) -> dict[str, Any]:
    """Why training ended, from the mechanism rather than from epoch arithmetic.

    **A correction.** An earlier revision recorded ``early_stopped = epochs_run < num_train_epochs``,
    which is true whenever a run ends before its epoch budget *for any reason*. On the demo, where
    ``max_steps=60`` caps the run at 1.05 of 20 epochs, it reported ``early_stopped: True`` for a run
    where early stopping never fired [measured]. It would say the same for a preemption.

    That it is correct on a production run is what makes it dangerous: the field reads plausibly
    exactly where it is wrong, and is never checked where it is right. So the reason is read from
    the two things that actually decide it -- the resolved step budget the Trainer computed, and the
    early-stopping callback's own patience counter.
    """
    hit_budget = steps_run >= step_budget > 0
    fired = patience > 0 and patience_counter >= patience
    if max_steps_setting > 0 and hit_budget:
        reason = "max_steps"
    elif time_budget_hit and not fired:
        reason = "time_budget"
    elif fired:
        reason = "early_stopping"
    elif hit_budget:
        reason = "budget_exhausted"
    else:
        reason = "stopped_before_budget_without_early_stopping"
    return {
        "reason": reason,
        "steps_run": steps_run,
        "step_budget": step_budget,
        "epochs_run": epochs_run,
        "epoch_budget": epoch_budget,
        "max_steps_setting": max_steps_setting,
        "early_stopping_fired": fired,
        "time_budget_hours": time_budget_hours,
        "time_budget_hit": time_budget_hit,
        "patience_counter": patience_counter,
        "patience": patience,
        # The LR schedule spans the EPOCH BUDGET, so any stop before it truncates the anneal. A
        # reader seeing `epochs_run: 11, epoch_budget: 20` has to already know that to notice, and
        # a peer had to reconstruct it from a progress bar's denominator. Recorded explicitly.
        "schedule_completed_fraction": (steps_run / step_budget) if step_budget > 0 else None,
        "lr_at_stop": lr_at_stop,
        "anneal_truncated": bool(fired and steps_run < step_budget),
        "note": "reason=max_steps means a step-capped run (the demo, or a profiling run) and says "
        "nothing about convergence; early_stopping means the callback's patience was exhausted; "
        "budget_exhausted means the full epoch budget ran without converging; time_budget means "
        "pretrain.max_train_hours was reached first (evaluated and saved at that step, best checkpoint published). "
        "anneal_truncated=true means the run stopped with lr_at_stop still above zero: "
        "lr_scheduler_type is linear over the whole epoch budget, so the published backbone never "
        "received the low-LR tail of its own schedule. That is the source's behaviour, inherited "
        "deliberately, not a fault of this run -- but a shorter budget is a DIFFERENT schedule, so "
        "it is also not a reason to lower num_train_epochs to the observed stopping epoch.",
    }


def apply_device(arguments: dict[str, Any], device: str) -> dict[str, Any]:
    """Fold a requested device into ``TrainingArguments``, and say what it decided.

    Gate on the device the run will use, not on whether torch can see one. On this project's aarch64
    development host torch reports CUDA -- there is a GPU -- while xformers ships no kernel for its
    compute capability, so "CUDA is available" and "the GPU works" are different questions and
    answering the first one costs a whole gate.

    Mutates ``arguments`` and returns the record that goes in the manifest, because a device choice
    that is not written down is one a reader has to infer from wall time.
    """
    note: dict[str, Any] = {"requested": device}
    device = resolve_device(device) if device == "auto" else device
    note["resolved"] = device
    if device == "cpu":
        arguments["use_cpu"] = True
        if arguments.get("bf16"):
            # The CPU attention path computes in fp32 regardless; bf16 here would only affect the
            # rest of the graph, in a regime this model was not written for.
            arguments["bf16"] = False
            note["bf16_disabled"] = "forced off for a CPU run"
    elif device != "auto" and not device.startswith("cuda"):
        raise ValueError(f"device={device!r}; expected 'auto', 'cpu' or 'cuda[:n]'")
    note["use_cpu"] = bool(arguments.get("use_cpu", False))
    note["bf16"] = bool(arguments.get("bf16", False))
    return note


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda:0`` when torch sees a GPU, else ``cpu``; anything else is returned unchanged.

    The CPU path is ORA's own: ``memory_efficient_attention_wrapper`` dispatches to a pure-PyTorch
    reference attention for CPU tensors, so a CPU run is slow but complete.
    """
    if device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def convert_num_proc(requested: int) -> int:
    """Floor the worker count that reaches the library's dataset conversion.

    Enforced here rather than at each call site. A sibling port applied the rule in its preprocess
    stage and let its inference stage pass the value straight through, so a demo's ``num_proc=2``
    became ``Pool(0)``. This port has three call sites -- preprocess, the finetune's batch build and
    predict's -- and every one of them goes through this function.

    Deliberately *not* applied to the meds_reader worker count, which is a different quantity that
    happens to share a setting: the demo runs that at 1 on purpose, because meds_reader's parent
    blocks forever when a worker raises.
    """
    return max(FEMR_CONVERT_MIN_PROC, int(requested))


def survival_family_filter_is_active() -> dict[str, Any]:
    """Ask the *installed* calculator whether it drops LAB/MEDICATION/INFUSION events.

    At the pinned commit the filter is **commented out**, so those families are eligible MOTOR
    targets and this should report ``active: False``. Other builds of this lineage drop them before
    anything else looks at an event, which is a different pretraining objective on the same data.
    Whether it is active is the single most consequential fact about which build is installed, and
    reading a version string cannot tell you: every commit reports the same static 0.2.0.

    So it is measured behaviourally, on a two-event fake subject. A ``LAB//`` code that reaches
    ``future_times`` means the filter is gone. Duck-typed rather than mocked: the calculator
    touches only ``subject.events``, each event's ``time``/``code``/``numeric_value``/``text_value``,
    and ``ontology.get_all_parents`` [read].
    """
    import datetime

    import motor._ora.models.tasks.motor

    class _Event:
        def __init__(self, code: str, time: datetime.datetime) -> None:
            self.code = code
            self.time = time
            self.numeric_value = None
            self.text_value = None

    class _Subject:
        def __init__(self, events) -> None:
            self.subject_id = 1
            self.events = events

    class _FlatOntology:
        @staticmethod
        def get_all_parents(code: str) -> set[str]:
            return {code}

    base = datetime.datetime(2020, 1, 1)
    probe_code = "LAB//motor_ft_probe"
    control_code = "DIAGNOSIS//motor_ft_probe"
    subject = _Subject([_Event(probe_code, base), _Event(control_code, base + datetime.timedelta(days=1))])
    calculator = motor._ora.models.tasks.motor.MOTOR_SurvivalCalculator(
        _FlatOntology(), subject, {probe_code, control_code}
    )
    seen = set(calculator.future_times)
    if control_code not in seen:
        raise RuntimeError(
            "the installed MOTOR_SurvivalCalculator did not register a plain DIAGNOSIS event as a "
            "survival event, so this probe cannot tell whether the code-family filter is active. "
            "That is a change to its contract, not a filter question; check the installed commit "
            "against config.ORA_COMMIT."
        )
    return {
        "active": probe_code not in seen,
        "probe_code": probe_code,
        "control_code": control_code,
        "basis": "behavioural: a LAB event offered to SurvivalCalculator with a whitelist containing it",
    }


def reconcile_survival_family_filter(
    requested_families, *, vocabulary_codes
) -> dict[str, Any]:
    """Make the requested family exclusion true, whichever build is installed, or refuse.

    ``requested_families`` is what the run asks to exclude from MOTOR's task set. The installed
    build may already do it or may not, and no version string distinguishes the two. Four cases, and
    only one of them is a silent no-op:

    * requested and already active -> nothing to add; recorded so the artifact says which mechanism
      applied it.
    * requested and not active -> **the default here is neither: nothing is requested and nothing is
      active.** When a run does request them, expand the families over the fitted vocabulary and
      hand them to
      ``fit_pretraining_task_info(codes_to_skip=...)``. Under a flat ontology
      ``get_all_parents(code) == {code}``, so a skipped code is whitelisted nowhere and contributes
      to neither ``future_times`` nor ``survival_events`` -- which is the excluded-event behaviour.
      ``tests/test_family_filter.py`` asserts that equivalence rather than assuming it.
    * not requested and not active -> ORA's behaviour, delivered by the library. Fine.
    * not requested but active -> **refused.** Undoing a filter the library applies needs a patched
      library, and quietly running the filtered objective while the manifest says the families were
      included is exactly the kind of plausible wrong answer this port is built to prevent.
    """
    requested = tuple(requested_families or ())
    detected = survival_family_filter_is_active()
    active = bool(detected["active"])
    added: list[str] = []
    if requested and not active:
        prefixes = tuple(f"{family}/" for family in requested)
        added = sorted(
            code
            for code in vocabulary_codes
            if code in requested or code.startswith(prefixes) or code.split("/")[0] in requested
        )
    if not requested and active:
        raise RuntimeError(
            "motor_exclude_code_families is empty, which asks for this repository's behaviour at "
            "5adf7c6, but the installed MOTOR_SurvivalCalculator applies the family filter itself "
            "and no argument turns it off. Running anyway would pretrain on the filtered objective "
            "while the manifest recorded the unfiltered one.\n"
            f"Installed filter is active for {list(config_families())}. Either install the pinned "
            "commit, whose filter is commented out, or set motor_exclude_code_families explicitly "
            "so the manifest says what the run actually did."
        )
    return {
        "requested_families": list(requested),
        "library_filter_active": active,
        "applied_by": "installed MOTOR_SurvivalCalculator"
        if active
        else ("codes_to_skip" if added else "nothing to apply"),
        "codes_added_to_skip": added,
        "codes_added_to_skip_count": len(added),
        "detection": detected,
    }


def config_families():
    from . import _sources as cfg

    return cfg.OPTIONAL_EXCLUDED_CODE_FAMILIES


#: What the checkpoint loader looks for, via transformers' SAFE_WEIGHTS_NAME / WEIGHTS_NAME.
MODEL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def model_weights_path(pretrained_dir: Path) -> Path:
    """Resolve the directory the model is loaded from, inside a ``pretrained_model`` artifact.

    ``pretrain`` publishes an artifact whose root holds the contract envelope -- ``manifest.yaml``,
    ``summary.json``, ``trainer_state.json`` -- and whose payload sits one level down in
    ``motor_model/``, matching the fork's own ``$PRETRAINING_DATA/motor_model`` convention and keeping
    the envelope out of HuggingFace's way.

    ``infer`` previously handed the artifact **root** to ``compute_features``, which looks exactly one
    level too high and fails inside transformers with ``Error no file named model.safetensors``. Both
    stages had a local variable called ``model_dir`` meaning different levels, which is how two pieces
    of the same codebase came to disagree. Resolving it in one place, by name, so they cannot.
    """
    inner = Path(pretrained_dir) / MODEL_DIR
    if any((inner / name).is_file() for name in MODEL_WEIGHT_FILES):
        return inner
    # Tolerate weights at the root: an artifact written by a different convention is still loadable,
    # and guessing wrong here costs a GPU allocation.
    if any((Path(pretrained_dir) / name).is_file() for name in MODEL_WEIGHT_FILES):
        return Path(pretrained_dir)
    raise RuntimeError(
        f"no model weights under {pretrained_dir}: looked for {list(MODEL_WEIGHT_FILES)} in "
        f"{inner} and in the artifact root.\n"
        "pretrain publishes them in motor_model/; if that directory is missing the pretrain artifact "
        "is incomplete rather than misaddressed. Checked here so this fails before a GPU is "
        "allocated, rather than inside transformers' from_pretrained."
    )


def _drop_dataset_cache(dataset, enabled: bool) -> dict[str, Any]:
    """Delete the HuggingFace copy of the batches that ``save_to_disk`` has already duplicated.

    ``convert_dataset`` builds the batches with ``Dataset.from_generator``, which materialises them
    in the datasets cache; ``save_to_disk`` then writes a second, independent copy into the
    artifact. Both exist at once, and the cache copy is not removed on success.

    **``Dataset.cleanup_cache_files()`` alone does not remove it, and this used to call only that.**
    `[measured, datasets/arrow_dataset.py]` it deletes a file only when
    ``f_name.startswith("cache-") and f_name.endswith(".arrow")`` -- the intermediates written by
    ``map``/``filter``. ``from_generator`` output is named by the builder as
    ``{dataset_name}-{split}-{shard}-of-{n}.arrow``, so it matches neither test. On a MIMIC run that
    left ``hf-cache`` at **80 GB** beside an 82 GB ``data``, two copies of one thing, days after the
    stage finished `[reported by the operator]`.

    Worse, the old report read ``{"dropped": True, "removed_files": 0}``. **A count of files that
    could never have been matched is not evidence of reclamation**, so this reports BYTES and says
    so explicitly when it frees nothing.

    Caveat recorded rather than hidden: on Linux, unlinking a file the ``Dataset`` still memory-maps
    frees the name immediately and the blocks only when the mapping closes, which for this stage is
    process exit. So this fixes the steady-state footprint -- the thing that was sitting on a shared
    volume for days -- and not the transient peak. ``REQUIRE_FREE_BYTES`` still has to cover the
    peak.
    """
    if not enabled:
        return {"dropped": False, "reason": "drop_batch_cache=false"}
    try:
        backing = [
            Path(entry["filename"]) for entry in getattr(dataset, "cache_files", []) if entry.get("filename")
        ]
        sizes = {path: path.stat().st_size for path in backing if path.is_file()}
        intermediates = int(dataset.cleanup_cache_files())
        reclaimed = 0
        removed = 0
        for path, size in sizes.items():
            try:
                path.unlink()
            except OSError:
                continue
            reclaimed += size
            removed += 1
        report = {
            "dropped": True,
            "bytes_reclaimed": reclaimed,
            "backing_files_removed": removed,
            "intermediate_files_removed": intermediates,
        }
        if reclaimed == 0:
            report["note"] = (
                "nothing was reclaimed: the dataset reported no backing cache files. That is the "
                "state a bare cleanup_cache_files() call also produces, so treat a zero here as "
                "unverified rather than as a clean cache."
            )
        return report
    except Exception as error:  # pragma: no cover - reported, never fatal
        return {"dropped": False, "reason": f"{type(error).__name__}: {error}"}


@contextlib.contextmanager
def subject_database(path: Path | str, num_threads: int):
    import meds_reader

    # A mapped function that raises must fail the step, not hang it (see _workers).
    _workers.guard_meds_reader()
    with meds_reader.SubjectDatabase(str(path), num_threads=num_threads) as database:
        yield database


def labelled_subjects(database, labels) -> tuple[Any, int]:
    """The database restricted to the labels' subjects that ORA can process, and how many were left out.

    ORA needs each subject's birth date (``_workers.subjects_with_birth``). A labelled subject without one gets no
    representation, so its labels are uncovered and follow ``unreachable_key_policy`` (dropped from a probe's fit,
    predicted at the training prevalence), instead of failing the whole step.
    """
    requested = database.filter(sorted({int(label["subject_id"]) for label in labels}))
    usable = sorted(_workers.subjects_with_birth(requested))
    return database.filter(usable), len(requested) - len(usable)


def window_report(meds_dir: Path, subject_ids, max_length: int) -> dict[str, Any]:
    """What one end-anchored window of ``max_length`` retains, for the subjects being pretrained on.

    ``MOTORTask.needs_exact()`` is False, so ``map_preliminary_batch_stats`` takes its ``else``
    branch: exactly one window per subject, ending at that subject's last label, capped at
    ``max_length = tokens_per_batch // min_subjects_per_batch``. Everything earlier is dropped. The
    fraction retained is a property of the corpus and the chosen window, so it is measured here and
    carried in the manifest rather than estimated later.

    This counts raw MEDS events. A window position is not a raw event -- events yielding no features
    and repeat codes within one calendar day are skipped before a position is appended -- so
    ``max_length`` positions span at least ``max_length`` events and the retained fraction below is
    a lower bound.
    """
    import numpy as np
    import polars as pl

    files = io.meds_data_files(meds_dir)
    # A semi-join rather than is_in: polars deprecated is_in against a collection of the same dtype
    # as ambiguous, and a join means the same thing in every version.
    wanted = pl.LazyFrame({"subject_id": pl.Series(list(subject_ids), dtype=pl.Int64)})
    query = (
        pl.scan_parquet([str(path) for path in files])
        .select("subject_id")
        .group_by("subject_id")
        .len()
        .join(wanted, on="subject_id", how="semi")
    )
    try:
        counts = query.collect(engine="streaming")
    except TypeError:  # polars before the engine= keyword
        counts = query.collect(streaming=True)
    lengths = counts["len"].to_numpy()
    if lengths.size == 0:
        return {"subjects": 0, "max_length": max_length}
    total = int(lengths.sum())
    retained = int(lengths.clip(max=max_length).sum())
    return {
        "basis": "raw MEDS events; a lower bound on retained positions",
        "subjects": int(lengths.size),
        "max_length": int(max_length),
        "events_total": total,
        "events_retained": retained,
        "retained_fraction": round(retained / total, 6) if total else None,
        "subjects_truncated": int((lengths > max_length).sum()),
        "subjects_truncated_fraction": round(float((lengths > max_length).mean()), 6),
        "events_per_subject_p50": int(np.percentile(lengths, 50)),
        "events_per_subject_p90": int(np.percentile(lengths, 90)),
        "events_per_subject_p99": int(np.percentile(lengths, 99)),
        "events_per_subject_max": int(lengths.max()),
    }


def _tokenizer_report(tokenizer, settings: PreprocessSettings) -> dict[str, Any]:
    """Describe the fitted dictionary, including whether the budget actually bound.

    ``vocab_size`` is a budget for the whole dictionary; code, text and numeric entries share it.
    Numeric entries carry a hardcoded ``weight = -1``, below the entropy score's global minimum of
    ``entropy(0.5) = -0.693``, so they pre-empt every code and text entry unconditionally; text
    entries compete with codes on the same scale [read].

    ``cap_binding`` is the field worth reading. ``vocab = vocab[:vocab_size]`` then
    ``self.vocab_size = len(vocab)``, so a dictionary holding exactly ``vocab_size`` entries means at
    least that many were eligible and the truncation decided the contents. If it is False the budget
    was never the constraint and the entropy ordering did not select anything away. Two sessions
    spent several rounds inferring this from entry counts; it costs one comparison to record.
    """
    import math

    counts: dict[str, int] = {}
    for entry in tokenizer.dictionary["vocab"]:
        kind = str(entry.get("type"))
        counts[kind] = counts.get(kind, 0) + 1
    fitted = int(tokenizer.vocab_size)

    # A recorded value without its consequence is half a record: a reader of this artifact should not
    # have to fetch the source to learn what min_fraction excludes. entropy(w) is symmetric under
    # w -> 1-w, so the eligible band is exactly [min_fraction, 1 - min_fraction] -- no numeric solving
    # needed. For a min_fraction small enough that 1 - min_fraction rounds to 1.0, the upper cut is
    # not representable and nothing is excluded for being too common except by the exact w == 1 guard.
    fraction = settings.min_fraction
    try:
        min_entropy = fraction * math.log(fraction) + (1 - fraction) * math.log(1 - fraction)
    except ValueError:  # pragma: no cover - only for a degenerate min_fraction
        min_entropy = None
    upper = 1 - fraction
    return {
        "vocab_size": fitted,
        "vocab_size_requested": settings.vocab_size,
        "cap_binding": fitted >= settings.vocab_size,
        "entries_by_type": counts,
        "min_fraction": fraction,
        "min_entropy": min_entropy,
        "eligible_subject_presence_range": [fraction, upper] if upper < 1 else [fraction, None],
        "num_numeric_requested": settings.num_numeric,
        "note": (
            "vocab_size is a budget for the whole dictionary; numeric entries carry a hardcoded "
            "weight of -1 and pre-empt every code and text entry, while text entries compete with "
            "codes on the same entropy scale. A code is eligible only if its subject-presence "
            "fraction over the pretraining split falls in eligible_subject_presence_range; among "
            "eligible codes the ranking peaks at 0.5 and falls away symmetrically, so a tight budget "
            "cuts near-universal codes as well as near-absent ones. cap_binding false means the "
            "budget never constrained the contents."
        ),
    }


def vocabulary_coverage_report(
    meds_dir: Path, subject_ids, vocabulary: set[str], *, top_uncovered: int = 20
) -> dict[str, Any]:
    """How much of the corpus the trained vocabulary can see at all.

    This is the cost of running a flat ontology, and it is larger than "rare codes get no ancestor to
    share". ``BatchCreator.add_subject`` calls ``get_feature_codes`` and, when it comes back empty,
    ``continue``s -- the event yields **no position**, so the model never sees it in any form [read].
    With a hierarchy an out-of-vocabulary code still resolves through an in-vocabulary ancestor and
    the event survives; flat, ``get_all_parents(code) == {code}``, so a code outside the vocabulary
    has nothing to fall back on.

    Reported as an upper bound on events dropped: an event whose code is out of vocabulary still
    produces a position if one of its property values matches a numeric or text vocabulary entry
    [read], which this measure cannot see.
    """
    import polars as pl

    files = io.meds_data_files(meds_dir)
    wanted = pl.LazyFrame({"subject_id": pl.Series(list(subject_ids), dtype=pl.Int64)})
    query = (
        pl.scan_parquet([str(path) for path in files])
        .select("subject_id", "code")
        .join(wanted, on="subject_id", how="semi")
        .group_by("code")
        .len()
    )
    try:
        counts = query.collect(engine="streaming")
    except TypeError:  # polars before the engine= keyword
        counts = query.collect(streaming=True)

    known = pl.DataFrame({"code": pl.Series(sorted(vocabulary), dtype=pl.String)})
    events_total = int(counts["len"].sum())
    covered = counts.join(known, on="code", how="semi")
    events_covered = int(covered["len"].sum())
    uncovered = counts.join(known, on="code", how="anti").sort("len", descending=True)
    return {
        "basis": (
            "share of events whose code is in the trained vocabulary; an upper bound on events "
            "dropped, since an out-of-vocabulary code can still produce a position through a "
            "numeric or text property"
        ),
        "vocabulary_codes": len(vocabulary),
        "codes_observed": int(counts.height),
        "codes_in_vocabulary": int(covered.height),
        "code_coverage": round(covered.height / counts.height, 6) if counts.height else None,
        "events_total": events_total,
        "events_with_in_vocabulary_code": events_covered,
        "event_coverage": round(events_covered / events_total, 6) if events_total else None,
        "top_uncovered_codes": [
            {"code": row["code"], "events": int(row["len"])}
            for row in uncovered.head(top_uncovered).iter_rows(named=True)
        ],
    }


def run_preprocess(
    *,
    meds_dir: Path,
    destination: Path,
    settings: PreprocessSettings,
) -> dict[str, Any]:
    """Tutorial steps 1 and 4: meds_reader conversion, ontology, tokenizer, task, batch caches."""
    import pickle

    # Before ora is imported, because motor._ora.models.processor imports datasets at module scope and
    # datasets resolves its cache location at import time. Unset, the batch cache HuggingFace builds
    # before save_to_disk copies it into the artifact lands in ~/.cache -- on a different volume from
    # the one provisioned for the run, and invisible to any disk check on the output path.
    if settings.hf_cache_dir:
        hf_cache = Path(settings.hf_cache_dir)
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_cache)
        os.environ["HF_DATASETS_CACHE"] = str(hf_cache / "datasets")

    import motor._ora.models.processor
    import motor._ora.models.tasks.motor
    import motor._ora.splits
    from motor._ora.models.tokenizer.hierarchical_tokenizer import HierarchicalTokenizer

    fixes = apply_runtime_fixes(settings.meds_reader_start_method)
    io.assert_meds_dataset(meds_dir)

    # This stage writes the meds_reader database and the batch cache, whose transient peak is
    # roughly twice its finished size because the HuggingFace copy and the artifact copy coexist.
    io.require_free_space(destination, settings.require_free_bytes)
    disk = io.FreeSpaceSampler(destination, interval_seconds=settings.disk_sample_seconds)
    disk.start_sampling()

    reader_dir = destination / MEDS_READER_DIR
    # ORA reads event.numeric_value and event.text_value by attribute, and meds_reader exposes only
    # the columns it finds; MEDS makes both optional. Shards lacking one are converted from a copy
    # carrying an all-null column, which is what a missing optional column means.
    # A dataset without any birth event first gets one per subject (preprocess.missing_birth), since ORA cannot
    # process a subject without one; the value-column normalization then runs on that copy.
    birth_scratch = destination / "_meds_input_births"
    with_births, births = io.with_synthetic_births(meds_dir, birth_scratch, settings.missing_birth)
    scratch = destination / "_meds_input"
    converted_from, normalization = io.with_optional_value_columns(with_births, scratch)
    _watch.mark("meds_reader conversion")
    conversion = convert_meds_reader(
        converted_from, reader_dir, settings.num_threads, settings.meds_reader_convert_timeout_seconds
    )
    conversion["input_normalization"] = normalization
    conversion["missing_birth"] = births
    for directory in (scratch, birth_scratch):
        if directory.exists():
            shutil.rmtree(directory)

    code_metadata_path = reader_dir / "metadata" / "codes.parquet"
    subject_splits_path = reader_dir / "metadata" / "subject_splits.parquet"
    if not code_metadata_path.is_file() or not subject_splits_path.is_file():
        raise RuntimeError(
            f"{reader_dir} has no metadata/codes.parquet or metadata/subject_splits.parquet; "
            "meds_reader_convert did not carry the MEDS metadata across"
        )

    ontology, ontology_summary = build_ontology(
        settings.ontology, code_metadata_path=code_metadata_path
    )
    with open(destination / ONTOLOGY_FILE, "wb") as handle:
        pickle.dump(ontology, handle)

    with subject_database(reader_dir, settings.num_threads) as database:
        preconditions = assert_ora_preconditions(database)
        present = {int(subject_id) for subject_id in database}
        # ORA cannot process a subject without a MEDS_BIRTH event (see _workers); leave them out of pretraining.
        with_birth = _workers.subjects_with_birth(database)
        splits = io.read_subject_splits(reader_dir)
        unknown = sorted(set(splits) - {"train", "tuning", "held_out"})
        pretrain_ids = sorted(
            subject_id
            for split in settings.pretrain_splits
            for subject_id in splits.get(split, [])
            if subject_id in present
        )
        pretrain_without_birth = sum(1 for subject_id in pretrain_ids if subject_id not in with_birth)
        pretrain_ids = [subject_id for subject_id in pretrain_ids if subject_id in with_birth]
        held_out_ids = sorted(
            subject_id for subject_id in splits.get("held_out", []) if subject_id in present
        )
        if not pretrain_ids:
            raise ValueError(
                f"pretrain_splits={list(settings.pretrain_splits)} selected no subjects; "
                f"the dataset declares splits {sorted(splits)}"
            )

        main_split = motor._ora.splits.SubjectSplit(pretrain_ids, held_out_ids)
        main_split.save_to_csv(str(destination / SPLIT_FILE))

        internal = motor._ora.splits.generate_hash_split(
            pretrain_ids, settings.val_split_seed, frac_test=settings.val_fraction
        )
        main_database = database.filter(pretrain_ids)
        train_database = main_database.filter(internal.train_subject_ids)
        val_database = main_database.filter(internal.test_subject_ids)

        _watch.mark("tokenizer fit")
        tokenizer = HierarchicalTokenizer.train(
            main_database,
            vocab_size=settings.vocab_size,
            ontology=ontology,
            num_numeric=settings.num_numeric,
            min_fraction=settings.min_fraction,
        )
        time_statistics = assert_tokenizer_time_statistics(tokenizer)
        tokenizer.save_pretrained(destination / TOKENIZER_DIR)

        codes_to_skip: list[str] = []
        if settings.motor_codes_to_skip:
            import polars as pl

            codes_to_skip = pl.read_parquet(settings.motor_codes_to_skip)["code"].to_list()

        family_filter = reconcile_survival_family_filter(
            settings.motor_exclude_code_families,
            vocabulary_codes=[
                entry["code_string"]
                for entry in tokenizer.dictionary["vocab"]
                if entry["type"] == "code"
            ],
        )
        codes_to_skip = sorted(set(codes_to_skip) | set(family_filter["codes_added_to_skip"]))

        candidate_codes = sum(1 for entry in tokenizer.dictionary["vocab"] if entry["type"] == "code")
        if candidate_codes == 0:
            # ORA would fail inside np.percentile on an empty sample; say what actually happened.
            raise RuntimeError(
                f"the fitted vocabulary ({len(tokenizer.dictionary['vocab'])} entries) contains no plain "
                "code entries, only numeric-value bins, so MOTOR has no survival tasks to fit. Raise "
                f"preprocess.vocab_size (now {settings.vocab_size}) or lower preprocess.num_numeric "
                f"(now {settings.num_numeric})."
            )

        _watch.mark("MOTOR task fit")
        motor_task = motor._ora.models.tasks.motor.MOTOR_Task.fit_pretraining_task_info(
            main_database,
            tokenizer,
            num_tasks=settings.num_tasks,
            num_bins=settings.num_bins,
            final_layer_size=settings.final_layer_size,
            codes_to_skip=codes_to_skip,
        )
        if not motor_task.pretraining_task_info:
            raise RuntimeError(
                "MOTORTask.fit_pretraining_task_info produced no tasks: every candidate code was "
                "either never observed as a survival event or rarer than 1/1000.\n"
                "The usual cause is the family filter rather than the data. SurvivalCalculator "
                "drops every event whose code family is LAB, MEDICATION, INFUSION_START or "
                "INFUSION_END, while the task set is drawn from the first num_tasks entries of the "
                "tokenizer vocabulary in entropy order -- which on a lab-heavy cohort are mostly "
                "codes that can never be observed as survival events. Raise num_tasks and/or "
                "vocab_size so survival-eligible codes come into range, or use motor_codes_to_skip "
                "to keep the excluded families out of the candidate list.\n"
                "On a very small cohort the other cause is event spacing: _prefit_motor_map skips "
                "events whose date equals the next event's date or the subject's birth date."
            )
        with open(destination / TASK_FILE, "wb") as handle:
            pickle.dump(motor_task, handle)

        # Plain-text dumps of what the model actually selected. The pickles above need ora to read,
        # which the test environment cannot have (ora pins meds==0.3.3, meds-evaluation needs
        # >=0.4), so a test that has to prove a known code reaches the model's vocabulary and task
        # set would otherwise have nothing to read.
        (destination / VOCAB_FILE).write_text(
            "\n".join(
                entry["code_string"]
                for entry in tokenizer.dictionary["vocab"]
                if entry["type"] == "code"
            )
        )
        (destination / TASKS_FILE).write_text(
            "\n".join(task[0] for task in motor_task.pretraining_task_info)
        )
        vocabulary_codes = set(tokenizer.code_lookup)

        processor = motor._ora.models.processor.FEMRBatchProcessor(tokenizer, motor_task)
        convert_procs = convert_num_proc(settings.num_threads)

        _watch.mark(f"train batches ({convert_procs} processes)")
        train_batches = processor.convert_dataset(
            train_database,
            tokens_per_batch=settings.tokens_per_batch,
            min_subjects_per_batch=settings.min_subjects_per_batch,
            num_proc=convert_procs,
        )
        train_batches.set_format("pt")
        train_batches.save_to_disk(str(destination / TRAIN_BATCHES))
        train_batch_count = len(train_batches)
        train_cache = _drop_dataset_cache(train_batches, settings.drop_batch_cache)

        _watch.mark("validation batches")
        val_batches = processor.convert_dataset(
            val_database,
            tokens_per_batch=settings.tokens_per_batch,
            min_subjects_per_batch=settings.val_min_subjects_per_batch,
            num_proc=convert_procs,
        )
        val_batches.set_format("pt")
        val_batches.save_to_disk(str(destination / VAL_BATCHES))
        val_batch_count = len(val_batches)
        val_cache = _drop_dataset_cache(val_batches, settings.drop_batch_cache)

        summary: dict[str, Any] = {
            "runtime": runtime_info(),
            "runtime_fixes": fixes,
            "ora_preconditions": preconditions,
            "meds_reader": conversion,
            "ontology": ontology_summary,
            "splits": {
                "pretrain_splits": list(settings.pretrain_splits),
                "pretrain_subjects": len(pretrain_ids),
                "held_out_subjects": len(held_out_ids),
                "internal_val_subjects": len(internal.test_subject_ids),
                "pretrain_subjects_without_birth_left_out": pretrain_without_birth,
                "held_out_subjects_without_birth": sum(1 for s in held_out_ids if s not in with_birth),
                "unexpected_split_names": unknown,
            },
            "tokenizer": {**_tokenizer_report(tokenizer, settings), "time_statistics": time_statistics},
            "motor_task": {
                "requested_tasks": settings.num_tasks,
                "fitted_tasks": len(motor_task.pretraining_task_info),
                "num_bins": settings.num_bins,
                "final_layer_size": settings.final_layer_size,
                "codes_to_skip": len(codes_to_skip),
                "family_filter": family_filter,
            },
            "batches": {
                "train": train_batch_count,
                "val": val_batch_count,
                "intermediate_cache": {"train": train_cache, "val": val_cache},
                "tokens_per_batch": settings.tokens_per_batch,
                "train_max_length": settings.tokens_per_batch // settings.min_subjects_per_batch,
                "val_max_length": settings.tokens_per_batch // settings.val_min_subjects_per_batch,
                "convert_num_proc": convert_procs,
            },
        }

    if settings.vocabulary_coverage_report:
        _watch.mark("vocabulary coverage report")
        coverage = vocabulary_coverage_report(meds_dir, pretrain_ids, vocabulary_codes)
        summary["vocabulary_coverage"] = coverage
        # metadata/codes.parquet and the data shards can disagree: on the MEDS-DEV demo the table
        # lists 3,148 codes against 7,523 in the shards [transcribed from #9], while on the canonical
        # MIMIC extract it is complete. Both counts are already here; this says so out loud rather
        # than leaving a reader to notice, because the metadata count is the one that reads like an
        # authoritative "how many codes does this dataset have".
        declared = summary["ontology"].get("codes")
        # Over ALL shards, not the pretraining split. codes_observed in the coverage block is
        # train-only by design -- the vocabulary is fitted there -- while metadata/codes.parquet
        # describes the whole dataset. Comparing the two was a referent mismatch that made this
        # check unable to PASS: any dataset whose held_out contains a code train does not would
        # report agree=false however complete its metadata was. Found by meds-model-cluster's demo
        # numbers, where 7,089 train-only codes sat next to my own 7,523 all-splits measurement.
        observed = io.distinct_codes(meds_dir)
        summary["code_metadata_consistency"] = {
            "codes_in_metadata_table": declared,
            "codes_observed_in_shards": observed,
            "codes_observed_in_pretrain_splits": coverage.get("codes_observed"),
            "agree": declared == observed,
            "note": (
                "the shard scan is authoritative for what the model sees; the metadata table is "
                "authoritative for parent_codes"
            ),
        }
    if settings.window_report:
        _watch.mark("window report")
        summary["window"] = window_report(
            meds_dir, pretrain_ids, settings.tokens_per_batch // settings.min_subjects_per_batch
        )
    summary["filesystem"] = disk.report()
    report = summary["filesystem"]
    # Also to stderr, so the job log carries it even if nobody opens summary.json. The peak is the
    # number that decides whether a volume can hold the job, and it does not survive in the finished
    # size of anything.
    print(
        f"motor: {report['filesystem']} peak extra use "
        f"{report['peak_extra_bytes_used'] / 1e9:.1f} GB, finished at "
        f"{report['final_extra_bytes_used'] / 1e9:.1f} GB, min free "
        f"{report['min_free_bytes'] / 1e9:.1f} GB over {report['samples']} samples",
        file=sys.stderr,
    )
    return summary


def time_budget_callback(hours: float | None, clock=time.monotonic):
    """``pretrain.max_train_hours`` as a ``TrainerCallback``.

    At the first step at or past ``hours`` of training it asks the Trainer to evaluate and save at that step and
    to stop; ``load_best_model_at_end`` then restores the best checkpoint by eval_loss, as after early stopping.
    ``hit`` records whether it fired. ``hours=None`` never fires.
    """
    import transformers

    class _TimeBudget(transformers.TrainerCallback):
        def __init__(self) -> None:
            self.hours, self.hit, self._start = hours, False, None

        def on_train_begin(self, args, state, control, **kwargs):
            self._start = clock()

        def on_step_end(self, args, state, control, **kwargs):
            if self.hours is None or self.hit or self._start is None:
                return control
            if clock() - self._start >= self.hours * 3600:
                self.hit = True
                _watch.mark(
                    f"time budget of {self.hours:g} h reached at step {state.global_step}: evaluating, saving, stopping"
                )
                control.should_evaluate = True
                control.should_save = True
                control.should_training_stop = True
            return control

    return _TimeBudget()


def run_pretrain(
    *,
    data_dir: Path,
    destination: Path,
    checkpoint_dir: Path,
    settings: PretrainSettings,
    seed: int,
) -> dict[str, Any]:
    """Tutorial step 8, then the step-8 note: publish the best checkpoint as ``motor_model``."""
    import pickle

    import datasets
    import numpy as np
    import torch
    import transformers

    import motor._ora.models.architecture.embedding
    import motor._ora.models.config
    import motor._ora.models.processor
    import motor._ora.models.tokenizer

    apply_runtime_fixes()

    with open(data_dir / ONTOLOGY_FILE, "rb") as handle:
        ontology = pickle.load(handle)
    tokenizer = motor._ora.models.tokenizer.HierarchicalTokenizer.from_pretrained(
        str(data_dir / TOKENIZER_DIR), ontology=ontology
    )
    with open(data_dir / TASK_FILE, "rb") as handle:
        motor_task = pickle.load(handle)

    processor = motor._ora.models.processor.FEMRBatchProcessor(tokenizer, motor_task)
    train_batches = datasets.Dataset.load_from_disk(str(data_dir / TRAIN_BATCHES))
    val_batches = datasets.Dataset.load_from_disk(str(data_dir / VAL_BATCHES))

    # The values in ora/omop_meds_tutorial/conf/model/transformer.yaml, which pretrain.py loads
    # through hydra. Read here rather than composed, so this stage needs no hydra config discovery.
    transformer_config = motor._ora.models.config.FEMRTransformerConfig(
        vocab_size=tokenizer.vocab_size,
        is_hierarchical=isinstance(tokenizer, motor._ora.models.tokenizer.HierarchicalTokenizer),
        n_layers=settings.n_layers,
        hidden_size=settings.hidden_size,
        n_heads=settings.n_heads,
        intermediate_size=settings.intermediate_size,
        attention_width=settings.attention_width,
        use_normed_ages=True,
        use_bias=False,
        hidden_act="swiglu",
    )
    model_config = motor._ora.models.config.FEMRModelConfig.from_task_configs(
        transformer_config, motor_task.get_task_config()
    )
    # loss_type is what selects the head: FEMRModel.create_task_head dispatches on it, not on
    # task_config.task_type, and raises for anything it does not know. Passed explicitly rather than
    # left to pretrain.py's default, so the manifest and the model cannot disagree about it.
    # Seed before the model exists: its random initialisation happens here, and the Trainer only seeds
    # (TrainingArguments.seed) when it is constructed, after this line.
    transformers.set_seed(seed)
    model = motor._ora.models.architecture.embedding.FEMRModel(model_config, loss_type=cfg.LOSS_TYPE)

    class _EarlyStopping(transformers.EarlyStoppingCallback):
        # Verbatim from pretrain.CustomEarlyStoppingCallback: a RELATIVE improvement threshold, not
        # the absolute one HuggingFace's base class applies, with the denominator floored so a
        # best_metric at or near zero cannot divide by zero or flip the comparison's sign.
        def check_metric_value(self, args, state, control, metric_value):
            operator = np.greater if args.greater_is_better else np.less
            if state.best_metric is None or (
                operator(metric_value, state.best_metric)
                and abs(metric_value - state.best_metric) / max(abs(state.best_metric), 1e-12)
                > self.early_stopping_threshold
            ):
                self.early_stopping_patience_counter = 0
            else:
                self.early_stopping_patience_counter += 1

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # pretrain.py's TrainingArguments. Two deliberate departures, both recorded in the deviation
    # report: report_to is [] rather than "wandb" (the same log history is written to the artifact),
    # and lr_scheduler_type is left at HuggingFace's linear default, which is what pretrain.py does
    # -- its "cosine" line is commented out.
    arguments: dict[str, Any] = dict(
        output_dir=str(checkpoint_dir),
        remove_unused_columns=False,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        per_device_eval_batch_size=settings.per_device_eval_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        adam_beta2=settings.adam_beta2,
        max_grad_norm=settings.max_grad_norm,
        warmup_steps=settings.warmup_steps,
        num_train_epochs=settings.num_train_epochs,
        max_steps=settings.max_steps,
        logging_strategy="steps",
        logging_steps=settings.logging_steps,
        eval_strategy=settings.eval_strategy,
        save_strategy=settings.save_strategy,
        save_total_limit=settings.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=settings.bf16,
        seed=seed,
        data_seed=seed,
        report_to=[],
    )
    device_note = apply_device(arguments, settings.device)
    loader_plan = _loader.plan_dataloader(
        settings.dataloader_num_workers, device_note["resolved"], start_method=settings.dataloader_start_method
    )
    arguments["dataloader_num_workers"] = loader_plan["workers"]
    arguments["dataloader_persistent_workers"] = loader_plan["persistent_workers"]
    if loader_plan["workers"] and settings.dataloader_prefetch_factor:
        arguments["dataloader_prefetch_factor"] = settings.dataloader_prefetch_factor
    loader_plan["prefetch_factor"] = (settings.dataloader_prefetch_factor or 2) if loader_plan["workers"] else None

    if settings.eval_steps is not None:
        arguments["eval_steps"] = settings.eval_steps
    if settings.save_steps is not None:
        arguments["save_steps"] = settings.save_steps
    training_args = transformers.TrainingArguments(**arguments)

    # Held rather than constructed inline: after training, its own patience counter is the direct
    # evidence of whether early stopping fired. Inferring that from "did the run end before the
    # epoch budget" is wrong for any step-capped run -- see stop_reason below.
    early_stopping = _EarlyStopping(
        early_stopping_patience=settings.early_stopping_patience,
        early_stopping_threshold=settings.early_stopping_threshold,
    )
    time_budget = time_budget_callback(settings.max_train_hours)

    class _Progress(transformers.TrainerCallback):
        # One job-log line per evaluation (epoch, step, validation loss), and the training loss at most once a
        # minute (step out of the planned total, learning rate, throughput), so a long pretraining shows its pace.
        def __init__(self, every_seconds: float = 60.0):
            self.every_seconds, self._start, self._last = every_seconds, None, None

        def on_train_begin(self, args, state, control, **kwargs):
            self._start = time.monotonic()

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            if "loss" not in logs or self._start is None:
                return
            now = time.monotonic()
            if self._last is not None and now - self._last < self.every_seconds:
                return
            self._last = now
            elapsed = now - self._start
            rate = state.global_step / elapsed if elapsed > 0 else float("nan")
            _watch.mark(
                f"step {state.global_step}/{state.max_steps}, epoch {state.epoch or 0:.2f}, loss {logs['loss']:.6g}, "
                f"learning_rate {logs.get('learning_rate', float('nan')):.3g}, {rate:.2f} steps/s, "
                f"{elapsed / 3600:.2f} h"
            )

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            loss = (metrics or {}).get("eval_loss")
            _watch.mark(f"evaluation at epoch {state.epoch or 0:.2f}, step {state.global_step}, eval_loss {loss}")

    trainer = transformers.Trainer(
        model=model,
        data_collator=_loader.WorkerCollate(processor.collate),
        train_dataset=train_batches,
        eval_dataset=val_batches,
        args=training_args,
        callbacks=[early_stopping, time_budget, _Progress()],
    )
    _watch.mark(
        f"dataloader: {loader_plan['workers']} workers (requested {loader_plan['requested']}, "
        f"{loader_plan['cpus']} CPUs), "
        f"started by {loader_plan['start_method']}, 1 torch and 1 BLAS thread per worker, "
        f"training-process torch threads {loader_plan['main_torch_threads'] or 'default'}"
    )
    _watch.mark(f"training ({len(train_batches)} train batches)")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with _loader.training_processes(loader_plan):
        result = trainer.train()

    model_dir = destination / MODEL_DIR
    trainer.save_model(str(model_dir))
    # compute_features loads the model, the tokenizer dictionary and (through us) the ontology from
    # one directory, so everything it needs is published together rather than left in a scratch dir.
    tokenizer.save_pretrained(str(model_dir))
    shutil.copy2(data_dir / ONTOLOGY_FILE, model_dir / ONTOLOGY_FILE)
    shutil.copy2(data_dir / TASK_FILE, model_dir / TASK_FILE)
    metrics = {key: float(value) for key, value in result.metrics.items() if isinstance(value, (int, float))}
    # The training loop already evaluated on the configured cadence, and on this fork an evaluation
    # pass costs about what a training pass does -- it runs the same dense MOTORTask.cleanup collate.
    # Calling trainer.evaluate() again here would buy one number for the price of a full pass, so the
    # history is read instead.
    history = list(trainer.state.log_history)
    io.write_json(destination / "trainer_state.json", {"log_history": history})
    evaluations = [entry for entry in history if "eval_loss" in entry]
    evaluation = evaluations[-1] if evaluations else {}
    return {
        "runtime": runtime_info(),
        "device": device_note,
        "train_metrics": metrics,
        "eval_metrics": {
            key: float(value) for key, value in evaluation.items() if isinstance(value, (int, float))
        },
        "best_eval_loss": (
            float(trainer.state.best_metric) if trainer.state.best_metric is not None else None
        ),
        "evaluations": len(evaluations),
        "checkpoint_dir": str(checkpoint_dir),
        "steps": int(result.global_step),
        "stopping": stop_reason(
            lr_at_stop=next(
                (
                    float(entry["learning_rate"])
                    for entry in reversed(trainer.state.log_history)
                    if "learning_rate" in entry
                ),
                None,
            ),
            steps_run=int(trainer.state.global_step),
            step_budget=int(trainer.state.max_steps),
            epochs_run=float(trainer.state.epoch or 0.0),
            epoch_budget=float(settings.num_train_epochs),
            max_steps_setting=int(settings.max_steps),
            patience_counter=int(getattr(early_stopping, "early_stopping_patience_counter", 0)),
            patience=int(settings.early_stopping_patience),
            time_budget_hours=settings.max_train_hours,
            time_budget_hit=time_budget.hit,
        ),
        "gpu": gpu_measurements(settings.device),
        "dataloader_num_workers": loader_plan["workers"],
        "dataloader": loader_plan,
        "n_layers": settings.n_layers,
        "vocab_size": int(tokenizer.vocab_size),
        "num_tasks": len(motor_task.pretraining_task_info),
        # The full architecture, and the parameter counts, because a sibling analysis had to ask
        # this session for the width: the manifest carried n_layers, vocab_size and num_tasks and
        # nothing else, so nobody could tell whether two arms' trunks were even the same capacity.
        # Reading it back off ora's transformer.yaml is not a substitute -- the whole point of a
        # settings block is that it can be overridden, and a reader cannot tell from the artifact
        # whether it was.
        "architecture": {
            "n_layers": settings.n_layers,
            "hidden_size": settings.hidden_size,
            "n_heads": settings.n_heads,
            "intermediate_size": settings.intermediate_size,
            "attention_width": settings.attention_width,
            "hidden_act": "swiglu",
            "use_bias": False,
            "use_normed_ages": True,
            "vocab_size": int(tokenizer.vocab_size),
            "num_tasks": len(motor_task.pretraining_task_info),
            "num_time_bins": len(motor_task.time_bins) - 1,
            "final_layer_size": int(motor_task.final_layer_size),
            "parameters": parameter_counts(model),
        },
    }
