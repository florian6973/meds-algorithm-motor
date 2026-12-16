"""How many processes build pretraining batches, and how many threads each one runs.

``FEMRBatchProcessor.collate`` turns a stored batch into tensors, including MOTOR's dense time-to-event labels
(``MOTORTask.cleanup``). With ``dataloader_num_workers=0`` it runs in the training process between optimizer steps,
and on MIMIC-IV the GPU sat idle most of the time waiting for it. ORA's ``pretrain.py`` hardcodes 40 workers; the
right number is the allocation's, so ``auto`` reads it.

Oversubscription is avoided explicitly: every worker runs one torch and one BLAS/OpenMP thread, and the training
process keeps the CPUs left over (at least one). Without this, each of N workers would start a thread pool the size
of the node, and N + 1 pools would compete for the same cores.

Workers start with ``forkserver`` by default (``pretrain.dataloader_start_method``): by the time training starts
this process runs polars' pool, the artifact memory sampler and torch's threads, and a forked child inherits locks
no thread of it holds (``motor._backend.apply_runtime_fixes``). ORA forks, the Linux default; ``fork`` stays
available. Under forkserver or spawn each worker unpickles the processor and the memory-mapped batches once
(the workers are persistent).

Torch imports stay inside functions (see ``motor._backend``'s docstring).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator

_WORKER_LIMITED = False


def available_cpus() -> int:
    """CPUs this process may run on: the affinity mask (what a SLURM allocation sets), else the node's count."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def plan_dataloader(
    requested: int | str, device: str, *, cpus: int | None = None, start_method: str = "forkserver"
) -> dict[str, Any]:
    """Resolve ``dataloader_num_workers`` for a run on ``device`` (already resolved: ``cpu`` or ``cuda[:n]``).

    ``auto`` is 0 on a CPU run, whose training step needs the CPUs itself, and otherwise every CPU but one, which
    stays with the training process that drives the GPU.
    """
    cpus = available_cpus() if cpus is None else int(cpus)
    if requested == "auto":
        workers = 0 if device == "cpu" else max(0, cpus - 1)
    else:
        workers = int(requested)
    return {
        "requested": requested,
        "cpus": cpus,
        "workers": workers,
        "worker_torch_threads": 1 if workers else None,
        "worker_blas_threads": 1 if workers else None,
        # None: the training process keeps torch's default, as before workers existed.
        "main_torch_threads": max(1, cpus - workers) if workers else None,
        "persistent_workers": bool(workers),
        "start_method": start_method if workers else None,
    }


def limit_worker_threads() -> bool:
    """In a DataLoader worker, run one torch and one BLAS/OpenMP thread (once per process). Returns whether it did."""
    global _WORKER_LIMITED
    import torch
    import torch.utils.data

    if _WORKER_LIMITED or torch.utils.data.get_worker_info() is None:
        return False
    # torch's worker loop already sets this; stated here so the contract does not rest on a library detail.
    torch.set_num_threads(1)
    try:
        import threadpoolctl
    except ImportError:  # a scikit-learn dependency, so present in practice
        pass
    else:
        threadpoolctl.threadpool_limits(1)
    _WORKER_LIMITED = True
    return True


class WorkerCollate:
    """Picklable collate: limits the threads of the worker it first runs in, then calls ``collate``."""

    def __init__(self, collate: Callable[[Any], Any]):
        self.collate = collate

    def __call__(self, batches):
        limit_worker_threads()
        return self.collate(batches)


@contextmanager
def training_processes(plan: dict[str, Any]) -> Iterator[None]:
    """For the training loop: the training process's torch threads and the workers' start method, then restore.

    The Trainer gives its DataLoaders no ``multiprocessing_context``, so they use the default start method, which is
    set here and only for the duration of the loop.
    """
    import multiprocessing

    import torch

    threads, method = torch.get_num_threads(), multiprocessing.get_start_method(allow_none=True)
    if plan["main_torch_threads"]:
        torch.set_num_threads(plan["main_torch_threads"])
    if plan["start_method"]:
        multiprocessing.set_start_method(plan["start_method"], force=True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        if plan["start_method"]:
            multiprocessing.set_start_method(method, force=True)
