"""``pretrain.dataloader_num_workers``: batches are built in worker processes, without oversubscribing the CPUs.

With no workers, ``FEMRBatchProcessor.collate`` (the dense MOTOR task cleanup) runs in the training process between
steps and the GPU waits for it. ``auto`` gives the collate every CPU of the allocation but one; each worker runs one
torch and one BLAS thread, and the training process keeps the CPUs left over.
"""

from __future__ import annotations

import multiprocessing
import os

import pytest

from motor._loader import WorkerCollate, available_cpus, plan_dataloader
from motor.config import MOTORConfig, PretrainSettings


@pytest.mark.parametrize(
    ("requested", "device", "cpus", "workers", "main_threads"),
    [
        ("auto", "cuda:0", 8, 7, 1),
        ("auto", "cuda:0", 1, 0, None),
        ("auto", "cpu", 8, 0, None),
        (3, "cuda:0", 8, 3, 5),
        (3, "cpu", 8, 3, 5),
        (0, "cuda:0", 8, 0, None),
        (12, "cuda:0", 8, 12, 1),
    ],
)
def test_plan(requested, device, cpus, workers, main_threads):
    plan = plan_dataloader(requested, device, cpus=cpus)
    assert plan["workers"] == workers
    assert plan["main_torch_threads"] == main_threads
    assert plan["requested"] == requested
    assert plan["cpus"] == cpus
    assert plan["worker_torch_threads"] == (1 if workers else None)
    assert plan["worker_blas_threads"] == (1 if workers else None)
    assert plan["persistent_workers"] is bool(workers)
    assert plan["start_method"] == ("forkserver" if workers else None)


def test_available_cpus_follows_the_affinity_mask(monkeypatch):
    # sched_getaffinity is what a SLURM cgroup restricts; os.cpu_count() reports the whole node.
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 3, 5}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert available_cpus() == 3


def test_available_cpus_falls_back_to_cpu_count(monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert available_cpus() == 6


def test_settings_accept_auto_or_a_count():
    assert PretrainSettings().dataloader_num_workers == "auto"
    assert PretrainSettings(dataloader_num_workers=4).dataloader_num_workers == 4
    for bad in ("four", -1):
        with pytest.raises((TypeError, ValueError)):
            MOTORConfig.from_dict({"pretrain": {"dataloader_num_workers": bad}})
    with pytest.raises(ValueError):
        MOTORConfig.from_dict({"pretrain": {"dataloader_prefetch_factor": 0}})
    with pytest.raises(ValueError):
        MOTORConfig.from_dict({"pretrain": {"dataloader_start_method": "threads"}})
    for value in ("auto", 5):
        config = MOTORConfig.from_dict({"pretrain": {"dataloader_num_workers": value}})
        assert config.pretrain.dataloader_num_workers == value
        assert MOTORConfig.from_dict(config.to_dict()).pretrain.dataloader_num_workers == value


def _threads(batch):
    import threadpoolctl
    import torch

    blas = [pool["num_threads"] for pool in threadpoolctl.threadpool_info()]
    return [(torch.get_num_threads(), max(blas, default=1), os.getpid())]


@pytest.mark.parametrize("start_method", ["fork", "spawn", "forkserver"])
def test_workers_run_one_torch_and_one_blas_thread(start_method):
    import torch.utils.data

    loader = torch.utils.data.DataLoader(
        list(range(8)),
        batch_size=1,
        num_workers=2,
        collate_fn=WorkerCollate(_threads),
        multiprocessing_context=multiprocessing.get_context(start_method),
    )
    seen = [item for batch in loader for item in batch]
    assert len({pid for _, _, pid in seen}) == 2, "both workers ran"
    assert all(pid != os.getpid() for _, _, pid in seen)
    assert {(torch_threads, blas) for torch_threads, blas, _ in seen} == {(1, 1)}


def test_the_collate_is_unchanged_in_the_training_process():
    import torch

    before = torch.get_num_threads()
    assert WorkerCollate(lambda batch: ["built", *batch])([1]) == ["built", 1]
    assert torch.get_num_threads() == before, "no limit outside a worker"


def test_training_processes_restores_threads_and_start_method():
    import multiprocessing

    import torch

    from motor._loader import training_processes

    threads, method = torch.get_num_threads(), multiprocessing.get_start_method(allow_none=True)
    plan = plan_dataloader(2, "cuda:0", cpus=3, start_method="spawn")
    with training_processes(plan):
        assert torch.get_num_threads() == 1
        assert multiprocessing.get_start_method() == "spawn"
    assert torch.get_num_threads() == threads
    assert multiprocessing.get_start_method(allow_none=True) == method
