"""DeepSpeed comm attachment without creating a second process group."""

import pytest

from spbench.deepspeed_comm import attach_existing_torch_group
from spbench.errors import UnavailableBackend
from spbench.ring_support import ring_attention_environment


class _Group:
    WORLD = object()


class _TorchDist:
    def __init__(self, initialized=True, rank=1, world=2):
        self.initialized = initialized
        self.rank = rank
        self.world = world
        self.group = _Group()
        self.init_calls = 0
        self.destroy_calls = 0

    def is_initialized(self):
        return self.initialized

    def get_backend(self):
        return "nccl"

    def get_rank(self, group=None):
        return self.rank

    def get_world_size(self, group=None):
        return self.world

    def init_process_group(self, *args, **kwargs):
        self.init_calls += 1

    def destroy_process_group(self, *args, **kwargs):
        self.destroy_calls += 1


class _Comm:
    def __init__(self, initialized=False, fail_init=False, stay_uninitialized=False, rank=1, world=2):
        self.initialized = initialized
        self.fail_init = fail_init
        self.stay_uninitialized = stay_uninitialized
        self.rank = rank
        self.world = world
        self.init_calls = 0
        self.backend = None

    def is_initialized(self):
        return self.initialized

    def init_distributed(self, dist_backend=None):
        self.init_calls += 1
        self.backend = dist_backend
        if self.fail_init:
            raise AssertionError("DeepSpeed backend not set, please initialize it using init_process_group()")
        if not self.stay_uninitialized:
            self.initialized = True

    def get_rank(self, group=None):
        if not self.initialized:
            raise AssertionError("DeepSpeed backend not set, please initialize it using init_process_group()")
        return self.rank

    def get_world_size(self, group=None):
        if not self.initialized:
            raise AssertionError("DeepSpeed backend not set, please initialize it using init_process_group()")
        return self.world


def test_attach_uses_existing_group_once():
    torch_dist = _TorchDist()
    comm = _Comm()
    first = attach_existing_torch_group(
        comm, torch_dist, local_rank=1, current_device=1, process_group=torch_dist.group.WORLD,
    )
    second = attach_existing_torch_group(
        comm, torch_dist, local_rank=1, current_device=1, process_group=torch_dist.group.WORLD,
    )
    assert first["created"] is True
    assert first["duplicate_torch_init"] is False
    assert first["rank"] == 1 and first["world"] == 2 and first["backend"] == "nccl"
    assert second["created"] is False
    assert comm.init_calls == 1
    assert comm.backend == "nccl"
    assert torch_dist.init_calls == 0
    assert torch_dist.destroy_calls == 0


def test_attach_refuses_to_create_a_torch_group():
    torch_dist = _TorchDist(initialized=False)
    comm = _Comm()
    with pytest.raises(UnavailableBackend, match="already created"):
        attach_existing_torch_group(comm, torch_dist, local_rank=0, current_device=0)
    assert comm.init_calls == 0
    assert torch_dist.init_calls == 0


def test_attach_reports_the_deepspeed_initialization_error():
    torch_dist = _TorchDist()
    comm = _Comm(fail_init=True)
    with pytest.raises(UnavailableBackend, match="init_process_group"):
        attach_existing_torch_group(comm, torch_dist, local_rank=0, current_device=0)
    assert torch_dist.init_calls == 0


def test_attach_rejects_a_backend_that_stays_uninitialized():
    torch_dist = _TorchDist()
    comm = _Comm(stay_uninitialized=True)
    with pytest.raises(UnavailableBackend, match="without attaching"):
        attach_existing_torch_group(comm, torch_dist, local_rank=0, current_device=0)


def test_attach_rejects_a_rank_or_device_mismatch():
    torch_dist = _TorchDist(rank=0, world=2)
    comm = _Comm(rank=1, world=2)
    with pytest.raises(UnavailableBackend, match="does not match"):
        attach_existing_torch_group(comm, torch_dist, local_rank=0, current_device=0)
    with pytest.raises(UnavailableBackend, match="LOCAL_RANK"):
        attach_existing_torch_group(_Comm(), _TorchDist(), local_rank=0, current_device=1)


def test_benchmark_and_correctness_share_the_ulysses_builder():
    from pathlib import Path

    benchmark = Path("src/spbench/benchmark.py").read_text(encoding="utf-8")
    correctness = Path("src/spbench/cuda_correctness.py").read_text(encoding="utf-8")
    assert 'ADAPTERS["ulysses"].build' in benchmark
    assert "DistributedAttention(" not in benchmark
    assert "_prepared_forward" in correctness


def test_gpu_uuid_objects_become_json_strings():
    from spbench.schema import json_scalar

    class _CUuuid:
        def __str__(self):
            return "GPU-6544d014"

    assert json_scalar(_CUuuid()) == "GPU-6544d014"
    assert json_scalar("already") == "already"
    assert json_scalar(None) is None


def test_ring_attention_stays_blocked_on_t4_without_substitution():
    report = ring_attention_environment(7, 5, "3.13.16", "no matching distribution found for flash-attn")
    assert report["status"] == "BLOCKED"
    assert report["replaced"] is False
    assert report["package"] == "ring-flash-attn==0.1.8"
    assert any("8.0" in reason for reason in report["reasons"])
    assert any("no installable" in reason for reason in report["reasons"])
