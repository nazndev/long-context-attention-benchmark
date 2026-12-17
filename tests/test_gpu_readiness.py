"""CPU checks for the GPU launch path. CUDA execution is not claimed here."""

import os

import torch

from spbench.correctness import cuda_adapter_status, finite_tensor, max_abs_error, relative_l2
from spbench.distributed_launch import assign_cuda_device, launch_configuration_errors
from spbench.nccl_smoke import expected_allgather, expected_allreduce_sum
from spbench.revision import running_commit_contains


def test_local_rank_selects_the_matching_visible_gpu():
    environ = {"LOCAL_RANK": "1", "RANK": "3", "LOCAL_WORLD_SIZE": "2", "WORLD_SIZE": "4"}
    assert launch_configuration_errors(environ, visible_gpus=2) == []
    assert assign_cuda_device(environ, 2) == 1


def test_local_world_larger_than_visible_gpus_is_rejected():
    errors = launch_configuration_errors(
        {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "4", "WORLD_SIZE": "4", "RANK": "0"},
        visible_gpus=2,
    )
    assert any("exceeds" in item for item in errors)


def test_rank_without_local_rank_wraps_across_visible_gpus():
    assert assign_cuda_device({"RANK": "3"}, visible_gpus=2) == 1


def test_nccl_expected_values_match_the_collective_contract():
    assert expected_allreduce_sum(2, 1.0) == 2.0
    assert expected_allgather(2, 1.0) == [1.0, 1.0]


def test_tensor_errors_reject_non_finite_values():
    expected = torch.tensor([1.0, 2.0])
    actual = torch.tensor([1.0, 2.5])
    assert max_abs_error(actual, expected) == 0.5
    assert relative_l2(actual, expected) > 0
    assert finite_tensor(expected)
    assert not finite_tensor(torch.tensor([float("nan")]))


def test_cuda_adapter_status_is_blocked_without_cuda():
    report = cuda_adapter_status()
    if torch.cuda.is_available():
        assert report["status"] == "NOT_RUN"
    else:
        assert report["status"] == "BLOCKED"
        assert "CUDA" in report["reason"]


def test_current_checkout_contains_the_reviewed_commit():
    if os.environ.get("SPBENCH_SKIP_GIT") == "1":
        return
    assert running_commit_contains("20f8b9ec4691a5b2517857411048d3c522388887")
