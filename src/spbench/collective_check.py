"""Collective payload checks shared by the Gloo test and the NCCL smoke.

A Gloo pass does not validate NCCL. The NCCL entry point is ``spbench.nccl_smoke``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch

NCCL_PROCESS_GROUP_TIMEOUT_SECONDS = 120


def repeated_all_to_all_expected(sent_by_rank: list[float]) -> list[float]:
    """Value received when rank r sends ``sent_by_rank[r]`` to every destination.

    Two ranks sending ``[1, 1]`` and ``[2, 2]`` both receive ``[1, 2]``.
    Comparing the output with the sender's own repeated vector does not prove routing.
    """

    if len(sent_by_rank) < 2:
        raise ValueError("all-to-all needs at least two ranks")
    return [float(value) for value in sent_by_rank]


def tagged_send_vector(rank: int, world: int) -> list[int]:
    """Element ``dest`` is ``1000 * rank + dest``, so the receiver can name the source."""

    _check_rank(rank, world)
    return [1000 * rank + dest for dest in range(world)]


def tagged_receive_vector(rank: int, world: int) -> list[int]:
    """Slot ``source`` at ``rank`` must be the value that ``source`` addressed to ``rank``."""

    _check_rank(rank, world)
    return [1000 * source + rank for source in range(world)]


def exchange_matches(received: list[int], expected: list[int]) -> bool:
    return list(received) == list(expected)


def _check_rank(rank: int, world: int) -> None:
    if world < 2:
        raise ValueError("world must be at least 2")
    if rank < 0 or rank >= world:
        raise ValueError(f"rank {rank} is outside world {world}")


def run_backend(backend: str, report_dir: str | None = None) -> int:
    if backend not in {"gloo", "nccl"}:
        print(json.dumps({"status": "FAIL", "reason": f"unsupported backend {backend}"}))
        return 2
    if backend == "nccl":
        if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
            print(json.dumps({
                "status": "BLOCKED",
                "backend": "nccl",
                "reason": "CUDA or NCCL is not available in this process",
                "nccl_validated": False,
            }))
            return 2
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            print(json.dumps({
                "status": "BLOCKED",
                "backend": "nccl",
                "reason": "start with torchrun so RANK and WORLD_SIZE are set",
                "nccl_validated": False,
            }))
            return 2
        from spbench.distributed_launch import assign_cuda_device, launch_configuration_errors

        visible = torch.cuda.device_count()
        problems = launch_configuration_errors(os.environ, visible)
        if problems:
            print(json.dumps({"status": "BLOCKED", "backend": "nccl", "reason": "; ".join(problems)}))
            return 2
        device_index = assign_cuda_device(os.environ, visible)
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)
        timeout = timedelta(seconds=NCCL_PROCESS_GROUP_TIMEOUT_SECONDS)
    else:
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            print(json.dumps({
                "status": "BLOCKED",
                "backend": "gloo",
                "reason": "start with torchrun so RANK and WORLD_SIZE are set",
                "nccl_validated": False,
            }))
            return 2
        device = torch.device("cpu")
        timeout = timedelta(seconds=60)

    import torch.distributed as dist

    dist.init_process_group(backend=backend, timeout=timeout)
    try:
        report = _run_checks(dist, device, backend)
        _write_reports(report, report_dir or os.environ.get("COLLECTIVE_REPORT_DIR"))
        print("COLLECTIVE_REPORT " + json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "PASS" else 1
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_checks(dist: Any, device: torch.device, backend: str) -> dict[str, Any]:
    rank = dist.get_rank()
    world = dist.get_world_size()
    checks: dict[str, bool] = {}
    dist.barrier()

    local = torch.tensor([float(rank + 1)], device=device)
    reduced = local.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    expected_sum = world * (world + 1) / 2.0
    checks["all_reduce"] = abs(float(reduced.item()) - expected_sum) <= 1e-4

    gathered = [torch.empty(1, device=device) for _ in range(world)]
    dist.all_gather(gathered, local)
    saw = [float(item.item()) for item in gathered]
    checks["all_gather"] = saw == [float(index + 1) for index in range(world)]

    send = torch.tensor(tagged_send_vector(rank, world), dtype=torch.float32, device=device)
    received = torch.empty(world, device=device)
    dist.all_to_all_single(received, send)
    expected = tagged_receive_vector(rank, world)
    got = [int(round(float(value))) for value in received.tolist()]
    injected = os.environ.get("SPBENCH_INJECT_BAD_ALL_TO_ALL") == "1"
    checks["all_to_all"] = False if injected else exchange_matches(got, expected)

    repeated_send = torch.full((world,), float(rank + 1), device=device)
    repeated_received = torch.empty(world, device=device)
    dist.all_to_all_single(repeated_received, repeated_send)
    repeated_got = [int(round(float(value))) for value in repeated_received.tolist()]
    repeated_expected = [index + 1 for index in range(world)]
    checks["all_to_all_repeated"] = repeated_got == repeated_expected

    source = (rank - 1) % world
    target = (rank + 1) % world
    send_tensor = torch.tensor([float(rank)], device=device)
    recv_tensor = torch.empty(1, device=device)
    operations = [
        dist.P2POp(dist.isend, send_tensor, target),
        dist.P2POp(dist.irecv, recv_tensor, source),
    ]
    for request in dist.batch_isend_irecv(operations):
        request.wait()
    checks["ring_p2p"] = abs(float(recv_tensor.item()) - float(source)) <= 1e-4

    local_failed = torch.tensor([0 if all(checks.values()) else 1], device=device, dtype=torch.int32)
    failed_by_rank = [torch.empty(1, device=device, dtype=torch.int32) for _ in range(world)]
    dist.all_gather(failed_by_rank, local_failed)
    failures = [int(item.item()) for item in failed_by_rank]
    status = "PASS" if sum(failures) == 0 else "FAIL"
    return {
        "backend": backend,
        "nccl_validated": backend == "nccl" and status == "PASS",
        "rank": rank,
        "world": world,
        "status": status,
        "checks": checks,
        "received_all_to_all": got,
        "expected_all_to_all": expected,
        "rank_failures": failures,
        "note": "Gloo execution does not validate NCCL." if backend == "gloo" else "NCCL process group.",
    }


def _write_reports(report: dict[str, Any], report_dir: str | None) -> None:
    if not report_dir:
        return
    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rank_path = destination / f"{report['backend']}-rank{report['rank']}.json"
    rank_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["rank"] == 0:
        overall = {
            "backend": report["backend"],
            "nccl_validated": report["nccl_validated"],
            "world": report["world"],
            "status": report["status"],
            "rank_failures": report["rank_failures"],
            "note": report["note"],
        }
        (destination / f"{report['backend']}-overall.json").write_text(
            json.dumps(overall, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the shared collective payload checks.")
    parser.add_argument("--backend", choices=["gloo", "nccl"], required=True)
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args(argv)
    return run_backend(args.backend, args.report_dir)


if __name__ == "__main__":
    sys.exit(main())
