"""NCCL collective check. This is not a throughput or overlap measurement."""

from __future__ import annotations

import os
import sys

import torch


def expected_allreduce_sum(rank_count: int, local_value: float) -> float:
    if rank_count < 1:
        raise ValueError("rank_count must be positive")
    return float(rank_count) * float(local_value)


def expected_allgather(rank_count: int, local_value: float) -> list[float]:
    if rank_count < 1:
        raise ValueError("rank_count must be positive")
    return [float(local_value)] * rank_count


def main() -> int:
    if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        print("NCCL smoke status=BLOCKED reason=CUDA or NCCL is not available in this process")
        return 2
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        print("NCCL smoke status=BLOCKED reason=start with torchrun so RANK and WORLD_SIZE are set")
        return 2
    from spbench.distributed_launch import assign_cuda_device, launch_configuration_errors

    visible = torch.cuda.device_count()
    problems = launch_configuration_errors(os.environ, visible)
    if problems:
        print("NCCL smoke status=BLOCKED reason=" + "; ".join(problems))
        return 2
    device_index = assign_cuda_device(os.environ, visible)
    torch.cuda.set_device(device_index)
    import torch.distributed as dist

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", device_index)
    try:
        dist.barrier()
        local = torch.tensor([float(rank + 1)], device=device)
        reduced = local.clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        # Each rank contributes (rank + 1). The sum is world*(world+1)/2.
        expected_sum = world * (world + 1) / 2.0
        if abs(float(reduced.item()) - expected_sum) > 1e-4:
            print(f"NCCL smoke status=FAIL rank={rank} check=all_reduce got={float(reduced.item())}")
            return 1
        gathered = [torch.empty(1, device=device) for _ in range(world)]
        dist.all_gather(gathered, local)
        saw = [float(item.item()) for item in gathered]
        if saw != [float(index + 1) for index in range(world)]:
            print(f"NCCL smoke status=FAIL rank={rank} check=all_gather got={saw}")
            return 1
        destination = torch.empty(world, device=device)
        dist.all_to_all_single(destination, local.repeat(world))
        if not torch.allclose(destination, local.repeat(world)):
            print(f"NCCL smoke status=FAIL rank={rank} check=all_to_all")
            return 1
        source = (rank - 1) % world
        target = (rank + 1) % world
        send_tensor = torch.tensor([float(rank)], device=device)
        recv_tensor = torch.empty(1, device=device)
        ops = [
            dist.P2POp(dist.isend, send_tensor, target),
            dist.P2POp(dist.irecv, recv_tensor, source),
        ]
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        if abs(float(recv_tensor.item()) - float(source)) > 1e-4:
            print(f"NCCL smoke status=FAIL rank={rank} check=ring_p2p got={float(recv_tensor.item())}")
            return 1
        dist.barrier()
        print(
            f"NCCL smoke status=PASS rank={rank} world={world} device={device_index} "
            f"all_reduce={float(reduced.item())} expected_sum_hint={expected_sum}"
        )
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
