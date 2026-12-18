"""Attach DeepSpeed 0.20.3's comm wrapper to an existing torch process group.

``DistributedAttention`` calls ``deepspeed.comm.get_world_size`` even when a
sequence group is passed. In v0.20.3 that function asserts that the global
comm backend exists. ``deepspeed.comm.init_distributed`` after
``torch.distributed`` is already initialized builds that wrapper and returns
without calling ``torch.distributed.init_process_group`` again.
"""

from __future__ import annotations

import os
from typing import Any

from spbench.errors import UnavailableBackend


def attach_existing_torch_group(
    comm: Any,
    torch_dist: Any,
    *,
    local_rank: int | None,
    current_device: int | None,
    process_group: Any = None,
) -> dict[str, Any]:
    """Bind DeepSpeed comm to the group torchrun already created.

    This function does not call ``torch.distributed.init_process_group`` and
    does not destroy a group. A second call is a no-op when DeepSpeed is
    already attached.
    """

    if not torch_dist.is_initialized():
        raise UnavailableBackend(
            "DeepSpeed Ulysses needs the process group torchrun already created. "
            "Refusing to call torch.distributed.init_process_group."
        )
    backend = str(torch_dist.get_backend())
    rank = int(torch_dist.get_rank())
    world = int(torch_dist.get_world_size())
    if world < 2:
        raise UnavailableBackend(f"DeepSpeed Ulysses needs at least 2 ranks, found {world}.")
    if rank < 0 or rank >= world:
        raise UnavailableBackend(f"torch rank {rank} is outside world {world}.")
    if local_rank is not None and current_device is not None and int(current_device) != int(local_rank):
        raise UnavailableBackend(
            f"CUDA device {current_device} does not match LOCAL_RANK {local_rank}."
        )
    created = False
    if not comm.is_initialized():
        try:
            comm.init_distributed(dist_backend=backend)
        except Exception as exc:
            raise UnavailableBackend(
                "deepspeed.comm.init_distributed failed while attaching to the existing "
                f"{backend} process group ({type(exc).__name__}: {exc})."
            ) from exc
        created = True
    if not comm.is_initialized():
        raise UnavailableBackend(
            "deepspeed.comm.init_distributed returned without attaching to the existing process group."
        )
    group = process_group if process_group is not None else torch_dist.group.WORLD
    try:
        attached_rank = int(comm.get_rank())
        attached_world = int(comm.get_world_size())
        group_rank = int(comm.get_rank(group))
        group_world = int(comm.get_world_size(group))
    except Exception as exc:
        raise UnavailableBackend(
            "DeepSpeed comm cannot see the existing process group "
            f"({type(exc).__name__}: {exc})."
        ) from exc
    torch_group_rank = int(torch_dist.get_rank(group))
    torch_group_world = int(torch_dist.get_world_size(group))
    if (
        attached_rank != rank
        or attached_world != world
        or group_rank != torch_group_rank
        or group_world != torch_group_world
    ):
        raise UnavailableBackend(
            "DeepSpeed rank membership does not match the existing torch process group: "
            f"deepspeed {attached_rank}/{attached_world}, group {group_rank}/{group_world}, "
            f"torch {rank}/{world} and {torch_group_rank}/{torch_group_world}."
        )
    return {
        "backend": backend,
        "rank": rank,
        "world": world,
        "local_rank": local_rank,
        "cuda_device": current_device,
        "created": created,
        "duplicate_torch_init": False,
    }


def ensure_deepspeed_comm(process_group: Any = None) -> dict[str, Any]:
    """Import DeepSpeed's comm module and attach it to the live torch group."""

    import torch
    import torch.distributed as dist

    try:
        import deepspeed.comm as comm
    except Exception as exc:
        raise UnavailableBackend(
            f"deepspeed.comm is not importable ({type(exc).__name__}: {exc})."
        ) from exc
    raw_local = os.environ.get("LOCAL_RANK")
    local_rank = int(raw_local) if raw_local not in (None, "") else None
    current = torch.cuda.current_device() if torch.cuda.is_available() and local_rank is not None else None
    return attach_existing_torch_group(
        comm,
        dist,
        local_rank=local_rank,
        current_device=current,
        process_group=process_group,
    )
