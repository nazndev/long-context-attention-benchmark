"""Rank and GPU assignment checks used before NCCL starts."""

from __future__ import annotations

import os
from collections.abc import Mapping


def _optional_int(environ: Mapping[str, str], name: str) -> tuple[int | None, str | None]:
    raw = environ.get(name)
    if raw is None or raw == "":
        return None, None
    try:
        return int(raw), None
    except ValueError:
        return None, f"{name}={raw!r} is not an integer"


def launch_configuration_errors(environ: Mapping[str, str], visible_gpus: int) -> list[str]:
    """Return reasons this process must not start NCCL. An empty list is not a measurement."""

    errors: list[str] = []
    world, world_error = _optional_int(environ, "WORLD_SIZE")
    rank, rank_error = _optional_int(environ, "RANK")
    local_world, local_world_error = _optional_int(environ, "LOCAL_WORLD_SIZE")
    local_rank, local_rank_error = _optional_int(environ, "LOCAL_RANK")
    node_rank, node_rank_error = _optional_int(environ, "NODE_RANK")
    for item in (world_error, rank_error, local_world_error, local_rank_error, node_rank_error):
        if item:
            errors.append(item)
    if visible_gpus < 1:
        errors.append("no CUDA device is visible to this process")
    if world is not None and world < 1:
        errors.append(f"WORLD_SIZE {world} is not positive")
    if rank is not None and rank < 0:
        errors.append(f"RANK {rank} is negative")
    if world is not None and rank is not None and rank >= world:
        errors.append(f"RANK {rank} is outside WORLD_SIZE {world}")
    if local_world is not None and local_world < 1:
        errors.append(f"LOCAL_WORLD_SIZE {local_world} is not positive")
    if local_rank is not None and local_rank < 0:
        errors.append(f"LOCAL_RANK {local_rank} is negative")
    if local_world is not None and local_rank is not None and local_rank >= local_world:
        errors.append(f"LOCAL_RANK {local_rank} is outside LOCAL_WORLD_SIZE {local_world}")
    if node_rank is not None and node_rank < 0:
        errors.append(f"NODE_RANK {node_rank} is negative")
    if local_world is not None and visible_gpus >= 1 and local_world > visible_gpus:
        errors.append(
            f"LOCAL_WORLD_SIZE {local_world} exceeds {visible_gpus} visible GPUs"
        )
    if local_rank is not None and visible_gpus >= 1 and local_rank >= visible_gpus:
        errors.append(f"LOCAL_RANK {local_rank} exceeds {visible_gpus} visible GPUs")
    return errors


def assign_cuda_device(environ: Mapping[str, str], visible_gpus: int) -> int:
    """Choose the CUDA device for this process. LOCAL_RANK wins when torchrun set it."""

    if visible_gpus < 1:
        raise ValueError("no CUDA device is visible")
    local_rank, local_rank_error = _optional_int(environ, "LOCAL_RANK")
    if local_rank_error:
        raise ValueError(local_rank_error)
    if local_rank is not None:
        if local_rank < 0 or local_rank >= visible_gpus:
            raise ValueError(f"LOCAL_RANK {local_rank} is outside 0..{visible_gpus - 1}")
        return local_rank
    rank, rank_error = _optional_int(environ, "RANK")
    if rank_error:
        raise ValueError(rank_error)
    if rank is None:
        rank = 0
    if rank < 0:
        raise ValueError(f"RANK {rank} is negative")
    return rank % visible_gpus
