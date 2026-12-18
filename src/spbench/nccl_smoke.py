"""NCCL collective check. This is not a throughput or overlap measurement.

Gloo tests of the same payload live in ``spbench.collective_check`` and do not
validate NCCL.
"""

from __future__ import annotations

import sys

from spbench.collective_check import (
    NCCL_PROCESS_GROUP_TIMEOUT_SECONDS,
    repeated_all_to_all_expected,
    tagged_receive_vector,
    tagged_send_vector,
)

__all__ = [
    "NCCL_PROCESS_GROUP_TIMEOUT_SECONDS",
    "expected_allgather",
    "expected_allreduce_sum",
    "main",
    "repeated_all_to_all_expected",
    "tagged_receive_vector",
    "tagged_send_vector",
]


def expected_allreduce_sum(rank_count: int, local_value: float) -> float:
    """Sum when every rank contributes the same scalar. Rank-specific values use another formula."""

    if rank_count < 1:
        raise ValueError("rank_count must be positive")
    return float(rank_count) * float(local_value)


def expected_allgather(rank_count: int, local_value: float) -> list[float]:
    """Gather result when every rank contributes the same scalar."""

    if rank_count < 1:
        raise ValueError("rank_count must be positive")
    return [float(local_value)] * rank_count


def main(argv: list[str] | None = None) -> int:
    from spbench.collective_check import main as collective_main

    return collective_main(["--backend", "nccl", *(argv or [])])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
