"""Why Ring Attention is or is not runnable in an observed environment.

This does not install flash-attn and does not substitute another attention
implementation.
"""

from __future__ import annotations

from typing import Any


def ring_attention_environment(major: int, minor: int, python_version: str, dry_run: str | None = None) -> dict[str, Any]:
    """Record the Ring Attention blocker from the observed GPU and interpreter.

    ring-flash-attn 0.1.8 is a pure-Python package. Its kernels come from
    FlashAttention, which this project has audited as compute capability 8.0
    or newer. A dry-run log is stored and is not treated as an installation.
    """

    reasons: list[str] = []
    if major < 8:
        reasons.append(
            f"Compute capability {major}.{minor} is below 8.0. "
            "ring-flash-attn 0.1.8 calls FlashAttention CUDA kernels, which are not available here."
        )
    text = dry_run or ""
    lowered = text.lower()
    if "no matching distribution" in lowered or "could not find a version" in lowered:
        reasons.append("pip dry-run found no installable FlashAttention build for this interpreter.")
    return {
        "status": "BLOCKED" if reasons else "NOT_RUN",
        "package": "ring-flash-attn==0.1.8",
        "replaced": False,
        "python": python_version,
        "compute_capability": f"{major}.{minor}",
        "reasons": reasons,
        "dry_run_excerpt": text[:4000],
    }
