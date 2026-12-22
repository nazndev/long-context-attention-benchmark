"""Distributed CUDA correctness. CPU execution of this module is BLOCKED, not a pass.

The comparison uses the same prepared adapters as ``spbench.benchmark`` and an
independent dense FP32 causal reference. A successful report is what authorizes
a research timing run.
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

from spbench.cases import validate_case
from spbench.config import load_config
from spbench.correctness import (
    assemble_bshd,
    causal_reference_ignores_future_keys,
    compare_tensors,
    finite_tensor,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare one distributed attention case with dense FP32 attention.")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--method", required=True, choices=["ring", "distflashattn", "ulysses", "usp"])
    parser.add_argument("--variant", default=None)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--phase", default="forward_backward", choices=["forward", "forward_backward"])
    parser.add_argument("--ulysses-degree", type=int, default=None)
    parser.add_argument("--ring-degree", type=int, default=None)
    parser.add_argument("--placement", default="ulysses_low")
    parser.add_argument("--report", default=None)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        report = {
            "status": "BLOCKED",
            "cuda_execution": "BLOCKED",
            "method": args.method,
            "reason": "CUDA is not available. This process did not run an upstream attention kernel.",
        }
        _emit(report, args.report)
        return 2
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        report = {
            "status": "BLOCKED",
            "cuda_execution": "NOT_RUN",
            "method": args.method,
            "reason": "Start this check with torchrun so every rank participates.",
        }
        _emit(report, args.report)
        return 2
    return _run(args)


def _emit(report: dict[str, Any], path: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if path and (not torch.distributed.is_available() or not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text + "\n", encoding="utf-8")


def _run(args: argparse.Namespace) -> int:
    import torch.distributed as dist

    from spbench.adapters import ADAPTERS
    from spbench.attention_math import reference_attention_for_length
    from spbench.benchmark import _positions_for, _prepared_forward, case_from_args
    from spbench.distributed_launch import assign_cuda_device, launch_configuration_errors
    from spbench.errors import UnavailableBackend
    from spbench.inputs import generate_bshd

    config = load_config(args.config)
    case = case_from_args(args, config)
    reasons = validate_case(case)
    if reasons:
        _emit({"status": "FAIL", "method": case.method, "reason": "; ".join(reasons)}, args.report)
        return 2
    availability = ADAPTERS[case.method].availability()
    if not availability.ready:
        _emit({
            "status": "BLOCKED",
            "cuda_execution": "NOT_RUN",
            "method": case.method,
            "reason": availability.reason,
        }, args.report)
        return 2
    visible = torch.cuda.device_count()
    problems = launch_configuration_errors(os.environ, visible)
    if problems:
        _emit({"status": "BLOCKED", "reason": "; ".join(problems)}, args.report)
        return 2
    device_index = assign_cuda_device(os.environ, visible)
    torch.cuda.set_device(device_index)
    rank = int(os.environ.get("RANK", "0"))
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=args.timeout_seconds))
    rank = dist.get_rank()
    try:
        device = torch.device("cuda", device_index)
        props = torch.cuda.get_device_properties(device)
        from spbench.hardware import native_bf16_capable

        if case.dtype == "bf16" and (
            not native_bf16_capable(props.major, props.minor) or not torch.cuda.is_bf16_supported()
        ):
            raise UnavailableBackend(
                "This correctness case is bf16, but this GPU does not support it. Use a separate fp16 configuration."
            )
        dtype = torch.bfloat16 if case.dtype == "bf16" else torch.float16
        tolerance = float(config["tolerance_initial"]["atol"])
        seed = int(config["seed"])
        positions_by_rank = [_positions_for(case, index) for index in range(case.world_size)]
        positions = positions_by_rank[rank]
        query = generate_bshd(positions, case.batch_size, case.heads, case.head_dim, seed, "q").to(device=device, dtype=dtype)
        key = generate_bshd(positions, case.batch_size, case.heads, case.head_dim, seed, "k").to(device=device, dtype=dtype)
        value = generate_bshd(positions, case.batch_size, case.heads, case.head_dim, seed, "v").to(device=device, dtype=dtype)
        incoming = generate_bshd(positions, case.batch_size, case.heads, case.head_dim, seed, "do").to(device=device, dtype=dtype)
        query.requires_grad_(True)
        key.requires_grad_(True)
        value.requires_grad_(True)
        forward = _prepared_forward(case, dist.group.WORLD)
        output = forward(query, key, value)
        if output.shape != query.shape or not finite_tensor(output):
            raise UnavailableBackend(f"distributed output shape or values are invalid: {tuple(output.shape)}")
        (output * incoming).sum().backward()
        for name, tensor in (("dQ", query.grad), ("dK", key.grad), ("dV", value.grad)):
            if tensor is None or tensor.shape != query.shape or not finite_tensor(tensor):
                raise UnavailableBackend(f"{name} is missing, mis-shaped, or non-finite")
        gathered_output = _gather(dist, output.detach())
        gathered_dq = _gather(dist, query.grad.detach())
        gathered_dk = _gather(dist, key.grad.detach())
        gathered_dv = _gather(dist, value.grad.detach())
        probed_key = key.detach().clone()
        last = case.global_sequence_length - 1
        if last in positions:
            slot = positions.index(last)
            probed_key[:, slot] = probed_key[:, slot] + 10
        with torch.no_grad():
            probed = forward(query.detach(), probed_key, value.detach())
        gathered_probed = _gather(dist, probed)
        parameter = torch.nn.Parameter(query.detach().float().reshape(-1)[:8].clone())
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        parameter.grad = query.grad.detach().float().reshape(-1)[:8].clone()
        before = parameter.detach().clone()
        optimizer.step()
        optimizer_changed = not torch.equal(before, parameter.detach())

        report: dict[str, Any]
        if rank == 0:
            full = list(range(case.global_sequence_length))
            reference_q = generate_bshd(full, case.batch_size, case.heads, case.head_dim, seed, "q").requires_grad_(True)
            reference_k = generate_bshd(full, case.batch_size, case.heads, case.head_dim, seed, "k").requires_grad_(True)
            reference_v = generate_bshd(full, case.batch_size, case.heads, case.head_dim, seed, "v").requires_grad_(True)
            reference_do = generate_bshd(full, case.batch_size, case.heads, case.head_dim, seed, "do")
            reference_out = reference_attention_for_length(reference_q, reference_k, reference_v, causal=True)
            (reference_out * reference_do).sum().backward()
            assembled_out = assemble_bshd([item.float().cpu() for item in gathered_output], positions_by_rank, case.global_sequence_length)
            assembled_dq = assemble_bshd([item.float().cpu() for item in gathered_dq], positions_by_rank, case.global_sequence_length)
            assembled_dk = assemble_bshd([item.float().cpu() for item in gathered_dk], positions_by_rank, case.global_sequence_length)
            assembled_dv = assemble_bshd([item.float().cpu() for item in gathered_dv], positions_by_rank, case.global_sequence_length)
            output_error = compare_tensors(assembled_out, reference_out.detach(), tolerance)
            dq_error = compare_tensors(assembled_dq, reference_q.grad.detach(), tolerance)
            dk_error = compare_tensors(assembled_dk, reference_k.grad.detach(), tolerance)
            dv_error = compare_tensors(assembled_dv, reference_v.grad.detach(), tolerance)
            assembled_probe = assemble_bshd([item.float().cpu() for item in gathered_probed], positions_by_rank, case.global_sequence_length)
            earlier = compare_tensors(assembled_probe[:, :-1], assembled_out[:, :-1], tolerance)
            last_changed = compare_tensors(assembled_probe[:, -1:], assembled_out[:, -1:], tolerance)
            reference_causal = causal_reference_ignores_future_keys(reference_q.detach(), reference_k.detach(), reference_v.detach())
            causal_ok = bool(reference_causal and earlier["within_tolerance"] and last_changed["max_abs"] not in (None, 0, 0.0))
            comparisons_ok = all(item["within_tolerance"] for item in (output_error, dq_error, dk_error, dv_error))
            report = {
                "status": "success" if comparisons_ok and causal_ok and optimizer_changed else "fail",
                "diagnostic": False,
                "origin": "correctness",
                "cuda_execution": "RUN",
                "method": case.method,
                "variant": case.variant,
                "world_size": case.world_size,
                "global_sequence_length": case.global_sequence_length,
                "dtype": case.dtype,
                "placement": case.placement or "ulysses_low",
                "phase": "forward_backward",
                "topology": case.topology,
                "attention_backend": _backend_name(case.method),
                "tolerance": tolerance,
                "output": output_error,
                "dQ": dq_error,
                "dK": dk_error,
                "dV": dv_error,
                "causal_check": "pass" if causal_ok else "fail",
                "causal_earlier_max_abs": earlier["max_abs"],
                "causal_last_max_abs": last_changed["max_abs"],
                "optimizer_step_changed_parameter": optimizer_changed,
            }
        else:
            report = {"status": "pending"}
        box = [report]
        dist.broadcast_object_list(box, src=0)
        report = box[0]
        if rank == 0:
            _emit(report, args.report)
        return 0 if report.get("status") == "success" else 1
    except (UnavailableBackend, RuntimeError, ValueError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        if rank == 0:
            _emit({"status": "fail", "method": args.method, "reason": message, "cuda_execution": "RUN"}, args.report)
        return 1
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _gather(dist: Any, tensor: torch.Tensor) -> list[torch.Tensor]:
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return gathered


def _backend_name(method: str) -> str:
    return {
        "ring": "flash_attn",
        "ulysses": "pytorch_sdpa",
        "distflashattn": "distflashattn",
        "usp": "yunchang",
    }[method]


if __name__ == "__main__":
    raise SystemExit(main())
