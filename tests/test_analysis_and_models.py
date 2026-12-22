"""CPU checks for analytical models and measured-summary rules. No GPU timing."""

from __future__ import annotations

import torch

from spbench.analysis import analytical_cost_table, scaling_table, summarize_configuration
from spbench.attention_math import reference_attention, reference_attention_chunked
from spbench.work_model import (
    causal_attention_flops,
    communication_bytes,
    ring_forward_kv_elements,
    ulysses_communication_elements,
)


def test_chunked_reference_matches_dense_causal_attention():
    generator = torch.Generator().manual_seed(42)
    query = torch.randn(1, 40, 4, 8, generator=generator)
    key = torch.randn(1, 40, 4, 8, generator=generator)
    value = torch.randn(1, 40, 4, 8, generator=generator)
    dense = reference_attention(query, key, value, causal=True)
    chunked = reference_attention_chunked(query, key, value, causal=True, block_size=16)
    assert torch.allclose(dense, chunked, rtol=1e-5, atol=1e-5)


def test_chunked_reference_backward_matches_dense():
    generator = torch.Generator().manual_seed(7)
    tensors = [torch.randn(1, 24, 2, 8, generator=generator, requires_grad=True) for _ in range(3)]
    incoming = torch.randn(1, 24, 2, 8, generator=generator)
    dense_out = reference_attention(*tensors, causal=True)
    (dense_out * incoming).sum().backward()
    dense_grads = [tensor.grad.detach().clone() for tensor in tensors]
    chunked_tensors = [tensor.detach().clone().requires_grad_(True) for tensor in tensors]
    chunked_out = reference_attention_chunked(*chunked_tensors, causal=True, block_size=8)
    (chunked_out * incoming).sum().backward()
    assert torch.allclose(dense_out, chunked_out, rtol=1e-5, atol=1e-5)
    for expected, actual in zip(dense_grads, chunked_tensors, strict=True):
        assert torch.allclose(expected, actual.grad, rtol=1e-5, atol=1e-5)


def test_causal_flops_double_when_the_triangle_is_counted_for_backward():
    forward = causal_attention_flops(1, 32, 1024, 64, "forward")
    backward = causal_attention_flops(1, 32, 1024, 64, "forward_backward")
    assert forward == 4 * 32 * (1024 * 1025 // 2) * 64
    assert backward == 2 * forward


def test_ulysses_forward_volume_counts_four_all_to_alls():
    three = ulysses_communication_elements(1024, 32, 64, 2, qkv_tensors=3)
    four = ulysses_communication_elements(1024, 32, 64, 2, qkv_tensors=4)
    assert four == three * 4 / 3
    assert communication_bytes(four, "fp16") == four * 2
    ring = ring_forward_kv_elements(1024, 32, 64, 2)
    assert ring == 2 * (1024 // 2) * 32 * 64 * 1


def test_analytical_table_keeps_ulysses_balanced_and_contiguous_ring_unbalanced():
    row = analytical_cost_table([1024], world_size=2)[0]
    assert row["origin"] == "analytical"
    assert row["ulysses_imbalance"]["max_over_mean"] == 1
    assert row["ring_zigzag_imbalance"]["max_over_mean"] == 1
    assert row["ring_contiguous_imbalance"]["max_over_mean"] > 1


def test_summary_uses_repeat_medians_before_pooling():
    rows = []
    for repeat, tps in ((0, 100.0), (1, 200.0), (2, 300.0)):
        for iteration in range(4):
            rows.append(
                {
                    "origin": "measured",
                    "status": "success",
                    "iteration_kind": "measured",
                    "method": "single_gpu_sdpa",
                    "phase": "forward",
                    "global_sequence_length": 1024,
                    "batch_size": 1,
                    "heads": 32,
                    "head_dim": 64,
                    "dtype": "fp16",
                    "world_size": 1,
                    "repeat": repeat,
                    "global_tokens_per_second": tps,
                    "max_rank_step_seconds": 1024 / tps,
                    "step_seconds": 1024 / tps,
                    "peak_allocated_mib": 16.0,
                    "peak_reserved_mib": 22.0,
                    "gpu_model": "Tesla T4",
                    "torch_version": "test",
                    "git_commit": "abc",
                    "sdpa_backend": "pytorch_sdpa_mem_efficient",
                    "sdpa_backend_operator": "aten::_scaled_dot_product_efficient_attention",
                }
            )
    summary = summarize_configuration(rows)
    assert summary["across_repeat_median_tokens_per_second"] == 200.0
    assert summary["independent_repeats"] == 3
    scaling = scaling_table(
        [
            {**summary, "global_sequence_length": 1024, "across_repeat_median_step_seconds": 0.002},
            {**summary, "global_sequence_length": 2048, "across_repeat_median_step_seconds": 0.004, "across_repeat_median_tokens_per_second": 200.0},
        ]
    )
    assert scaling[0]["step_time_ratio"] == 2.0
