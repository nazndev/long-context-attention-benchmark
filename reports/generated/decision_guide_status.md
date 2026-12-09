# Decision guide status

Loaded 100 successful measured rows.
- method: single_gpu_sdpa
- variant: pytorch_sdpa_mem_efficient
- dtype: fp16
- gpu_model: Tesla T4
- gpu_architecture: Turing
- topology: single_node
- phase: forward, forward_backward
- sequence lengths: 1024, 2048, 4096, 8192, 16384
- local archive: results/baseline_evidence_20261209T092245Z.zip

These rows are the single-GPU SDPA baseline. Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and USP have no measured GPU rows. A choice by sequence length, GPU count, or network cannot be made.
