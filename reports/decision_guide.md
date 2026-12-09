# Decision guide

No method is selected.

A single-GPU baseline was measured on a Tesla T4 in FP16 with PyTorch memory-efficient SDPA. Forward and forward-plus-backward both completed for sequence lengths 1024, 2048, 4096, 8192, and 16384. Nothing ran out of memory. 16384 is the last length in the Colab grid, so the capacity is censored. The local archive is `results/baseline_evidence_20261209T092245Z.zip`. Notebook 04 reloaded those 100 successful rows and redrew the measured figures. The run record is `reports/generated/decision_guide_status.md`.

Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and USP have not been timed on NVIDIA GPUs. There is no measured throughput, peak memory, or overlap to compare those methods across sequence length, GPU count, or network. The T4 baseline is not that comparison.

The guide stays within one or two rendered pages, names the hardware and dtype, and marks every untested cell as untested.
