# Decision guide

No method is selected.

A single-GPU baseline was measured on a Tesla T4 in FP16. Forward and forward-plus-backward both completed for sequence lengths 1024, 2048, 4096, 8192, and 16384, with no OOM. The tested capacity is censored at 16384, the configured grid limit. The historical archive is `results/baseline_evidence_20261209T092245Z.zip`. Its warnings state that the memory-efficient SDPA kernel was runtime-disabled, so the exact backend for those timings is unverified; they must not be described as verified memory-efficient SDPA.

The measurements are useful as a single-GPU baseline, but are not comparable with unmeasured distributed methods and do not determine a winning algorithm. Updated code verifies the observed ATen dispatch operator, records configured independent repetitions and separate warmups, and withholds results when the backend or complete-rank outcome cannot be verified.

Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and USP have not been timed on NVIDIA GPUs. There is no measured throughput, peak memory, or overlap to compare those methods across sequence length, GPU count, or network. The T4 baseline is not that comparison.

The guide stays within one or two rendered pages, names the hardware and dtype, and marks every untested cell as untested.
