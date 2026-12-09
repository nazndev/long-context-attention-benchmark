# Decision guide status

The existing historical evidence contains single-GPU Tesla T4 FP16 SDPA measurements for forward and forward-plus-backward at sequence lengths 1024, 2048, 4096, 8192, and 16384. No OOM occurred within the tested range; capacity is censored at the 16384 grid limit.

The historical output warns that the memory-efficient SDPA kernel was runtime-disabled. Therefore, its backend is **unverified** and is not labeled memory-efficient in this guide. These measurements do not establish a winner and cannot be compared against untested distributed methods.

Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and USP still require distributed GPU measurements. No distributed timing, GPU memory result, or overlap metric is claimed.

Updated notebook runs use profiler-visible ATen dispatch verification, independent run IDs, separate warmup/measured iterations, rank-complete aggregation, and grouping by dtype, GPU model/architecture, backend, topology, GPU count, sequence length, and phase. Failed runs, OOM attempts, and incomplete rank groups are withheld from comparisons.
