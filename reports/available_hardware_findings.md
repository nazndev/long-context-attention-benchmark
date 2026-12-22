# Findings from the hardware that was actually available

These notes use the 22 December 2026 Colab archive, the complete Kaggle two-GPU archive, CPU tests, and analytical counts. Colab and Kaggle are different hosts and different PyTorch builds. Their times are not a speedup pair. The Kaggle speedup uses the same-machine single-GPU baseline.

The full submission text is `reports/final_report.md`. The machine-readable tables are `reports/generated/submission_analysis.json`.

## CPU

The CPU schedules match dense float32 attention. A chunked float32 reference matches the dense reference, including gradients. The local suite passed 144 tests.

At two GPUs, the analytical forward byte count for four Ulysses all-to-alls equals the analytical Ring KV circulation count. At eight GPUs the Ring count is four times the Ulysses count. Both are linear in length at fixed process count. That comparison is arithmetic, not a measured transfer.

## Colab single GPU

The 22 December run verified `aten::_scaled_dot_product_efficient_attention`. Lengths 128 through 32768 completed in both phases, with three independent repeats. Capacity is censored at 32768. The table in the final report uses the median of the three repeat medians.

Forward allocated memory doubled at every doubling of length. At length 32768, forward-plus-backward reserved 1540 MiB, well below the 14912 MiB on the card. Numerics were checked through length 2048 only.

## Kaggle two GPUs

NCCL passed over `SHM/direct`. Float16 Ulysses correctness passed at lengths 128 through 8192. The output and dQ maximum absolute errors match the Colab single-GPU FP16 comparison at the shared lengths.

The same-machine single-GPU baseline completed lengths 128 through 16384. At length 8192, Ulysses median forward speedup is 0.913 and forward-plus-backward speedup is 1.519. The distributed timings include shard validation; the SDPA probe did not verify dispatch at the timed shape. Forward allocated memory includes an unused incoming gradient only on the distributed path.

## What remains unmeasured

Ring Attention, DistFlashAttn, USP, BF16, 4-GPU and 8-GPU scaling, Nsight overlap, and a two-server 100 Gb Ethernet link remain unmeasured. No four-way ranking is supported.
