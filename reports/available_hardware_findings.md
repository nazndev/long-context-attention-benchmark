# Findings from the hardware that was actually available

These notes use only the 18 December 2026 Colab archive, the Kaggle two-GPU archive, CPU tests, and analytical counts. Colab and Kaggle are different hosts and different PyTorch builds. Their times are not a speedup pair.

## CPU

The CPU schedules match dense float32 attention. The new assigned-shape check uses 32 heads and head dimension 64 at sequence length 32. A chunked float32 reference matches the dense reference, including gradients, so later GPU correctness can run past the length where a full score matrix is convenient.

At two GPUs, the analytical forward byte count for four Ulysses all-to-alls equals the analytical Ring KV circulation count. At eight GPUs the Ring count grows faster. That comparison is arithmetic, not a measured transfer.

## Colab single GPU

The 18 December run verified `aten::_scaled_dot_product_efficient_attention`. Each length has three independent repeats. The table below uses the median of the three repeat medians.

| Length | Forward tokens/s | Forward step | Forward TFLOP/s | Forward-backward tokens/s | Forward-backward step | Allocated MiB, forward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1,151,073 | 0.890 ms | 4.83 | 282,142 | 3.629 ms | 16.00 |
| 2048 | 727,658 | 2.815 ms | 6.11 | 166,203 | 12.322 ms | 32.00 |
| 4096 | 406,900 | 10.066 ms | 6.83 | 168,022 | 24.378 ms | 64.00 |
| 8192 | 350,032 | 23.436 ms | 11.73 | 82,203 | 99.656 ms | 128.00 |
| 16384 | 196,506 | 83.377 ms | 13.19 | 41,092 | 398.713 ms | 256.00 |

Forward allocated memory doubled at every doubling of length. Derived forward TFLOP/s rose from 4.83 to 13.19. The Tesla T4 datasheet lists 65 FP16 tensor TFLOPS; that peak is not a measurement from this run. At length 16384 the forward kernel reached about 20 percent of that advertised peak.

The earlier pooled median at forward length 8192 was 387,685 tokens/s. One repeat was faster than the other two, so the across-repeat median is 350,032. Forward-backward at lengths 1024 and 2048 also has one fast repeat. Those repeats stay in the record. They are not deleted.

Forward-backward throughput at length 4096 is slightly above length 2048 even after the across-repeat median. Capacity remains censored at 16384. At that length, forward-backward reserved well under the 14,912 MiB on the card.

## Kaggle two GPUs

NCCL passed. Float16 Ulysses correctness passed at lengths 128, 256, and 512. The output and dQ maximum absolute errors match the Colab single-GPU FP16 comparison at the same lengths: 0.0016531944274902344 and 0.0020439624786376953. The two-GPU exchange did not add a larger FP16 error than the local SDPA kernel on the Colab T4. The hosts and PyTorch builds still differ, so this is an error match, not a timing match.

The pilot used one repeat. Forward step time was 1.556 ms at length 128, 2.598 ms at 256, and 1.583 ms at 512. Throughput rose mainly because each step carried more tokens. Derived forward TFLOP/s stayed below 0.7. These lengths are overhead-bound. They do not measure long-context scaling.

A same-machine single-GPU baseline was not recorded on that Kaggle session, so no two-GPU speedup is reported.

## What a re-run still has to measure

The updated notebooks keep the current evidence and ask the next Colab run for lengths 128 through 32768, and the next Kaggle run for a same-machine baseline plus Ulysses correctness and three timing repeats through length 8192. Those longer GPU rows do not exist yet. Ring Attention, DistFlashAttn, USP, Nsight overlap, and a two-server link remain unmeasured.
