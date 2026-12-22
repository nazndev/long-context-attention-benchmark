# Long Sequence Attention Across GPUs

*A Comparative Study of Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and Unified Sequence Parallelism*

Nazmul Hasan Nazim (2527369) and Shafim Bin Hassan (2616393)

**North South University · CSE598.1 Special Topic · Project 05**

Instructor: Mohammad Ashrafuzzaman Khan · 22 December 2026 · Version 1.2

## Abstract

We compare how Ring Attention, DistFlashAttn, DeepSpeed Ulysses and Unified Sequence Parallelism distribute causal attention across GPUs. We analyze all four layouts and measure Ulysses, the only distributed method tested on the available hardware. On a single Kaggle host, we compared PyTorch scaled dot-product attention (SDPA) on one NVIDIA Tesla T4 with Ulysses on two T4s. We held the global workload fixed and measured forward and forward-plus-backward execution separately in FP16. At 8,192 tokens, median forward-plus-backward throughput rose from 80,389 to 122,105 tokens/s (1.519×), while median forward throughput fell from 378,436 to 345,411 tokens/s (0.913×). All three backward-inclusive Ulysses repeats exceeded the baseline range. The forward ranges overlapped. Ulysses passed output, gradient and causality checks at all seven shared lengths. These results include DeepSpeed’s shard validation. They describe the tested implementations, not isolated kernel performance or full-model training.

**Keywords:** Long-context attention, sequence parallelism, distributed computing, GPU communication, performance benchmarking

## 1. Introduction

For a sequence of length S, a causal attention head evaluates S(S + 1)/2 valid query–key pairs. Memory-efficient attention avoids storing a full score matrix, but the number of pairs still grows quadratically. Distributing the work can shorten a step, yet every exchange adds a cost. An application that only needs forward execution may reach a different decision from one computing gradients.

### 1.1 Research questions

**RQ1.** At what tested lengths does a second T4 increase global throughput, and how does peak allocation per GPU change between phases?

**RQ2.** How do token placement and process count affect causal pair imbalance and the volume of data each rank must send under different exchange schedules?

### 1.2 Contribution and scope

We implemented a common workload generator, CPU schedule checks, distributed correctness checks and a reporting pipeline that retains per-rank timings. The contribution is a controlled comparison of two execution paths and a reproducible analysis of their limits. We do not propose a new attention algorithm.

The assigned multi-server system was unavailable. Only Ulysses ran as a distributed GPU method. We analyze Ring Attention, DistFlashAttn and Unified Sequence Parallelism (USP) without assigning them measured performance. A separate Colab experiment extends the single-GPU length range; it never supplies the denominator for a Kaggle speedup.

---

## 2. Related work and distributed layouts

FlashAttention-2 [1] improves how a GPU partitions and schedules exact attention. Sequence parallelism addresses a different question: which device owns each operation? Figure 1 contrasts four ways to distribute the same global attention problem. The measured baseline uses PyTorch SDPA, not a separately installed FlashAttention-2 kernel.

![Figure 1. Data ownership and communication in four sequence-parallel layouts. Only the two-rank Ulysses path was timed. The hybrid grid illustrates process groups, not physical links.](figures/submission/fig01_method_layouts.png)

**Ring Attention [2].** Each rank keeps its queries and passes key and value blocks to its neighbor. This permits overlap between transfers and computation. With a causal mask, however, early queries have fewer valid keys. Equal token counts alone do not balance useful work.

**DistFlashAttn [3].** Instead of changing token ownership, a less busy rank can evaluate part of a later rank’s attention. It returns partial outputs and softmax statistics for combination. This trades additional coordination for a more balanced schedule. A count of idle schedule slots is not a measurement of GPU idle time.

**DeepSpeed Ulysses [4].** An all-to-all for each of Q, K and V converts sequence shards to head shards. Each GPU attends over the full sequence for its assigned heads. An inverse exchange restores the output layout. With equal head shards, the Ulysses degree must divide the head count. At S = 8,192, each of two ranks starts with 4,096 tokens and 32 heads and computes attention on 8,192 tokens and 16 heads.

**USP [5].** A Ulysses group distributes heads while an orthogonal Ring group exchanges blocks. A genuine hybrid requires both degrees to exceed one, so the smallest case is 2 × 2. The topology determines which physical links carry each exchange. Published multi-GPU training speedups cannot substitute for a measurement of this attention layer on T4s.

---

## 3. Experimental methodology

### 3.1 Workload and environment

We used batch size 1, 32 query and key/value heads, head dimension 64, hidden size 2,048, causal masking and zero dropout. Seed 42 and global token positions determine Q, K, V and the incoming output gradient. FP16 was used because the T4 (compute capability 7.5) lacks native BF16. Table 1 distinguishes timed lengths from lengths with stored numerical comparisons.

**Table 1.** GPU evidence by execution path. Lengths double from 128 through the stated endpoint.

| Host and path | Devices | PyTorch | Timed through | FP32 check through |
| --- | --- | --- | ---: | ---: |
| Kaggle SDPA | 1 T4 | 2.11.0+cu130 | 16,384 | No separate record |
| Kaggle Ulysses | 2 T4s | 2.11.0+cu130 | 8,192 | 8,192 |
| Colab SDPA | 1 T4 | 2.14.1+cu130 | 32,768 | 2,048 |

The Kaggle T4s each reported 14,911 MiB. Both ranks passed NCCL all-reduce, all-gather, tagged and repeated all-to-all, and ring point-to-point tests. The runtime log reported SHM/direct and NCCL 2.32.3; PyTorch reported 2.28.9. No topology dump established the physical interconnect. We ran the baseline on GPU 0 before the distributed cases, so time-dependent host effects remain possible.

### 3.2 What the timer measures

Forward (F) executes attention without gradient tracking. Forward plus backward (F+B) clears gradients, computes attention and differentiates the sum of the output multiplied elementwise by the incoming gradient. Neither phase includes projections, an optimizer step or an entire transformer block.

Each process warms up for five iterations. We synchronize CUDA immediately before and after each of ten measured steps and record elapsed wall time. Input generation, process-group setup, the separate FP32 reference and disk writes are outside the timer. Layout changes and all collectives inside the wrapper are included. In particular, DeepSpeed 0.20.3 runs a shard-length all-gather on every forward call because `validate_shards=True` [6]. This also applies to F+B.

The baseline verifies the memory-efficient SDPA operator on the workload shape before timing and constrains backend selection. The distributed program probes a separate tensor of shape [1, 2, 32, 64]. Its local call uses automatic dispatch. The probe establishes availability, not the operator selected inside each timed Ulysses call.

### 3.3 Aggregation and memory

For each iteration we divide S by the maximum elapsed time across ranks. Identical global throughput entries from two ranks describe one step. We take the median of ten steps in each process run, then the median of three run medians. Step times are summarized separately. Speedup is the ratio of the two throughput summaries; parallel efficiency is speedup divided by two. Ranges describe the three repeats, not confidence intervals.

After warmup we reset PyTorch peak counters. Each rank records its peak allocated and reserved memory over the ten steps. We summarize per-device peaks by their median across ranks and repeats. Allocated memory counts live allocations tracked by PyTorch, not total device usage.

---

## 4. Numerical validation and evidence quality

### 4.1 Independent reference

For each head we computed an FP32 reference with the future keys masked before softmax. With head dimension d, query position i and key position j, the reference is

**O = softmax(QKᵀ / √d + M) V, Mᵢⱼ = 0 for j ≤ i and −∞ otherwise.** (1)

Through 512 tokens the reference forms the dense score matrix. Above 512 it evaluates 256 query rows at a time against every key, retaining the same causal mask. We differentiate the reference with the same position-addressed incoming gradient. GPU errors include the effect of casting the inputs to FP16.

We reconstructed the global output and gradients from the distributed shards. Each tensor had to match the reference shape, be finite and have maximum absolute error at most 0.05. We also report relative L2 error, the Euclidean norm of the difference divided by that of the reference. Table 2 shows the observed magnitudes rather than only pass/fail status.

**Table 2.** Kaggle Ulysses versus FP32. All entries are in units of 10⁻³. The last column is relative; the other error columns are maximum absolute differences.

| Tokens | Output | dQ | dK | dV | Output relative L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1.653 | 2.044 | 2.092 | 3.005 | 0.397 |
| 256 | 1.653 | 2.044 | 2.266 | 2.875 | 0.407 |
| 512 | 1.653 | 2.044 | 2.665 | 2.358 | 0.415 |
| 1,024 | 1.653 | 2.044 | 2.432 | 3.218 | 0.421 |
| 2,048 | 1.653 | 2.044 | 2.749 | 2.334 | 0.427 |
| 4,096 | 1.653 | 2.044 | 2.282 | 2.214 | 0.432 |
| 8,192 | 1.653 | 2.044 | 2.167 | 2.496 | 0.436 |

The largest observed absolute difference was 0.003218 for dV at 1,024 tokens. Perturbing the final key changed the last output and left earlier outputs within tolerance at every length. A one-step AdamW check updated eight copied query elements. This checks that the sampled gradient can drive an update; it does not validate training convergence.

### 4.2 What the comparisons establish

Across the five lengths checked on both hosts, Colab SDPA and Kaggle Ulysses had equal maximum absolute errors for output and dQ. Equal maxima do not imply equal tensors, identical kernels or zero additional error from redistribution. The Kaggle baseline has no separate archived FP32 comparison. The CPU schedule checks test placement and reconstruction, not CUDA execution.

### 4.3 Run selection

We excluded the first Kaggle session because the 8,192-token correctness check aborted and timing stopped at 4,096 tokens. The rerun completed all seven correctness checks and all 42 distributed timing runs. We used only this complete session for both sides of the speedup comparison.

---

## 5. Results: throughput on one Kaggle host

At 8,192 tokens the two-GPU F+B step took 67.090 ms versus 101.904 ms on one GPU. For forward alone the order reversed: 23.806 versus 21.651 ms. Figure 2 shows the throughput of both implementations; Table 3 reports all matched comparisons. The final baseline point at 16,384 has no Ulysses counterpart.

![Figure 2. Median global throughput by phase on the same host. Vertical bars span the minimum and maximum of three run medians. Some bars are smaller than the markers.](figures/submission/fig08_kaggle_same_machine_throughput.png)

**Table 3.** Global tokens/s and two-GPU speedup (×). Ratios use unrounded medians. SDPA uses one GPU; Ulysses uses two.

| Tokens | SDPA F | Ulysses F | F ratio | SDPA F+B | Ulysses F+B | F+B ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1,012,594 | 68,884 | 0.068 | 220,044 | 30,875 | 0.140 |
| 256 | 1,897,027 | 144,595 | 0.076 | 411,731 | 65,238 | 0.158 |
| 512 | 2,098,318 | 285,374 | 0.136 | 482,091 | 131,744 | 0.273 |
| 1,024 | 1,823,048 | 390,691 | 0.214 | 287,616 | 180,162 | 0.626 |
| 2,048 | 1,130,676 | 406,409 | 0.359 | 219,020 | 159,453 | 0.728 |
| 4,096 | 409,020 | 356,443 | 0.871 | 159,459 | 163,786 | 1.027 |
| 8,192 | 378,436 | 345,411 | 0.913 | 80,389 | 122,105 | 1.519 |

### 5.1 What changes with length?

Between 128 and 512 tokens, Ulysses forward times were 1.858, 1.770 and 1.794 ms. A nearly constant cost over a fourfold increase in tokens is consistent with fixed overhead. These timings alone cannot separate Python, kernel launches, validation and collective communication.

The F+B ratio first exceeded one at 4,096 on this grid. At 8,192 it reached 1.519, equivalent to 75.95% parallel efficiency. Additional backward computation could make redistribution more worthwhile, but backward also requires communication. A trace or a controlled ablation is needed to attribute the gain. These measurements establish a difference between phases, not its cause.

---

## 6. Repeat variability and memory

### 6.1 Is there a stable crossover?

Table 4 gives the individual run medians near parity. At 4,096 tokens the lowest Ulysses F+B median exceeded the highest baseline median by only 310 tokens/s (0.19%). At 8,192 even the lowest Ulysses F+B median exceeded the highest baseline median by more than 50%. The second result is more compelling within this sample.

**Table 4.** Run medians in tokens/s. Columns indicate execution order within a configuration, not paired or simultaneous observations.

| Tokens | Phase | Method | Run 1 | Run 2 | Run 3 |
| ---: | --- | --- | ---: | ---: | ---: |
| 4,096 | F+B | SDPA | 159,821 | 152,727 | 159,459 |
| 4,096 | F+B | Ulysses | 163,786 | 160,131 | 177,227 |
| 8,192 | F | SDPA | 374,806 | 383,620 | 378,436 |
| 8,192 | F | Ulysses | 345,411 | 391,957 | 344,861 |
| 8,192 | F+B | SDPA | 80,518 | 80,389 | 80,114 |
| 8,192 | F+B | Ulysses | 123,626 | 122,023 | 122,105 |

One forward Ulysses repeat at 8,192 exceeded all baseline repeats, despite the lower Ulysses median. With three process runs on one host, we cannot infer a precise crossover length or generalize the ordering to other hosts. Counting ten iterations or two rank records as independent replications would overstate the evidence.

### 6.2 Per-device allocation

![Figure 3. PyTorch peak allocated memory per GPU at matched lengths. Forward includes an unused incoming gradient only on the distributed path.](figures/submission/fig10_kaggle_memory.png)

At 8,192 tokens, F+B peak allocation was 241.03 MiB per Ulysses GPU versus 354.06 MiB for SDPA, a 31.9% reduction per device. This is not a reduction in the sum across devices. For forward alone, Ulysses reached 160 MiB per GPU versus 128 MiB for SDPA.

The distributed path allocated an unused incoming gradient even in forward-only runs. Its size per GPU was 4,096 × 32 × 64 × 2 bytes = 16 MiB. This is half the observed 32 MiB gap by size. The peak counters cannot identify what produced the remaining difference. We report the observed peaks without subtracting an estimated correction or assigning the gap to communication buffers.

---

## 7. Analytical results: placement and communication

### 7.1 Why zigzag placement balances causal pairs

Let P be the rank count and m = S/P the contiguous shard length. Query i, indexed from zero, has i + 1 valid keys. Summing those counts over rank r gives the number of valid pairs per head:

**C(r) = m(2rm + m + 1) / 2.** (2)

For zigzag placement, split the sequence into 2P equal chunks. Assign rank r chunks r and 2P − 1 − r. Each early position i can be paired with position S − 1 − i on the same rank. Their key counts sum to (i + 1) + (S − i) = S + 1. Each rank has S/(2P) such pairs of positions, so every rank owns exactly S(S + 1)/(2P) valid query–key pairs per head.

![Figure 4. Analytical work per rank at S = 1,024 and P = 8. The markers count valid pairs, not GPU instructions or elapsed time.](figures/submission/fig04_causal_imbalance.png)

In Figure 4, contiguous counts range from 8,256 to 122,944. The maximum divided by the mean is 1.874. Zigzag gives 65,600 on every rank. Equal pair counts need not yield equal kernel times because implementations can still process masked tiles and wait for different transfers.

### 7.2 Forward payload model

Let N = S × 32 × 64 be the elements in one global tensor and b = 2 bytes per FP16 element. Count sends to other ranks only. Each of four Ulysses exchanges sends a fraction (P − 1)/P of a local N/P elements. Full Ring circulation sends a key and a value shard in each of P − 1 rounds:

**Ulysses bytes/rank = 4bN(P − 1)/P². Ring bytes/rank = 2bN(P − 1)/P.** (3)

Both expressions are linear in S at fixed P. Their ratio, Ring divided by Ulysses, is P/2. At P = 2 and S = 8,192 both predict 32 MiB per rank. At P = 8 and S = 1,024 they predict 7 MiB for Ring and 1.75 MiB for Ulysses. This model omits validation metadata, protocol overhead, backward traffic and any pruning of Ring transfers. It cannot rank implementations by latency.

---

## 8. Single-GPU scaling on Colab

The Colab T4 provides a longer single-GPU series under a different PyTorch build. The run contained nine lengths, two phases and three repeats, for 540 measured steps. The baseline verified `aten::_scaled_dot_product_efficient_attention` at each tested shape. Figure 5 and Table 5 show that the fastest throughput occurred well below the longest feasible length.

![Figure 5. Colab FP16 SDPA. Markers are medians of three run medians. Bars show their full range. These data are not part of the Kaggle speedup calculation.](figures/submission/fig07_colab_throughput.png)

**Table 5.** Colab throughput (tokens/s), step time (ms) and peak allocated memory (MiB). Timing and throughput are summarized separately.

| Tokens | F tokens/s | F ms | F MiB | F+B tokens/s | F+B ms | F+B MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 690,957 | 0.186 | 2 | 173,478 | 0.738 | 5.53 |
| 256 | 1,352,362 | 0.189 | 4 | 300,637 | 0.852 | 11.07 |
| 512 | 1,387,728 | 0.369 | 8 | 377,468 | 1.356 | 22.13 |
| 1,024 | 1,141,365 | 0.897 | 16 | 379,662 | 2.697 | 44.26 |
| 2,048 | 736,366 | 2.781 | 32 | 179,306 | 11.479 | 88.52 |
| 4,096 | 406,132 | 10.085 | 64 | 153,155 | 26.745 | 177.03 |
| 8,192 | 368,761 | 22.215 | 128 | 75,464 | 108.555 | 354.06 |
| 16,384 | 183,119 | 89.472 | 256 | 38,497 | 425.590 | 708.13 |
| 32,768 | 73,100 | 448.264 | 512 | 17,826 | 1,838.183 | 1,416.25 |

Doubling length from 8,192 to 16,384 increased forward time by 4.03× and doubled allocation. Doubling again increased time by 5.01×. This is consistent with avoiding a full score matrix while retaining quadratic arithmetic. The observed times are not direct measurements of arithmetic utilization.

No run exhausted device memory. The final Colab point establishes that at least 32,768 tokens were feasible for this workload, not that longer sequences would fail. The Kaggle grids similarly stopped by configuration at 16,384 for SDPA and 8,192 for Ulysses. Unequal endpoints do not establish a capacity advantage for either method.

---

## 9. Discussion and limitations

**RQ1: choosing by objective.** For maximum median forward throughput, one T4 was preferable at every matched length. For F+B, one T4 had the higher median through 2,048 tokens. We would retest at 4,096 before allocating a second device for a 2.7% gain. At 8,192, the observed throughput and per-device allocation favor two GPUs for F+B. If GPU-seconds are scarce, one GPU still processes more tokens per GPU-second. The accompanying decision guide states these trade-offs by length.

**RQ2: interpreting the schedules.** Zigzag placement equalizes the number of valid pairs. Ring and Ulysses send the same modeled payload at two ranks, but the dependency patterns differ. Neither result establishes actual overlap or throughput. A comparison at eight ranks would test whether Ulysses’ smaller modeled payload offsets the cost of an all-to-all on the target network.

**External validity.** One synthetic input seed, a single head configuration, three repeats and one two-device host limit generalization. Different sequence lengths, GPU generations, model layers or interconnects can change the ordering. The timing includes validation, and the forward allocation policies differ. Table 6 identifies the remaining project requirements and why they are open.

**Table 6.** Scope of the original multi-GPU study beyond the measured FP16 comparison.

| Target | Evidence still needed |
| --- | --- |
| Ring Attention | At least two compatible GPUs. The chosen ring-flash-attention 0.1.8 path requires compute capability 8.0 or newer, unlike the T4. |
| DistFlashAttn | The audited LightSeq revision [7] lacked a license file. Project policy requires documented approval before installation and validation. |
| Hybrid USP and BF16 | At least four compatible GPUs for a 2 × 2 hybrid, plus native BF16 support for the planned precision study. |
| Network scaling | Matched rank counts on one and two servers, topology records and a verified 100 Gb/s Ethernet link. |
| Communication overlap | Device intervals for NCCL and attention kernels. No Nsight Systems trace was collected. |

## 10. Future work

First, repeat the T4 experiment with identical forward allocation policies. Check shard sizes before timing and measure validation on and off as separate conditions. Verify the local SDPA operator at each actual shape and compare both paths against FP32. Interleave configurations in randomized order across sessions, especially between 4,096 and 8,192 tokens. Extend both grids to the same cap or a confirmed memory failure.

Next, test eligible methods on two compatible GPUs and add hybrid USP at four and eight. Keep BF16 separate. For each topology, compare contiguous and zigzag per-rank times. Estimate overlap as the duration of the intersection of merged NCCL and attention intervals divided by merged NCCL duration on each device. Report profiling runs separately from throughput runs.

## 11. Conclusion

The clearest benefit of the second T4 was at 8,192 tokens with gradients: 1.519× throughput and 31.9% lower peak allocation per device. Forward alone showed no median benefit. The evidence supports a phase-specific decision on this host, not a ranking of four distributed algorithms.

---

## 12. Code and Data Availability

We ran the GPU experiments using revision `92b4f248` of the [benchmark repository](https://github.com/nazndev/long-context-attention-benchmark). The supplementary package contains the experiment notebooks, raw measurements and analysis scripts. Reviewers can use the included Python verifier to reproduce the numerical results in Tables 2–5 without a GPU.

## References

[1] T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).

[2] H. Liu, M. Zaharia and P. Abbeel. Ring Attention with Blockwise Transformers for Near-Infinite Context. 2023. [arXiv:2310.01889](https://arxiv.org/abs/2310.01889).

[3] D. Li, R. Shao, A. Xie, E. P. Xing, X. Ma, I. Stoica, J. E. Gonzalez and H. Zhang. DISTFLASHATTN: Distributed Memory-efficient Attention for Long-context LLMs Training. 2023. [arXiv:2310.03294](https://arxiv.org/abs/2310.03294).

[4] S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari and Y. He. DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models. 2023. [arXiv:2309.14509](https://arxiv.org/abs/2309.14509).

[5] J. Fang and S. Zhao. USP: A Unified Sequence Parallelism Approach for Long Context Generative AI. 2024. [arXiv:2405.07719](https://arxiv.org/abs/2405.07719).

[6] DeepSpeed contributors. [DistributedAttention and shard validation, version 0.20.3](https://github.com/deepspeedai/DeepSpeed/blob/v0.20.3/deepspeed/sequence/layer.py#L520-L564).

[7] R. Shao and contributors. [LightSeq source tree, revision 8f486dad](https://github.com/RulinShao/LightSeq/tree/8f486dad3d0670057dfbe3b30c003080b61c5325).
