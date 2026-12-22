# Long Sequence Attention Across GPUs

**North South University · CSE598.1 · Project 05 · 22 December 2026 · Version 1.2**

Nazmul Hasan Nazim (2527369) and Shafim Bin Hassan (2616393)

## Decision guide: one or two Tesla T4s?

These recommendations apply to one Kaggle host, FP16, batch 1, 32 heads of dimension 64, causal masking and no dropout. The comparison is PyTorch scaled dot-product attention (SDPA) on one T4 versus validation-enabled DeepSpeed Ulysses on two T4s. The objective is global attention throughput, not end-to-end training speed.

**Table 1.** Throughput ratios relative to one GPU. Values above 1 favor Ulysses. F+B includes backward propagation through attention.

| Tokens | Forward | F+B | Practical choice at this length |
| ---: | ---: | ---: | --- |
| 128 | 0.068 | 0.140 | One GPU for either phase |
| 256 | 0.076 | 0.158 | One GPU for either phase |
| 512 | 0.136 | 0.273 | One GPU for either phase |
| 1,024 | 0.214 | 0.626 | One GPU for either phase |
| 2,048 | 0.359 | 0.728 | One GPU for either phase |
| 4,096 | 0.871 | 1.027 | One GPU by default; retest F+B |
| 8,192 | 0.913 | 1.519 | One for forward; two for F+B throughput |

### If throughput matters most

At 8,192 tokens, F+B reached 122,105 tokens/s on two GPUs versus 80,389 on one. All three Ulysses repeat medians exceeded all three baseline medians. Forward alone had a lower two-GPU median, but one Ulysses repeat beat all baseline repeats. Retest if a small difference affects the decision.

### If GPU time or memory is constrained

The 1.519× F+B speedup corresponds to 75.95% parallel efficiency. One GPU processes more tokens per GPU-second. At 8,192 tokens the F+B peak was 241.03 MiB per GPU versus 354.06 MiB on one GPU. Forward peaks were 160 versus 128 MiB, but Ulysses held an extra unused 16 MiB gradient tensor. Do not treat that gap as communication memory.

### When to collect new measurements

Above 8,192 tokens there is no matched pair. A separate Colab T4 completed 32,768 tokens, a lower bound on feasible length; numerical checks stopped at 2,048. Neither host established an out-of-memory limit. Rebenchmark for other shapes, dtypes or networks. No GPU data rank Ring Attention, DistFlashAttn or hybrid USP, or quantify communication overlap.

**Evidence:** Sections 3–6 of the accompanying report describe the Kaggle comparison and its limitations.
