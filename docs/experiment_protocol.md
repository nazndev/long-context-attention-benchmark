# Experiment protocol

The workload in `configs/benchmark.yaml` stays the comparison definition: batch 1, 32 heads, head dimension 64, hidden size 2048, causal attention, dropout 0, bf16. FP16 is a separate labeled run. It is not written into a bf16 table.

Sequence lengths in that file are the initial grid. The last length is not a capacity result unless a run confirms out-of-memory or records a censored stop.

Throughput uses the slowest rank's step time and counts global tokens once. Warmup steps are outside the measured rows. Input generation and process-group creation are outside the step. Ulysses, USP, and DistFlashAttn initialization that can be reused is done once per process in `_prepared_forward`.

A row with `origin=measured` and `status=success` is the only input to a research plot. Blocked, failed, and missing ranks stay out of the curve.

Overlap is computed only from device intervals. Null means the trace was not classified. Iterations inside one process are not independent repetitions.

CPU schedules and the zigzag pair-count figure are analytical. They are not GPU kernel times.
