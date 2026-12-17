# Result schema

Current records use schema version 2 from `spbench.schema`. Version 1 rows still load. A successful version 2 row names `iteration_kind` as `measured` or `warmup`, a positive `measured_iterations`, an in-range `iteration`, a `run_id`, and a positive step time. Throughput must match `batch_size * global_sequence_length / max_rank_step_seconds`.

Blocked and failed rows leave timing and memory fields null. Zero is not a stand-in.

Single-GPU SDPA success rows also name the profiler-checked SDPA operator. Distributed rows leave that operator null.

`origin` is `measured` for a completed GPU step, `blocker` for a refused launch, and `analytical` for pair-count checks. Plots under `results/figures/measured` accept only measured successes.
