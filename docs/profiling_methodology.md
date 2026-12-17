# Profiling methodology

Ordinary timing runs do not include Nsight. A profile starts only after the same configuration has returned 0 without the profiler.

The command is built by `spbench.profiling.build_nsys_command`: `nsys profile --trace=cuda,nvtx,nccl --cuda-trace-scope=process-tree`. The output path is unique per host.

Overlap uses `overlap_fraction`: the intersection of the union of compute intervals and the union of communication intervals, divided by the communication-union duration. If the communication duration is 0 or the intervals are missing, the fraction is null. Exposed communication is the communication duration minus the overlap, when both exist.

Profiled runs stay out of the throughput table.
