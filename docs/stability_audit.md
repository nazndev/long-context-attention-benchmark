# Benchmark stability audit

Audit baseline: branch `fix/benchmark-validation-and-reproducibility`, based on
`origin/main` at `e1fe6bf`. The existing CPU suite passed before changes. No
distributed GPU experiment was run during this audit.

## Confirmed defects

- `hardware.detect_hardware()` labels PyTorch's
  `torch.cuda.is_bf16_supported()` result as hardware capability. In the
  installed PyTorch 2.15.0, that API defaults to `including_emulation=True`.
  The saved T4 output therefore says `bf16_hardware: true` for compute
  capability 7.5 while the baseline correctly selects FP16.
- The SDPA probe treats a call that returns without raising as proof of the
  chosen backend. The saved T4 output explicitly warns that memory-efficient
  attention was runtime-disabled and not used, yet records
  `pytorch_sdpa_mem_efficient`. The probe does not inspect profiler/operator
  evidence; if scoped-backend support is unavailable it uses unscoped SDPA.
- `independent_repeats: 3` is required by config validation but is not used by
  the baseline sweep. Each phase/length gets one process, result rows hardcode
  `repeat: 0`, and warmup timings are discarded.
- Non-OOM baseline exceptions escape the worker without a JSONL failure row.
  The manifest keeps only a short stderr tail. The schema validates individual
  rows but does not validate that every rank in a distributed run succeeded.
  Notebook 04 plots successful rows without checking rank completeness.
- Measured plots group too few comparison dimensions and plot individual rows
  directly; they do not produce repetition-level medians and dispersion or
  separate single-GPU and distributed comparisons.
- The DistFlashAttn adapter reports ready when `lightseq_async_attn` imports,
  even though the audited upstream checkout has no license file. The
  dependency probe also imports it without an approval gate.
- The notebooks use immutable pins that do not match the current branch tip;
  setup fetches `main` and then checks out the older hash. README and notebook
  pin statements also disagree. `scripts/build_notebooks.py` duplicates the
  old pin.
- README says there are no GPU measurements, although the repository contains
  the measured Tesla T4 FP16 baseline and the associated evidence archive.
  Historical notebook output additionally overstates backend verification.

## Potential defects / limits to retain

- No CUDA device is available locally, so actual SDPA backend dispatch,
  GPU-specific BF16 behavior, kernel failures, and memory effects cannot be
  validated here. Any profiler result must be described at the operator level
  unless kernel-level evidence is actually available.
- The distributed worker emits per-rank files. A process failure can leave
  successful-looking files from other ranks; aggregation must withhold
  incomplete runs rather than infer an all-rank success.
- Existing T4 timings are historical measurements, but their exact SDPA
  backend is not established by the saved warnings. Preserve the archive and
  do not relabel those rows as a verified efficient-kernel run.
- LightSeq remains blocked absent explicit licensing approval; no permission
  can be inferred from package importability or the paper's license.

## Already-correct behavior

- The single-GPU baseline already chooses FP16 for compute capability 7.5 and
  keeps dtype in the result. The defect is the ambiguous BF16 metadata and the
  separate distributed check that trusts PyTorch's emulation-inclusive API.
- Global-token throughput uses batch size times global sequence length divided
  by the step time; the distributed worker takes an all-reduced maximum step
  time across ranks before computing throughput.
- Warmups precede measured iterations, and peak CUDA memory stats are reset
  after warmup. Forward and forward-plus-backward are separate phases.
- OOM is explicitly recorded and a completed length grid is censored rather
  than called a hardware maximum.
- CPU schedule implementations are distinct from timed upstream adapters;
  the benchmark refuses CPU fallback. LightSeq kernels are not vendored and
  the Colab bootstrap does not install optional upstream attention packages.

## Resolution status

- BF16 metadata now separates native hardware capability, PyTorch BF16
  operation support, and selected benchmark dtype. The T4 case uses FP16 even
  if PyTorch reports emulated BF16 support.
- SDPA selection now uses scoped backends and requires the expected
  profiler-visible ATen dispatch operator on the exact benchmark shape. Failed
  candidates are retained in diagnostics; unsupported dispatch blocks timing,
  while an explicitly verified non-Flash backend is recorded as a fallback.
  This is operator-level evidence, not a claim about a specific CUDA kernel.
- The baseline reads `independent_repeats`, gives each subprocess a unique run
  ID, records warmups separately, preserves failed/OOM rows, and summarizes
  run medians, p95, and variability without combining mismatched configurations.
- Rank aggregation requires every rank and iteration, uses the maximum step
  time and per-GPU memory maxima, and withholds incomplete or inconsistent
  groups. Plots separate single-GPU and distributed results and retain dtype,
  GPU, backend, topology, phase, workload, and source provenance boundaries.
- Colab setup uses immutable source commit
  `0930053f128229254d8b4609429c83e6ea1313fe` and verifies the checked-out
  `HEAD`; saved historical notebook outputs are unchanged and remain explicitly
  unverified for their exact SDPA backend.
- DistFlashAttn remains blocked unless an explicit approval flag and reference
  are supplied. No LightSeq code or kernel was copied.

CPU tests, syntax checks, notebook validation, configuration validation, and
dry-run checks were run after these changes. No GPU execution was performed
locally, and no new GPU measurement was generated.
