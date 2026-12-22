# Long Sequence Attention Across GPUs

*A Comparative Study of Ring Attention, DistFlashAttn, DeepSpeed Ulysses, and Unified Sequence Parallelism*

**North South University · CSE598.1 · Project 05 · Version 1.2**

Nazmul Hasan Nazim (2527369) and Shafim Bin Hassan (2616393) · 22 December 2026

## Start here

Read `reports/final_report.pdf` (research paper) and `reports/decision_guide.pdf` (one-page recommendations). The paper covers work summary in Section 1, methodology in Sections 2–4, results in Sections 5–9 and future work in Section 10. Editable Word files and Markdown sources accompany the PDFs. The PDFs are the reference layout.

The measured comparison is FP16 attention on one versus two Kaggle Tesla T4s. The archive contains no performance results for Ring Attention, DistFlashAttn, hybrid USP, BF16, Nsight overlap or two-server Ethernet.

## Evidence collected on 22 December 2026

| UTC | Archive | Role |
| --- | --- | --- |
| 08:14:32 | Colab setup | Environment and dry run only |
| 08:44:02 | Colab baseline | Single-GPU series and FP32 checks |
| 09:29:28 | Kaggle incomplete | Audit only; excluded from performance summaries |
| 10:47:55 | Kaggle complete | Both sides of the speedup comparison |

## Verify the published results without a GPU

Extract the outer ZIP. Run these commands from the directory containing `reports`, `scripts` and `results`. Leave the four evidence ZIPs compressed. The first command uses the Python standard library only. The second is an optional integrity check on macOS (use `sha256sum -c` on Linux).

```bash
python3 scripts/verify_submission.py
shasum -a 256 -c SHA256SUMS
```

The verifier checks the original archive hashes, verifies each rank and iteration, deduplicates global steps, and compares medians, memory, all 14 speedups, paper Tables 2–5 and the guide ratios. Expect 540 Colab and 900 Kaggle steps (480 baseline and 420 distributed).

`reports/generated/submission_analysis.json` contains the archive paths, SHA-256 hashes and detailed statistics. The source rows identify [benchmark revision 92b4f248](https://github.com/nazndev/long-context-attention-benchmark/commit/92b4f2485a824597235bdd17c3c9d6b542a4a998). The included `src/` and `configs/` come from that revision. The report and verification tools are supplied in this ZIP, not in the measured benchmark commit.

## Replicate on GPU hardware

The [notebooks at d5669d5](https://github.com/nazndev/long-context-attention-benchmark/tree/d5669d5df14e6132a10521bbeae9602c5262a95f/notebooks) pin the measured implementation. Use notebooks 01 and 02 in separate Colab T4 sessions and the [Kaggle launcher](https://github.com/nazndev/long-context-attention-benchmark/blob/d5669d5df14e6132a10521bbeae9602c5262a95f/notebooks/03_kaggle_two_gpu.ipynb) on a Kaggle T4 pair. The initial Kaggle session wrote an 8,192-token correctness file but exited with SIGABRT and return code 1. The complete rerun used a 900-second correctness timeout. Record the package versions, GPU allocation and topology for each new run, and keep those results separate from the archived measurements.

## Optional CPU rebuild

Use a working copy of the extracted bundle. The commands overwrite generated outputs, so check `SHA256SUMS` first. Tested locally with Python 3.12.11, torch 2.15.0, Matplotlib 3.11.2, NumPy 2.5.5 and python-docx 1.2.0. Rendering PDF requires a current Chrome or Chromium with paged-media margin boxes; set `CHROME` to the executable path if not detected. Fonts and PDF metadata may vary by platform.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch matplotlib numpy python-docx pyyaml pandas pytest nbformat
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/build_submission_figures.py
.venv/bin/python scripts/verify_submission.py
.venv/bin/python scripts/build_submission_docx.py
.venv/bin/python scripts/build_submission_pdf.py
```

The figure script rebuilds the numerical JSON and all five paper figures from the archives. The verifier checks the rounded tables in the Markdown sources before rendering. It does not infer missing experiments or replace the original measurements. Do not install a CPU build of PyTorch over a working hosted CUDA installation.

## Optional benchmark regression tests

Two of the 144 tests check Git ancestry, which a ZIP does not preserve. For the 142 portable tests in this extraction, run:

```bash
.venv/bin/python -m pytest -k 'not test_current_checkout_contains_the_reviewed_commit and not test_readiness_requires_a_real_pytest_log'
```

For all 144 tests, use a full, non-shallow Git clone of the [repository](https://github.com/nazndev/long-context-attention-benchmark) at `d5669d5df14e6132a10521bbeae9602c5262a95f`. Install the project and dependencies there as above and run `.venv/bin/python -m pytest`. These tests are independent of the archive verifier and do not require CUDA.
