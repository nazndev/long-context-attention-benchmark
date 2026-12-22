"""Build submission tables and figures from the 22 December 2026 evidence archives.

Measured curves use origin=measured and status=success only. Analytical
byte and pair counts are never drawn as GPU timings.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from submission_layout import plot_method_layouts

from spbench.analysis import (
    analytical_cost_table,
    compare_correctness_errors,
    load_jsonl_tree,
    measured_success_rows,
    scaling_table,
    summarize_measured_grid,
    write_json,
)
from spbench.work_model import contiguous_rank_pairs, query_owned_pairs

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures" / "submission"
OUT = ROOT / "reports" / "generated"

COLAB_ZIP = ROOT / "results" / "baseline_evidence_20261222T084402Z.zip"
PHASE1_ZIP = ROOT / "results" / "phase1_evidence_20261222T081432Z.zip"
KAGGLE_ZIP = (
    ROOT
    / "results"
    / "kaggle_ulysses_20261222_rerun"
    / "kaggle_two_gpu_evidence_20261222T104755Z.zip"
)
KAGGLE_FIRST_ZIP = (
    ROOT / "results" / "kaggle_ulysses_20261222" / "kaggle_two_gpu_evidence_20261222T092928Z.zip"
)

# Colorblind-safe palette.
BLUE = "#0072B2"
ORANGE = "#B64D00"
VERMILLION = "#D55E00"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(destination)
    return destination


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    for ax in fig.axes:
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if ax.get_xscale() == "log":
            ticks = sorted({int(x) for line in ax.lines for x in line.get_xdata()})
            ax.set_xticks(ticks, [str(x) if x < 1024 else f"{x // 1024}k" for x in ticks])
            ax.set_xlabel("Global sequence length (k = 1,024)")
        ax.set_ylim(bottom=0)
    fig.savefig(path)
    plt.close(fig)
    return path


def series(summaries: list[dict], phase: str) -> list[dict]:
    return sorted(
        [row for row in summaries if row["phase"] == phase],
        key=lambda row: row["global_sequence_length"],
    )


def plot_throughput(summaries: list[dict], title: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for phase, color, marker, label in (
        ("forward", BLUE, "o", "Forward"),
        ("forward_backward", ORANGE, "s", "Forward + backward"),
    ):
        rows = series(summaries, phase)
        xs = [row["global_sequence_length"] for row in rows]
        ys = [row["across_repeat_median_tokens_per_second"] for row in rows]
        yerr_low = [
            row["across_repeat_median_tokens_per_second"] - row["across_repeat_min_tokens_per_second"]
            for row in rows
        ]
        yerr_high = [
            row["across_repeat_max_tokens_per_second"] - row["across_repeat_median_tokens_per_second"]
            for row in rows
        ]
        ax.errorbar(
            xs,
            ys,
            yerr=[yerr_low, yerr_high],
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=6,
            capsize=3,
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Global sequence length")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    save(fig, name)


def plot_kaggle_comparison(base: list[dict], ulysses: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharex=True)
    fig.subplots_adjust(wspace=0.28)
    for ax, phase, title in (
        (axes[0], "forward", "Forward"),
        (axes[1], "forward_backward", "Forward + backward"),
    ):
        b = series(base, phase)
        u = [row for row in series(ulysses, phase)]
        ax.errorbar(
            [row["global_sequence_length"] for row in b],
            [row["across_repeat_median_tokens_per_second"] for row in b],
            yerr=[
                [
                    row["across_repeat_median_tokens_per_second"] - row["across_repeat_min_tokens_per_second"]
                    for row in b
                ],
                [
                    row["across_repeat_max_tokens_per_second"] - row["across_repeat_median_tokens_per_second"]
                    for row in b
                ],
            ],
            color=BLUE,
            marker="o",
            linewidth=1.8,
            capsize=3,
            label="SDPA (1 GPU)",
        )
        ax.errorbar(
            [row["global_sequence_length"] for row in u],
            [row["across_repeat_median_tokens_per_second"] for row in u],
            yerr=[
                [
                    row["across_repeat_median_tokens_per_second"] - row["across_repeat_min_tokens_per_second"]
                    for row in u
                ],
                [
                    row["across_repeat_max_tokens_per_second"] - row["across_repeat_median_tokens_per_second"]
                    for row in u
                ],
            ],
            color=VERMILLION,
            marker="s",
            linewidth=1.8,
            capsize=3,
            label="Ulysses (2 GPUs)",
        )
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel("Global sequence length")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Global tokens/s")
    axes[1].set_ylabel("Global tokens/s")
    fig.tight_layout()
    save(fig, "fig08_kaggle_same_machine_throughput.png")


def plot_kaggle_memory(base: list[dict], ulysses: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharex=True)
    fig.subplots_adjust(wspace=0.28)
    for ax, phase, title in (
        (axes[0], "forward", "Forward"),
        (axes[1], "forward_backward", "Forward + backward"),
    ):
        b = [row for row in series(base, phase) if row["global_sequence_length"] <= 8192]
        u = series(ulysses, phase)
        ax.plot(
            [row["global_sequence_length"] for row in b],
            [row["peak_allocated_mib"] for row in b],
            color=BLUE,
            marker="o",
            linewidth=1.8,
            label="SDPA (1 GPU)",
        )
        ax.plot(
            [row["global_sequence_length"] for row in u],
            [row["peak_allocated_mib"] for row in u],
            color=VERMILLION,
            marker="s",
            linewidth=1.8,
            label="Ulysses (2 GPUs)",
        )
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel("Global sequence length")
        ax.set_ylabel("Peak allocated memory (MiB)")
        ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig10_kaggle_memory.png")


def plot_causal_imbalance() -> None:
    ranks = list(range(8))
    contiguous = contiguous_rank_pairs(1024, 8)
    zigzag = [query_owned_pairs(1024, 8, rank, "zigzag") for rank in ranks]
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    ax.plot(ranks, contiguous, color=BLUE, marker="o", linewidth=1.8, label="Contiguous placement")
    ax.plot(ranks, zigzag, color=ORANGE, marker="s", linewidth=1.8, label="Zigzag placement")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Valid causal pairs per head and batch")
    ax.set_xticks(ranks)
    ax.legend(frameon=False)
    save(fig, "fig04_causal_imbalance.png")


def speedup_table(base: list[dict], ulysses: list[dict]) -> list[dict]:
    base_map = {(row["phase"], row["global_sequence_length"]): row for row in base}
    rows = []
    for row in ulysses:
        key = (row["phase"], row["global_sequence_length"])
        baseline = base_map[key]
        speedup = (
            row["across_repeat_median_tokens_per_second"]
            / baseline["across_repeat_median_tokens_per_second"]
        )
        rows.append(
            {
                "origin": "derived_from_measured",
                "phase": row["phase"],
                "sequence_length": row["global_sequence_length"],
                "baseline_tokens_per_second": baseline["across_repeat_median_tokens_per_second"],
                "ulysses_tokens_per_second": row["across_repeat_median_tokens_per_second"],
                "baseline_step_seconds": baseline["across_repeat_median_step_seconds"],
                "ulysses_step_seconds": row["across_repeat_median_step_seconds"],
                "speedup": speedup,
                "efficiency": speedup / 2.0,
                "baseline_peak_allocated_mib": baseline["peak_allocated_mib"],
                "ulysses_peak_allocated_mib": row["peak_allocated_mib"],
                "note": "Same Kaggle machine, FP16, Tesla T4. Speedup is Ulysses throughput divided by the one-GPU baseline.",
            }
        )
    return rows


def rank_memory(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[float]] = {}
    for row in measured_success_rows(rows):
        key = (row["phase"], int(row["global_sequence_length"]), int(row["rank"]))
        grouped.setdefault(key, []).append(float(row["peak_allocated_mib"]))
    table = []
    for (phase, length, rank), values in sorted(grouped.items()):
        table.append(
            {
                "phase": phase,
                "sequence_length": length,
                "rank": rank,
                "peak_allocated_mib_median": median(values),
            }
        )
    return table


def build(work: Path) -> int:
    extract(COLAB_ZIP, work / "colab")
    kaggle_root = extract(KAGGLE_ZIP, work / "kaggle")
    kaggle_dir = next(kaggle_root.glob("kaggle_two_gpu_evidence_*"))

    colab_rows = load_jsonl_tree(work / "colab" / "results" / "raw" / "baseline")
    kaggle_base_rows = load_jsonl_tree(kaggle_dir / "single_gpu_baseline")
    kaggle_uly_rows = load_jsonl_tree(kaggle_dir / "raw")
    def summarize(rows):
        # Exclude the benchmark's legacy F+B FLOP proxy and utilization fields.
        return [
            {k: v for k, v in record.items() if not k.startswith("analytical_") and k != "note"}
            for record in summarize_measured_grid(rows)
        ]

    colab_summary = summarize(colab_rows)
    kaggle_base_summary = summarize(kaggle_base_rows)
    kaggle_uly_summary = summarize(kaggle_uly_rows)
    colab_correctness = json.loads(
        (work / "colab" / "results" / "processed" / "colab_correctness.json").read_text(encoding="utf-8")
    )
    ulysses_correctness = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((kaggle_dir / "correctness").glob("*.json"))
    ]
    ulysses_correctness.sort(key=lambda row: row["global_sequence_length"])
    speedups = speedup_table(kaggle_base_summary, kaggle_uly_summary)

    FIG.mkdir(parents=True, exist_ok=True)
    plot_method_layouts(FIG / "fig01_method_layouts.png")
    plot_causal_imbalance()
    plot_throughput(
        colab_summary,
        "",
        "Global tokens/s",
        "fig07_colab_throughput.png",
    )
    plot_kaggle_comparison(kaggle_base_summary, kaggle_uly_summary)
    plot_kaggle_memory(kaggle_base_summary, kaggle_uly_summary)
    payload = {
        "date": "2026-12-22",
        "source_commit": "92b4f2485a824597235bdd17c3c9d6b542a4a998",
        "notebook_commit": "d5669d5df14e6132a10521bbeae9602c5262a95f",
        "archives": {
            "phase1": {"path": str(PHASE1_ZIP.relative_to(ROOT)), "sha256": sha256(PHASE1_ZIP)},
            "colab": {"path": str(COLAB_ZIP.relative_to(ROOT)), "sha256": sha256(COLAB_ZIP)},
            "kaggle": {"path": str(KAGGLE_ZIP.relative_to(ROOT)), "sha256": sha256(KAGGLE_ZIP)},
            "kaggle_incomplete_first_attempt": {
                "path": str(KAGGLE_FIRST_ZIP.relative_to(ROOT)),
                "sha256": sha256(KAGGLE_FIRST_ZIP),
            },
        },
        "colab_measured": colab_summary,
        "kaggle_baseline_measured": kaggle_base_summary,
        "kaggle_ulysses_measured": kaggle_uly_summary,
        "colab_scaling": scaling_table(colab_summary),
        "kaggle_baseline_scaling": scaling_table(kaggle_base_summary),
        "kaggle_ulysses_scaling": scaling_table(kaggle_uly_summary),
        "kaggle_speedup": speedups,
        "ulysses_rank_memory": rank_memory(kaggle_uly_rows),
        "analytical_p2_fp16": analytical_cost_table(
            [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768], world_size=2
        ),
        "analytical_p8_s1024": analytical_cost_table([1024], world_size=8),
        "correctness_match": compare_correctness_errors(colab_correctness, ulysses_correctness),
        "colab_correctness": colab_correctness,
        "ulysses_correctness": ulysses_correctness,
        "limits": [
            "Colab and Kaggle are different hosts and PyTorch builds, so their times are not a speedup pair.",
            "The Kaggle speedup uses the same-machine single-GPU baseline.",
            "Ulysses includes shard validation; its SDPA operator field reflects only a probe.",
            "Ulysses forward allocations include an unused output gradient.",
            "Only Colab lengths through 2048 and Ulysses through 8192 have FP32 records.",
            "Pair counts and payload volumes are analytical.",
            "Ring Attention, DistFlashAttn, USP, Nsight overlap, and two-server 100 Gb Ethernet were not measured.",
        ],
    }
    write_json(OUT / "submission_analysis.json", payload)
    print(json.dumps({"figures": str(FIG), "analysis": str(OUT / "submission_analysis.json")}, indent=2))
    return 0


def main() -> int:
    style()
    with TemporaryDirectory() as work:
        return build(Path(work))


if __name__ == "__main__":
    raise SystemExit(main())
