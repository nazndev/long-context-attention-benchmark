"""Figure writers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spbench.errors import PlotDataError
from spbench.metrics import summarize_result_rows


def _is_measured_path(path: Path) -> bool:
    parts = path.resolve().parts
    return "measured" in parts and "figures" in parts


def _require_measured(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    if _is_measured_path(path):
        if frame.empty or "origin" not in frame.columns or not (frame["origin"] == "measured").all():
            raise PlotDataError("measured figures require origin='measured' on every row")
        if not (frame["status"] == "success").all():
            raise PlotDataError("measured figures cannot contain unsuccessful rows; withhold them instead of plotting zeros")
    return frame


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_analytical_causal_imbalance(frame: pd.DataFrame, path: str | Path) -> dict[str, int]:
    """Bar chart of query-owned causal pairs. The frame is analytical, not timed."""

    destination = Path(path)
    if _is_measured_path(destination):
        raise PlotDataError("analytical imbalance cannot be written into the measured figure directory")
    if frame.empty or not (frame["origin"] == "analytical").all():
        raise PlotDataError("analytical imbalance plot requires origin='analytical'")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for label, group in frame.groupby("layout"):
        axis.plot(group["rank"], group["valid_causal_pairs"], marker="o", label=label)
    axis.set_xlabel("Rank")
    axis.set_ylabel("Valid causal pairs per head and batch")
    axis.set_title("Analytical causal imbalance (not a GPU measurement)")
    axis.legend()
    _save(figure, destination)
    return {"plotted": int(len(frame)), "withheld": 0}


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    success = frame[frame["status"] == "success"].copy()
    withheld = frame[frame["status"] != "success"].copy()
    return success, withheld


def _phase_title(base: str, frame: pd.DataFrame) -> str:
    if "phase" in frame.columns and frame["phase"].nunique() == 1:
        return f"{base} ({frame['phase'].iloc[0]})"
    return base


def _plot_data(frame: pd.DataFrame, destination: Path) -> tuple[pd.DataFrame, int]:
    if frame.empty:
        return frame.copy(), 0
    success, _failed = _split(frame)
    if success.empty:
        return success, len(frame)
    _require_measured(success, destination)
    summaries, withheld = summarize_result_rows(frame.to_dict(orient="records"))
    summary_frame = pd.DataFrame(summaries)
    if not summary_frame.empty:
        _require_measured(summary_frame, destination)
    return summary_frame, len(withheld)


def _comparison_columns(frame: pd.DataFrame) -> list[str]:
    return [
        name
        for name in (
            "method",
            "variant",
            "dtype",
            "selected_benchmark_dtype",
            "gpu_model",
            "gpu_memory_mib",
            "gpu_architecture",
            "compute_capability",
            "bf16_native_hardware",
            "bf16_pytorch_supported",
            "sdpa_backend",
            "sdpa_backend_verification",
            "sdpa_backend_operator",
            "topology",
            "nodes",
            "world_size",
            "verified_transport",
            "ulysses_degree",
            "ring_degree",
            "placement",
            "attention_backend",
            "gpu_uuid",
            "phase",
            "batch_size",
            "heads",
            "head_dim",
            "causal",
            "seed",
            "git_commit",
            "source_tree_sha256",
            "config_sha256",
            "dependency_versions",
            "torch_version",
            "torch_cuda_build",
            "cuda_runtime_version",
            "cuda_driver_version",
            "nccl_version",
            "upstream_commits",
            "environment_id",
        )
        if name in frame.columns
    ]


def _groupable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for name in ("dependency_versions", "upstream_commits"):
        if name in result.columns:
            result[name] = result[name].map(
                lambda value: hashlib.sha256(
                    json.dumps(value, sort_keys=True).encode()
                ).hexdigest()
                if isinstance(value, (dict, list))
                else value
            )
    return result


def _group_label(key) -> str:
    parts = key if isinstance(key, tuple) else (key,)
    labels = []
    for part in parts:
        if isinstance(part, str) and len(part) == 64 and all(character in "0123456789abcdef" for character in part):
            part = part[:8]
        labels.append(str(part))
    return " / ".join(labels)


def plot_throughput(frame: pd.DataFrame, path: str | Path) -> dict[str, int]:
    destination = Path(path)
    summary, withheld = _plot_data(frame, destination)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if not summary.empty:
        groupable = _groupable_frame(summary)
        columns = _comparison_columns(groupable)
        groups = groupable.groupby(columns, dropna=False) if columns else [(("single_gpu_sdpa",), groupable)]
        for key, group in groups:
            ordered = group.sort_values("global_sequence_length")
            label = _group_label(key)
            axis.plot(
                ordered["global_sequence_length"],
                ordered["global_tokens_per_second"],
                marker="o",
                label=label,
            )
            if {"throughput_p25", "throughput_p75"}.issubset(ordered.columns):
                axis.fill_between(
                    ordered["global_sequence_length"],
                    ordered["throughput_p25"],
                    ordered["throughput_p75"],
                    alpha=0.16,
                )
    axis.set_xlabel("Global sequence length (tokens)")
    axis.set_ylabel("Throughput (global tokens / s)")
    axis.set_title(_phase_title("Measured median throughput (shaded: variability)", summary))
    if not summary.empty:
        axis.legend()
    _save(figure, destination)
    return {"plotted": int(len(summary)), "withheld": int(withheld)}


def plot_memory(frame: pd.DataFrame, path: str | Path) -> dict[str, int]:
    destination = Path(path)
    summary, withheld = _plot_data(frame, destination)
    if "peak_allocated_mib" not in summary.columns:
        withheld += len(summary)
        summary = summary.iloc[0:0]
    else:
        missing_memory = summary["peak_allocated_mib"].isna()
        withheld += int(missing_memory.sum())
        summary = summary.loc[~missing_memory].copy()
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if not summary.empty:
        groupable = _groupable_frame(summary)
        columns = _comparison_columns(groupable)
        groups = groupable.groupby(columns, dropna=False) if columns else [(("single_gpu_sdpa",), groupable)]
        for key, group in groups:
            ordered = group.sort_values("global_sequence_length")
            label = _group_label(key)
            axis.plot(
                ordered["global_sequence_length"],
                ordered["peak_allocated_mib"],
                marker="o",
                label=f"{label} allocated",
            )
            if "peak_reserved_mib" in ordered:
                axis.plot(
                    ordered["global_sequence_length"],
                    ordered["peak_reserved_mib"],
                    marker="x",
                    linestyle="--",
                    label=f"{label} reserved",
                )
            for value, lower, upper in (
                ("peak_allocated_mib", "peak_allocated_mib_p25", "peak_allocated_mib_p75"),
                ("peak_reserved_mib", "peak_reserved_mib_p25", "peak_reserved_mib_p75"),
            ):
                if {lower, upper}.issubset(ordered.columns):
                    axis.fill_between(
                        ordered["global_sequence_length"],
                        ordered[lower],
                        ordered[upper],
                        alpha=0.12,
                    )
    axis.set_xlabel("Global sequence length (tokens)")
    axis.set_ylabel("Maximum per-GPU memory (MiB)")
    axis.set_title(_phase_title("Measured median peak GPU memory (shaded: variability)", summary))
    if not summary.empty:
        axis.legend()
    _save(figure, destination)
    return {"plotted": int(len(summary)), "withheld": int(withheld)}


def plot_strong_scaling(frame: pd.DataFrame, path: str | Path) -> dict[str, int]:
    destination = Path(path)
    summary, withheld = _plot_data(frame, destination)
    if "scaling_efficiency" not in summary.columns:
        withheld += len(summary)
        summary = summary.iloc[0:0]
    else:
        missing_efficiency = summary["scaling_efficiency"].isna()
        withheld += int(missing_efficiency.sum())
        summary = summary.loc[~missing_efficiency].copy()
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if not summary.empty and "scaling_efficiency" in summary.columns:
        groupable = _groupable_frame(summary)
        columns = [name for name in _comparison_columns(groupable) if name != "world_size"]
        for key, group in groupable.groupby(columns, dropna=False):
            ordered = group.sort_values("world_size")
            axis.plot(ordered["world_size"], ordered["scaling_efficiency"], marker="o", label=_group_label(key))
    axis.set_xlabel("GPU count")
    axis.set_ylabel("Strong-scaling efficiency")
    axis.set_title("Measured strong scaling at fixed global length")
    if not summary.empty:
        axis.legend()
    _save(figure, destination)
    return {"plotted": int(len(summary)), "withheld": int(withheld)}


def plot_category_bars(frame: pd.DataFrame, path: str | Path, value: str, ylabel: str, title: str) -> dict[str, int]:
    destination = Path(path)
    summary, withheld = _plot_data(frame, destination)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    if not summary.empty:
        labels = summary["label"].astype(str).tolist()
        axis.bar(labels, summary[value])
        axis.tick_params(axis="x", rotation=30)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    _save(figure, destination)
    return {"plotted": int(len(summary)), "withheld": int(withheld)}
