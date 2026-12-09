"""Sequential single-node orchestration for independent distributed runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from spbench.config import load_config
from spbench.errors import BenchmarkError, InvalidConfiguration
from spbench.metrics import summarize_result_rows
from spbench.schema import empty_record, read_jsonl, write_jsonl


def _failure_record(
    *,
    run_id: str,
    repeat: int,
    world_size: int,
    method: str,
    phase: str,
    reason: str,
) -> dict[str, Any]:
    record = empty_record()
    record.update(
        {
            "run_id": run_id,
            "status": "failed",
            "error_reason": reason,
            "method": method,
            "phase": phase,
            "world_size": world_size,
            "rank": None,
            "repeat": repeat,
            "iteration_kind": "attempt",
            "origin": "measured",
        }
    )
    return record


def _attempt_files(base: Path) -> list[Path]:
    return sorted(base.parent.glob(f"{base.stem}.rank*{base.suffix}"))


def _run_complete(rows: list[dict[str, Any]]) -> bool:
    summaries, withheld = summarize_result_rows(rows)
    return bool(summaries) and not withheld


def run_repetitions(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    repetitions = int(config["independent_repeats"])
    world_size = int(args.nproc_per_node)
    if world_size < 2:
        raise ValueError("--nproc-per-node must be at least 2 for distributed repetitions")

    sweep_id = str(uuid.uuid4())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timeout_seconds = int(config["process_group_timeout_seconds"])
    all_records: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []

    for repeat in range(repetitions):
        run_id = str(uuid.uuid4())
        base_output = output_dir / f"distributed_{sweep_id}_repeat{repeat:02d}.jsonl"
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            "-m",
            "spbench.benchmark",
            "--config",
            args.config,
            "--method",
            args.method,
            "--seq-len",
            str(args.seq_len),
            "--phase",
            args.phase,
            "--timeout-seconds",
            str(timeout_seconds),
            "--repeat-index",
            str(repeat),
            "--run-id",
            run_id,
            "--output",
            str(base_output),
        ]
        if args.variant is not None:
            command.extend(["--variant", args.variant])
        if args.ulysses_degree is not None:
            command.extend(["--ulysses-degree", str(args.ulysses_degree)])
        if args.ring_degree is not None:
            command.extend(["--ring-degree", str(args.ring_degree)])
        if args.placement is not None:
            command.extend(["--placement", args.placement])

        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
            returncode, stderr, stdout = completed.returncode, completed.stderr, completed.stdout
        except OSError as exc:
            returncode = 127
            stderr = str(exc)
            stdout = ""
        rank_files = _attempt_files(base_output)
        try:
            rows = [row for path in rank_files for row in read_jsonl(path)]
            read_error = None
        except (OSError, json.JSONDecodeError, InvalidConfiguration) as exc:
            rows = []
            read_error = f"could not validate rank output: {exc}"
        if returncode != 0 or read_error is not None:
            failure = _failure_record(
                run_id=run_id,
                repeat=repeat,
                world_size=world_size,
                method=args.method,
                phase=args.phase,
                reason=read_error or stderr[-1000:] or f"torchrun exited {returncode}",
            )
            failure_path = base_output.with_name(f"{base_output.stem}.launcher{base_output.suffix}")
            write_jsonl(failure_path, [failure])
            rows.append(failure)
            all_records.extend(rows)
            outcome = "failed"
            failure_output = str(failure_path)
        elif not rows:
            failure = _failure_record(
                run_id=run_id,
                repeat=repeat,
                world_size=world_size,
                method=args.method,
                phase=args.phase,
                reason="torchrun exited successfully without rank result files",
            )
            failure_path = base_output.with_name(f"{base_output.stem}.launcher{base_output.suffix}")
            write_jsonl(failure_path, [failure])
            rows.append(failure)
            all_records.extend(rows)
            outcome = "failed"
            failure_output = str(failure_path)
        else:
            all_records.extend(rows)
            complete = _run_complete(rows)
            outcome = "success" if complete else "incomplete"
            failure_output = None

        runs.append(
            {
                "run_id": run_id,
                "repeat": repeat,
                "returncode": returncode,
                "status": outcome,
                "rank_outputs": [str(path) for path in rank_files],
                "failure_output": failure_output,
                "stderr_tail": stderr[-1000:],
                "stdout_tail": stdout[-1000:],
            }
        )

    summaries, withheld = summarize_result_rows(all_records)
    manifest = {
        "kind": "distributed_repetition_manifest",
        "measured": bool(summaries),
        "sweep_id": sweep_id,
        "launcher_mode": "single_node_sequential",
        "configured_independent_repeats": repetitions,
        "nproc_per_node": world_size,
        "runs": runs,
        "run_summaries": summaries,
        "withheld_rows": len(withheld),
    }
    manifest_path = output_dir / f"distributed_manifest_{sweep_id}.json"
    manifest["manifest_path"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run configured independent distributed repetitions sequentially on one node."
    )
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--nproc-per-node", type=int, required=True)
    parser.add_argument("--method", required=True, choices=["ring", "distflashattn", "ulysses", "usp"])
    parser.add_argument("--variant", default=None)
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--phase", required=True, choices=["forward", "forward_backward"])
    parser.add_argument("--ulysses-degree", type=int, default=None)
    parser.add_argument("--ring-degree", type=int, default=None)
    parser.add_argument("--placement", default="ulysses_low")
    parser.add_argument("--output-dir", default="results/raw/distributed")
    args = parser.parse_args(argv)
    try:
        manifest = run_repetitions(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({key: manifest[key] for key in ("manifest_path", "runs", "withheld_rows")}, indent=2))
    return 0 if all(run["status"] == "success" for run in manifest["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
