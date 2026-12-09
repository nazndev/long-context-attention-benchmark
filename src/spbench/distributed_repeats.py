"""Sequential single-node orchestration for independent distributed runs."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spbench.config import load_config
from spbench.errors import BenchmarkError, InvalidConfiguration
from spbench.metrics import summarize_result_rows
from spbench.schema import empty_record, validate_record, write_jsonl


@dataclass(frozen=True)
class LauncherResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    cleanup_succeeded: bool = True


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


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_process_group(process_group_id: int, signal_number: int) -> bool:
    try:
        os.killpg(process_group_id, signal_number)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return True


def _wait_for_process_group_exit(process_group_id: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while _process_group_exists(process_group_id) and time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return not _process_group_exists(process_group_id)


def _terminate_process_tree(process: subprocess.Popen[str], grace_seconds: float) -> bool:
    if os.name != "posix":
        return False
    process_group_id = process.pid
    if not _signal_process_group(process_group_id, signal.SIGTERM):
        return False
    try:
        process.wait(timeout=max(grace_seconds, 0.1))
    except subprocess.TimeoutExpired:
        if not _signal_process_group(process_group_id, signal.SIGKILL):
            return False
        try:
            process.wait(timeout=max(grace_seconds, 0.1))
        except subprocess.TimeoutExpired:
            return False
    if not _wait_for_process_group_exit(process_group_id, grace_seconds):
        if not _signal_process_group(process_group_id, signal.SIGKILL):
            return False
        if not _wait_for_process_group_exit(process_group_id, grace_seconds):
            return False
    return process.poll() is not None and not _process_group_exists(process_group_id)


def _decode_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _run_launcher(
    command: list[str],
    timeout_seconds: float,
    cleanup_grace_seconds: float,
) -> LauncherResult:
    if os.name != "posix":
        raise OSError("safe torchrun process-tree cleanup requires a POSIX host")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return LauncherResult(process.returncode or 0, stdout, stderr)
    except subprocess.TimeoutExpired as timeout:
        cleanup_succeeded = _terminate_process_tree(process, cleanup_grace_seconds)
        try:
            stdout, stderr = process.communicate(timeout=max(cleanup_grace_seconds, 0.1))
        except subprocess.TimeoutExpired as cleanup_timeout:
            cleanup_succeeded = False
            _signal_process_group(process.pid, signal.SIGKILL)
            stdout = _decode_output(cleanup_timeout.output or timeout.output)
            stderr = _decode_output(cleanup_timeout.stderr or timeout.stderr)
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
        return LauncherResult(
            process.returncode if process.returncode is not None else -signal.SIGKILL,
            _decode_output(stdout),
            _decode_output(stderr),
            timed_out=True,
            cleanup_succeeded=cleanup_succeeded,
        )


def _read_rank_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise InvalidConfiguration("JSONL item must be an object")
                    validate_record(record)
                except (json.JSONDecodeError, InvalidConfiguration, TypeError, ValueError, OverflowError) as exc:
                    errors.append(f"line {line_number}: {exc}")
                    continue
                records.append(record)
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"file read error: {exc}")
    return records, errors


def _collect_rank_outputs(
    base: Path,
    world_size: int,
    run_id: str,
    repeat: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    candidate_files = _attempt_files(base)
    expected_paths = {
        rank: base.with_name(f"{base.stem}.rank{rank}{base.suffix}")
        for rank in range(world_size)
    }
    expected_names = {path.name for path in expected_paths.values()}
    candidate_ranks: dict[int, list[Path]] = {}
    reports: list[dict[str, Any]] = []
    accepted_rows: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    rank_pattern = re.compile(
        rf"^{re.escape(base.stem)}\.rank([0-9]+){re.escape(base.suffix)}$"
    )

    for path in candidate_files:
        match = rank_pattern.fullmatch(path.name)
        filename_rank = int(match.group(1)) if match else None
        file_errors: list[str] = []
        if path.name not in expected_names:
            file_errors.append("unexpected rank output filename")
        if filename_rank is None:
            file_errors.append("filename does not identify a rank")
        elif not 0 <= filename_rank < world_size:
            file_errors.append(f"rank {filename_rank} is outside world_size {world_size}")
        else:
            candidate_ranks.setdefault(filename_rank, []).append(path)

        file_records, parse_errors = _read_rank_file(path)
        file_errors.extend(parse_errors)
        accepted_file_rows = 0
        for record in file_records:
            row_errors = []
            if record.get("run_id") != run_id:
                row_errors.append("run_id does not match this repetition")
            row_repeat = record.get("repeat")
            if (
                isinstance(row_repeat, bool)
                or not isinstance(row_repeat, int)
                or row_repeat != repeat
            ):
                row_errors.append("repeat does not match this repetition")
            row_rank = record.get("rank")
            if (
                filename_rank is None
                or isinstance(row_rank, bool)
                or not isinstance(row_rank, int)
                or row_rank != filename_rank
            ):
                row_errors.append("rank does not match the output filename")
            row_world_size = record.get("world_size")
            if (
                isinstance(row_world_size, bool)
                or not isinstance(row_world_size, int)
                or row_world_size != world_size
            ):
                row_errors.append("world_size does not match this repetition")
            if row_errors:
                file_errors.extend(
                    f"record {record.get('iteration')!r}: {error}" for error in row_errors
                )
            else:
                accepted_rows.append(record)
                accepted_file_rows += 1
        reports.append(
            {
                "path": str(path),
                "filename_rank": filename_rank,
                "records_read": len(file_records),
                "records_accepted": accepted_file_rows,
                "errors": file_errors,
            }
        )
        validation_errors.extend(f"{path.name}: {error}" for error in file_errors)

    for rank, expected_path in expected_paths.items():
        if expected_path not in candidate_files:
            error = f"missing rank output file for rank {rank}: {expected_path.name}"
            validation_errors.append(error)
            reports.append(
                {
                    "path": str(expected_path),
                    "filename_rank": rank,
                    "records_read": 0,
                    "records_accepted": 0,
                    "errors": [error],
                }
            )
        rank_paths = candidate_ranks.get(rank, [])
        if len(rank_paths) > 1:
            error = f"duplicate rank output files for rank {rank}"
            validation_errors.append(error)
            for report in reports:
                if Path(report["path"]) in rank_paths:
                    report["errors"].append(error)
    return accepted_rows, reports, validation_errors


def _validate_attempt_completeness(
    rows: list[dict[str, Any]],
    *,
    run_id: str,
    repeat: int,
    world_size: int,
    measured_iterations: int,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    for rank in range(world_size):
        rank_rows = [row for row in rows if row.get("rank") == rank]
        measured_rows = [
            row
            for row in rank_rows
            if row.get("status") == "success" and row.get("iteration_kind") == "measured"
        ]
        if len(measured_rows) != measured_iterations:
            errors.append(
                f"rank {rank}: expected {measured_iterations} measured rows, got {len(measured_rows)}"
            )
        if any(row.get("measured_iterations") != measured_iterations for row in measured_rows):
            errors.append(f"rank {rank}: measured_iterations metadata is inconsistent")
        iterations = [row.get("iteration") for row in measured_rows]
        if (
            any(isinstance(index, bool) or not isinstance(index, int) for index in iterations)
            or len(set(iterations)) != len(iterations)
            or set(iterations) != set(range(measured_iterations))
        ):
            errors.append(f"rank {rank}: measured iteration indices are incomplete or duplicated")
        if len(rank_rows) != len(measured_rows):
            errors.append(f"rank {rank}: output contains a failed or non-measured row")

    summaries, withheld = summarize_result_rows(rows)
    if withheld:
        errors.append(f"summary validation withheld {len(withheld)} row(s)")
    if (
        len(summaries) != 1
        or summaries[0].get("run_ids") != [run_id]
        or summaries[0].get("repeat_count") != 1
    ):
        errors.append("result rows do not form one complete, consistent repetition")
    if any(row.get("repeat") != repeat for row in rows):
        errors.append("rank output contains a mismatched repeat index")
    return not errors, errors, summaries


def run_repetitions(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    repetitions = int(config["independent_repeats"])
    world_size = int(args.nproc_per_node)
    if world_size < 2:
        raise ValueError("--nproc-per-node must be at least 2 for distributed repetitions")
    if os.name != "posix":
        raise ValueError("distributed repetition orchestration requires POSIX process-group cleanup")

    sweep_id = str(uuid.uuid4())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    process_group_timeout = int(config["process_group_timeout_seconds"])
    orchestration_timeout = float(args.orchestration_timeout_seconds)
    cleanup_grace = float(args.cleanup_grace_seconds)
    if orchestration_timeout <= 0 or cleanup_grace <= 0:
        raise ValueError("orchestration timeout and cleanup grace must be positive")
    all_records: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    run_ids = [str(uuid.uuid4()) for _ in range(repetitions)]
    stop_after_cleanup_failure = False

    for repeat in range(repetitions):
        run_id = run_ids[repeat]
        if stop_after_cleanup_failure:
            runs.append(
                {
                    "run_id": run_id,
                    "repeat": repeat,
                    "returncode": None,
                    "status": "not_started",
                    "reason": "previous timeout cleanup could not be confirmed; refusing overlapping GPU work",
                    "rank_outputs": [],
                    "file_reports": [],
                    "validation_errors": [],
                    "failure_output": None,
                    "timed_out": False,
                    "cleanup_succeeded": False,
                    "stderr_tail": "",
                    "stdout_tail": "",
                }
            )
            continue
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
            str(process_group_timeout),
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
            launcher = _run_launcher(command, orchestration_timeout, cleanup_grace)
        except OSError as exc:
            launcher = LauncherResult(127, "", str(exc))
        rank_files = _attempt_files(base_output)
        rows, file_reports, output_errors = _collect_rank_outputs(
            base_output,
            world_size,
            run_id,
            repeat,
        )
        complete, completeness_errors, _attempt_summaries = _validate_attempt_completeness(
            rows,
            run_id=run_id,
            repeat=repeat,
            world_size=world_size,
            measured_iterations=int(config["measured_iterations"]),
        )
        validation_errors = output_errors + completeness_errors
        if not rank_files:
            validation_errors.append("torchrun produced no rank output files")

        if launcher.timed_out:
            validation_errors.insert(
                0,
                f"orchestration timeout after {orchestration_timeout:g} seconds",
            )
        if launcher.returncode != 0:
            validation_errors.insert(0, f"torchrun exited with status {launcher.returncode}")
        if not launcher.cleanup_succeeded:
            validation_errors.insert(0, "could not confirm complete torchrun process-tree cleanup")
            stop_after_cleanup_failure = True

        succeeded = (
            launcher.returncode == 0
            and not launcher.timed_out
            and launcher.cleanup_succeeded
            and complete
            and not validation_errors
        )
        all_records.extend(rows)
        failure_output = None
        if succeeded:
            outcome = "success"
        else:
            outcome = "failed" if launcher.returncode != 0 or launcher.timed_out else "incomplete"
            failure_reason = "; ".join(validation_errors) or "attempt failed completeness validation"
            failure = _failure_record(
                run_id=run_id,
                repeat=repeat,
                world_size=world_size,
                method=args.method,
                phase=args.phase,
                reason=failure_reason[-2000:],
            )
            failure_path = base_output.with_name(f"{base_output.stem}.launcher{base_output.suffix}")
            write_jsonl(failure_path, [failure])
            all_records.append(failure)
            failure_output = str(failure_path)

        runs.append(
            {
                "run_id": run_id,
                "repeat": repeat,
                "returncode": launcher.returncode,
                "status": outcome,
                "rank_outputs": [str(path) for path in rank_files],
                "file_reports": file_reports,
                "validation_errors": validation_errors,
                "failure_output": failure_output,
                "timed_out": launcher.timed_out,
                "cleanup_succeeded": launcher.cleanup_succeeded,
                "stderr_tail": launcher.stderr[-1000:],
                "stdout_tail": launcher.stdout[-1000:],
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
        "orchestration_timeout_seconds": orchestration_timeout,
        "cleanup_grace_seconds": cleanup_grace,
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
    parser.add_argument("--orchestration-timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--cleanup-grace-seconds", type=float, default=5.0)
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
