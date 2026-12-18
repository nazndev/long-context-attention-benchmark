"""Classify the matrix, or launch an explicitly authorized pilot.

The default remains a dry run. ``--execute`` does not run unless ``--authorize``
is also present, and it refuses a selection larger than ``--max-launches``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from spbench.cases import expand_matrix
from spbench.config import load_config
from spbench.dependencies import probe_dependencies
from spbench.hardware import detect_hardware, hypothetical_server_hardware

DISTRIBUTED_METHODS = {"ring", "distflashattn", "ulysses", "usp"}


def build_matrix(config_path: str, include_hypothetical: bool) -> list[dict]:
    config = load_config(config_path)
    hardware = detect_hardware()
    dependencies = probe_dependencies()
    cases = expand_matrix(config, hardware, dependencies)
    if include_hypothetical:
        assumed = {
            name: True
            for name in dependencies
            if name != "distflashattn_license_approved"
        }
        assumed["distflashattn_license_approved"] = bool(
            dependencies.get("distflashattn_license_approved", False)
        )
        hypothetical = expand_matrix(config, hypothetical_server_hardware(), assumed)
        cases.extend(case for case in hypothetical if case.status == "hypothetical")
    return [case.to_dict() for case in cases]


def classify_process_result(returncode: int, stderr: str, timed_out: bool) -> str:
    """Classify one launched process. This does not invent a CUDA result."""

    if timed_out:
        return "timeout"
    lowered = stderr.lower()
    if returncode != 0 and ("out of memory" in lowered or "cuda error: out of memory" in lowered or "cuda_oom" in lowered):
        return "oom"
    if returncode == 0:
        return "success"
    return "unrelated_failure"


def capacity_from_outcomes(length_outcomes: list[tuple[int, str]]) -> dict[str, Any]:
    successes = [length for length, outcome in length_outcomes if outcome == "success"]
    ooms = [length for length, outcome in length_outcomes if outcome == "oom"]
    return {
        "largest_successful_length": max(successes) if successes else None,
        "first_verified_oom_length": min(ooms) if ooms else None,
        "censored": not ooms,
        "maximum_length_claimed": False,
    }


def next_progressive_length(lengths: list[int], outcomes: dict[int, str]) -> int | None:
    """Next length to try. Stop after an OOM, timeout, or unrelated failure."""

    ordered = sorted(lengths)
    for length in ordered:
        outcome = outcomes.get(length)
        if outcome is None:
            previous = [item for item in ordered if item < length]
            if previous and outcomes.get(previous[-1]) != "success":
                return None
            return length
        if outcome != "success":
            return None
    return None


def case_key(row: dict[str, Any], repeat: int) -> str:
    return "|".join(
        str(row.get(name))
        for name in ("method", "variant", "phase", "global_sequence_length", "world_size", "placement", "topology")
    ) + f"|repeat={repeat}"


def repetition_directories(root: str | Path, repeats: int) -> list[Path]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    base = Path(root)
    return [base / f"repeat-{index}" for index in range(repeats)]


def collect_rank_outputs(directory: str | Path, world_size: int) -> dict[str, Any]:
    """A multi-rank run is complete only when every rank file is present."""

    root = Path(directory)
    missing = []
    paths = {}
    for rank in range(world_size):
        matches = sorted(root.glob(f"*rank{rank}.jsonl"))
        if len(matches) != 1:
            missing.append(rank)
        else:
            paths[str(rank)] = str(matches[0])
    return {"complete": not missing, "missing_ranks": missing, "paths": paths}


def terminate_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def torchrun_command(
    *,
    nproc: int,
    method: str,
    seq_len: int,
    phase: str,
    extra: list[str],
    output: str,
    nnodes: int = 1,
    node_rank: int = 0,
    master_addr: str | None = None,
    master_port: str | None = None,
) -> list[str]:
    if nnodes > 1 and not master_addr:
        raise ValueError("multi-node launch needs a master address that was read from the server, not invented here")
    command = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={nproc}"]
    if nnodes > 1:
        command.extend([
            "--nnodes",
            str(nnodes),
            "--node-rank",
            str(node_rank),
            "--master-addr",
            str(master_addr),
        ])
        if master_port:
            command.extend(["--master-port", master_port])
    else:
        command.append("--standalone")
    command.extend([
        "-m",
        "spbench.benchmark",
        "--method",
        method,
        "--seq-len",
        str(seq_len),
        "--phase",
        phase,
        "--output",
        output,
        *extra,
    ])
    return command


def _selected_cases(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = []
    for row in rows:
        if row.get("status") != "planned" or row.get("method") not in DISTRIBUTED_METHODS:
            continue
        if args.method and row.get("method") != args.method:
            continue
        if args.variant and row.get("variant") != args.variant:
            continue
        if args.placement and row.get("placement") != args.placement:
            continue
        if args.seq_len and int(row.get("global_sequence_length") or 0) != args.seq_len:
            continue
        if args.phase and row.get("phase") != args.phase:
            continue
        if args.world_size and int(row.get("world_size") or 0) != args.world_size:
            continue
        selected.append(row)
    return selected


def _execute(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    if not args.authorize:
        print("Refusing to launch. Pass --authorize with a single-case or progressive pilot.")
        return 2
    if args.nnodes > 1 and not args.allow_multi_node:
        print("Refusing a multi-node launch without --allow-multi-node and a real master address.")
        return 2
    selected = _selected_cases(rows, args)
    if args.progressive:
        outcomes: dict[int, str] = {}
        lengths = sorted({int(row["global_sequence_length"]) for row in selected})
        keep = []
        for row in selected:
            nxt = next_progressive_length(lengths, outcomes)
            if nxt is None or int(row["global_sequence_length"]) != nxt:
                continue
            keep.append(row)
            outcomes[nxt] = "selected"
        selected = keep
    if len(selected) > args.max_launches:
        print(
            f"Refusing to launch {len(selected)} cases. --max-launches is {args.max_launches}. "
            "Narrow the pilot. The full matrix is not started automatically."
        )
        return 2
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    prior: dict[str, Any] = {}
    if args.resume and destination.is_file():
        prior = json.loads(destination.read_text(encoding="utf-8"))
    completed = {item["key"]: item for item in prior.get("launches", []) if item.get("outcome") == "success"}
    launches = []
    for row in selected:
        for repeat, directory in enumerate(repetition_directories(destination.parent / destination.stem, args.repeats)):
            key = case_key(row, repeat)
            if key in completed:
                launches.append(completed[key])
                continue
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"{row['method']}_{row['phase']}_seq{row['global_sequence_length']}.jsonl"
            try:
                command = torchrun_command(
                    nproc=int(row["world_size"]),
                    method=str(row["method"]),
                    seq_len=int(row["global_sequence_length"]),
                    phase=str(row["phase"]),
                    extra=_extra_args(row),
                    output=str(output),
                    nnodes=args.nnodes,
                    node_rank=args.node_rank,
                    master_addr=args.master_addr,
                    master_port=args.master_port,
                )
            except ValueError as exc:
                print(str(exc))
                return 2
            timed_out = False
            try:
                completed_process = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout_seconds,
                )
                returncode = completed_process.returncode
                stderr = completed_process.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                returncode = 124
                stderr = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            outcome = classify_process_result(returncode, stderr, timed_out)
            collection = collect_rank_outputs(directory, int(row["world_size"]))
            launches.append({
                "key": key,
                "method": row["method"],
                "phase": row["phase"],
                "global_sequence_length": row["global_sequence_length"],
                "world_size": row["world_size"],
                "placement": row.get("placement"),
                "directory": str(directory),
                "returncode": returncode,
                "outcome": outcome,
                "rank_outputs_complete": collection["complete"],
                "missing_ranks": collection["missing_ranks"],
            })
    outcomes_for_capacity = [
        (int(item["global_sequence_length"]), str(item["outcome"]))
        for item in launches
    ]
    payload = {
        "kind": "authorized_pilot",
        "measured": False,
        "launched_automatically": False,
        "launches": launches,
        "capacity": capacity_from_outcomes(outcomes_for_capacity),
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(destination), "launches": len(launches)}, indent=2))
    return 0 if all(item["outcome"] == "success" for item in launches) else 1 if launches else 0


def _extra_args(row: dict[str, Any]) -> list[str]:
    extra = []
    if row.get("variant"):
        extra.extend(["--variant", str(row["variant"])])
    if row.get("ulysses_degree"):
        extra.extend(["--ulysses-degree", str(row["ulysses_degree"])])
    if row.get("ring_degree"):
        extra.extend(["--ring-degree", str(row["ring_degree"])])
    if row.get("placement"):
        extra.extend(["--placement", str(row["placement"])])
    return extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify the Project 05 experiment matrix.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--include-hypothetical-plan", action="store_true")
    parser.add_argument("--output", default="results/processed/dry_run_matrix.json")
    parser.add_argument("--method", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--placement", default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--phase", default=None)
    parser.add_argument("--world-size", type=int, default=None)
    parser.add_argument("--max-launches", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--progressive", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--master-port", default=None)
    parser.add_argument("--allow-multi-node", action="store_true")
    args = parser.parse_args(argv)
    if args.execute:
        rows = build_matrix(args.config, False)
        return _execute(args, rows)
    if not args.dry_run:
        print(
            "Refusing to launch the matrix. Use --dry-run to classify cases. "
            "An authorized pilot is --execute --authorize with --max-launches."
        )
        return 2
    rows = build_matrix(args.config, args.include_hypothetical_plan)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "dry_run_plan",
        "measured": False,
        "counts": counts,
        "cases": rows,
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(destination), "counts": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
