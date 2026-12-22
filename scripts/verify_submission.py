"""Run `python3 scripts/verify_submission.py` from a submission with its raw ZIPs.

Python 3.8+ standard library only. Read the first Kaggle attempt for its digest
if present; never include it in the measured results.
"""

import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, pstdev, quantiles
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SHA256 = {
    "phase1": "35b9bb2444451d8bf4d609c19476efa3c24297a17cbbed0336bb6d1b43d7a05a",
    "colab": "4132485b6825af9b47164d13805be1457d99b195f97add526ba5cedab353a6bc",
    "kaggle": "bdc7b9177cf5d88feb896ca1911fe4d5f1e1bc87e2fc985b6fa2e66b88e51eb3",
    "kaggle_incomplete_first_attempt": "9781b6bdd73067bc1c6fc6d5d0cbf9e9966e9651ce6c0ebedcb3add31e1f45a2",
}
PHASES = ("forward", "forward_backward")
REPEATS, ITERATIONS = range(3), range(10)
BASELINE = "single_gpu_sdpa"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_steps(path, limits):
    """Keep one entry per global step, with its contributing rank rows."""
    cells = defaultdict(lambda: defaultdict(dict))
    with ZipFile(path) as archive:
        for member in archive.infolist():
            if not member.filename.endswith(".jsonl"):
                continue
            with archive.open(member) as lines:
                for line in lines:
                    r = json.loads(line)
                    if r["iteration_kind"] == "warmup":
                        continue
                    require((r["iteration_kind"], r["origin"], r["status"]) ==
                            ("measured", "measured", "success"), "Unexpected measurement status")
                    key = r["method"], r["phase"], r["global_sequence_length"]
                    step = cells[key][r["repeat"], r["iteration"]]
                    require(r["rank"] not in step, f"{key}: duplicate rank for a step")
                    step[r["rank"]] = r

    expected = {(method, phase, 128 << i) for method, count in limits.items()
                for phase, i in product(PHASES, range(count))}
    require(cells.keys() == expected, f"{path.name}: unexpected measurement grid")
    return cells


def summarize(key, steps):
    method, phase, length = key
    world = 1 if method == BASELINE else 2
    require(steps.keys() == set(product(REPEATS, ITERATIONS)), f"{key}: wrong repeats/iterations")
    rates, times = [], []
    for repeat in REPEATS:
        throughput, seconds = [], []
        for iteration in ITERATIONS:
            ranks = steps[repeat, iteration]
            require(ranks.keys() == set(range(world)), f"{key}: incomplete rank set")
            t = ranks[0]["max_rank_step_seconds"]
            rate = ranks[0]["global_tokens_per_second"]
            require(t > 0 and rate > 0 and math.isclose(rate, length / t, rel_tol=1e-12),
                    f"{key}: invalid throughput")
            # The distributed maximum is rounded to float32.
            require(math.isclose(t, max(r["step_seconds"] for r in ranks.values()), rel_tol=1e-7),
                    f"{key}: incorrect maximum rank time")
            for r in ranks.values():
                require(r["world_size"] == world and r["global_tokens_per_second"] == rate
                        and r["max_rank_step_seconds"] == t, f"{key}: rank disagreement")
            throughput.append(rate)
            seconds.append(t)
        rates.append(median(throughput))
        times.append(median(seconds))

    # The published pooled quartiles use rank rows, not distinct global steps.
    rows = [row for ranks in steps.values() for row in ranks.values()]
    p25, p50, p75 = quantiles([r["global_tokens_per_second"] for r in rows], method="inclusive")
    metadata = ("origin", "method", "world_size", "dtype", "gpu_model", "torch_version",
                "git_commit", "sdpa_backend", "sdpa_backend_operator")
    result = {field: rows[0][field] for field in metadata}
    require(all(r[k] == result[k] for r in rows for k in metadata), f"{key}: mixed metadata")
    result.update(
        independent_repeats=len(rates), measured_rows=len(rows),
        repeat_median_tokens_per_second=rates,
        across_repeat_median_tokens_per_second=median(rates),
        across_repeat_min_tokens_per_second=min(rates),
        across_repeat_max_tokens_per_second=max(rates),
        across_repeat_cv=pstdev(rates) / mean(rates),
        pooled_median_tokens_per_second=p50, pooled_p25_tokens_per_second=p25,
        pooled_p75_tokens_per_second=p75, across_repeat_median_step_seconds=median(times),
        peak_allocated_mib=median(r["peak_allocated_mib"] for r in rows),
        peak_reserved_mib=median(r["peak_reserved_mib"] for r in rows),
    )
    return result


def compare(report, section, computed, length_field="global_sequence_length"):
    rows = report[section]
    published = {(r["phase"], r[length_field]): r for r in rows}
    require(len(rows) == len(published) and published.keys() == computed.keys(),
            f"{section}: missing, duplicate or unexpected cells")
    for key, fields in computed.items():
        for field, expected in fields.items():
            actual = published[key][field]
            match = (math.isclose(actual, expected, rel_tol=1e-12)
                     if isinstance(expected, float) else actual == expected)
            require(match, f"{section} {key}: mismatch in {field}")


def table(stem, number):
    text = (ROOT / "reports" / (stem + ".md")).read_text(encoding="utf-8")
    caption = f"**Table {number}.**"
    require(text.count(caption) == 1, f"{stem}: expected one caption for table {number}")
    block = text.split(caption)[1].split("\n\n", 2)[1]
    return [[cell.strip() for cell in line.strip("|").split("|")]
            for line in block.splitlines()[2:]]


def check_tables(paths, report, summaries, ratios):
    """Check rounded manuscript cells, not just the unrounded JSON."""
    with ZipFile(paths["kaggle"]) as archive:
        checks = [json.loads(archive.read(name)) for name in archive.namelist()
                  if "/correctness/" in name and name.endswith(".json")]
    checks.sort(key=lambda r: r["global_sequence_length"])
    require(len(checks) == 7 and checks == report["ulysses_correctness"], "Incorrect FP32 records")
    errors = []
    for r in checks:
        require(r["status"] == "success" and r["causal_check"] == "pass", "Failed validation")
        values = [r[k]["max_abs"] for k in ("output", "dQ", "dK", "dV")]
        values.append(r["output"]["relative_l2"])
        errors.append([f'{r["global_sequence_length"]:,}'] + [f"{x * 1000:.3f}" for x in values])
    require(table("final_report", 2) == errors, "Table 2: error mismatch")

    kaggle, colab, repeats = [], [], []
    for length in (128 << i for i in range(9)):
        row = [f"{length:,}"]
        single = [f"{length:,}"]
        for phase in PHASES:
            key = phase, length
            r = summaries["colab_measured"][key]
            single.extend([f'{r["across_repeat_median_tokens_per_second"]:,.0f}',
                           f'{r["across_repeat_median_step_seconds"] * 1000:,.3f}',
                           format(r["peak_allocated_mib"], ",.0f" if phase == "forward" else ",.2f")])
            if key not in ratios:
                continue
            p = ratios[key]
            row.extend([f'{p["baseline_tokens_per_second"]:,.0f}',
                        f'{p["ulysses_tokens_per_second"]:,.0f}', f'{p["speedup"]:.3f}'])
            if length == 8192 or (length == 4096 and phase == "forward_backward"):
                for source, label in (("baseline", "SDPA"), ("ulysses", "Ulysses")):
                    values = summaries[f"kaggle_{source}_measured"][key]["repeat_median_tokens_per_second"]
                    repeats.append([row[0], "F" if phase == "forward" else "F+B", label]
                                   + [f"{x:,.0f}" for x in values])
        colab.append(single)
        if len(row) > 1:
            kaggle.append(row)
    for number, expected in enumerate((kaggle, repeats, colab), 3):
        require(table("final_report", number) == expected, f"Table {number}: value mismatch")
    require([row[:3] for row in table("decision_guide", 1)] ==
            [[r[0], r[3], r[6]] for r in kaggle], "Decision guide: ratio mismatch")
    print("Verified paper Tables 2–5 and the decision guide ratios against archived records.")


def main():
    report = json.loads((ROOT / "reports/generated/submission_analysis.json").read_text())
    paths = {}
    for name, digest in SHA256.items():
        entry = report["archives"][name]
        path = ROOT / entry["path"]
        require(entry["sha256"] == digest, f"{name}: report digest differs from original")
        if name == "kaggle_incomplete_first_attempt" and not path.exists():
            print("Optional first Kaggle attempt absent; skipped.")
            continue
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{name}: SHA-256 mismatch")
        paths[name] = path
    print(f"SHA-256 verified for {len(paths)} archives.")

    colab = read_steps(paths["colab"], {BASELINE: 9})
    kaggle = read_steps(paths["kaggle"], {BASELINE: 8, "ulysses": 7})
    summaries = {}
    for section, cells, method in (("colab_measured", colab, BASELINE),
                                   ("kaggle_baseline_measured", kaggle, BASELINE),
                                   ("kaggle_ulysses_measured", kaggle, "ulysses")):
        summaries[section] = {key[1:]: summarize(key, steps) for key, steps in cells.items()
                              if key[0] == method}
        compare(report, section, summaries[section])
    for name, cells, expected in (("Colab", colab, 540), ("Kaggle", kaggle, 900)):
        count = sum(map(len, cells.values()))
        require(count == expected, f"{name}: wrong step count")
        print(f"{name}: {count} distinct measured global steps across {len(cells)} cells.")

    speedups = {}
    for key, ulysses in summaries["kaggle_ulysses_measured"].items():
        baseline = summaries["kaggle_baseline_measured"][key]
        pair = {"origin": "derived_from_measured"}
        for label, result in (("baseline", baseline), ("ulysses", ulysses)):
            pair[label + "_tokens_per_second"] = result["across_repeat_median_tokens_per_second"]
            pair[label + "_step_seconds"] = result["across_repeat_median_step_seconds"]
            pair[label + "_peak_allocated_mib"] = result["peak_allocated_mib"]
        ratio = pair["ulysses_tokens_per_second"] / pair["baseline_tokens_per_second"]
        speedups[key] = dict(pair, speedup=ratio, efficiency=ratio / 2)
    compare(report, "kaggle_speedup", speedups, "sequence_length")
    check_tables(paths, report, summaries, speedups)
    print(f"Verified {len(speedups)} Kaggle speedups (ratio of medians):")
    for (phase, length), pair in sorted(speedups.items()):
        if length >= 4096:
            print(f"  {phase} S={length}: {pair['speedup']:.6f}x")


if __name__ == "__main__":
    try:
        main()
    except (OSError, BadZipFile, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from None
