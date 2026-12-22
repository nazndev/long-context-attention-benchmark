"""Write paper tables from the Colab and Kaggle archives already in results/."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

from spbench.analysis import (
    analytical_cost_table,
    compare_correctness_errors,
    load_jsonl_tree,
    scaling_table,
    summarize_measured_grid,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
COLAB_ZIP = ROOT / "results" / "baseline_evidence_20261218T041600Z.zip"
KAGGLE_ROOT = ROOT / "results" / "kaggle_ulysses_v7" / "kaggle_two_gpu_evidence_20261218T044029Z"
OUT = ROOT / "reports" / "generated"


def _extract_colab(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(COLAB_ZIP) as archive:
        archive.extractall(destination)
    return destination


def _colab_correctness_from_notebook() -> list[dict]:
    notebook = json.loads((ROOT / "notebooks" / "02_colab_single_gpu_baseline.ipynb").read_text(encoding="utf-8"))
    rows = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("{'length':") and "'status': 'compared'" in line:
                    rows.append(ast.literal_eval(line))
    # Keep the first complete set of three lengths.
    unique = {}
    for row in rows:
        unique[int(row["length"])] = row
    return [unique[length] for length in sorted(unique)]


def main() -> int:
    extract_dir = ROOT / "results" / "processed" / "colab_baseline_20261218"
    _extract_colab(extract_dir)
    colab_rows = load_jsonl_tree(extract_dir / "results" / "raw" / "baseline")
    kaggle_rows = load_jsonl_tree(KAGGLE_ROOT / "raw")
    colab_summary = summarize_measured_grid(colab_rows)
    kaggle_summary = summarize_measured_grid(kaggle_rows)
    kaggle_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((KAGGLE_ROOT / "correctness").glob("*.json"))
    ]
    payload = {
        "colab_zip": str(COLAB_ZIP.relative_to(ROOT)),
        "kaggle_evidence": str(KAGGLE_ROOT.relative_to(ROOT)),
        "colab_measured": colab_summary,
        "kaggle_measured": kaggle_summary,
        "colab_scaling": scaling_table(colab_summary),
        "kaggle_scaling": scaling_table(kaggle_summary),
        "analytical_p2_fp16": analytical_cost_table([128, 256, 512, 1024, 2048, 4096, 8192, 16384]),
        "correctness_match": compare_correctness_errors(_colab_correctness_from_notebook(), kaggle_reports),
        "limits": [
            "Colab and Kaggle are different hosts and PyTorch builds, so their times are not a speedup pair.",
            "Kaggle lengths 128, 256, and 512 are the measured distributed pilot. Longer Kaggle lengths are not in this archive.",
            "FLOP and byte counts are analytical.",
        ],
    }
    write_json(OUT / "available_hardware_analysis.json", payload)
    print(json.dumps({"wrote": str(OUT / "available_hardware_analysis.json"), "colab_rows": len(colab_summary), "kaggle_rows": len(kaggle_summary)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
