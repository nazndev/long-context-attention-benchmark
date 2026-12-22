"""Contracts for the Colab single-GPU path. These do not time a GPU."""

import json
import re
from pathlib import Path

from spbench.baseline import PHASES, capacity_from_attempts, sweep_commands
from spbench.provenance import git_commit, torch_was_preserved
from scripts.make_colab_package import should_pack


def test_torch_guard_rejects_a_replaced_or_missing_install():
    assert torch_was_preserved(("2.15.0", "12.4"), ("2.15.0", "12.4"))
    assert not torch_was_preserved(("2.15.0", "12.4"), ("2.16.0", "12.4"))
    assert not torch_was_preserved(("2.15.0", "12.4"), ("2.15.0", None))
    assert not torch_was_preserved((None, None), ("2.15.0", None))


def test_sweep_commands_cover_both_phases_separately():
    commands = sweep_commands("configs/benchmark.yaml", "results/raw/baseline", [1024, 2048])
    rendered = [" ".join(command) for command in commands]
    assert len(rendered) == 4
    assert any("--phase forward " in command and "--seq-len 1024" in command for command in rendered)
    assert any("--phase forward_backward " in command and "--seq-len 2048" in command for command in rendered)
    assert set(PHASES) == {"forward", "forward_backward"}


def test_capacity_summary_does_not_promote_a_censored_bound():
    finished = capacity_from_attempts(
        "forward",
        [{"sequence_length": 1024, "returncode": 0}, {"sequence_length": 2048, "returncode": 0}],
        "ready",
    )
    assert finished["capacity_class"] == "censored"
    assert finished["last_success_length"] == 2048
    assert finished["first_confirmed_oom_length"] is None
    assert finished["tested_upper_bound"] == 2048
    assert finished["maximum_length_claimed"] is False
    oom = capacity_from_attempts(
        "forward_backward",
        [{"sequence_length": 1024, "returncode": 0}, {"sequence_length": 2048, "returncode": 3}],
        "ready",
    )
    assert oom["capacity_class"] == "oom_confirmed"
    assert oom["last_success_length"] == 1024
    assert oom["first_confirmed_oom_length"] == 2048


def test_git_commit_is_absent_or_a_full_hash():
    commit = git_commit()
    if commit is None:
        return
    assert len(commit) == 40
    int(commit, 16)


def test_colab_package_omits_internal_and_cpu_lock_files():
    assert not should_pack("CSE598_Project_05_Colab_Research_Plan_v3.yml")
    assert not should_pack("requirements-cpu-dev.txt")
    assert not should_pack(".venv/lib/python3.12/site-packages/torch/__init__.py")
    assert not should_pack("results/raw/baseline/baseline_manifest.json")
    assert should_pack("src/spbench/baseline.py")
    assert should_pack("notebooks/02_colab_single_gpu_baseline.ipynb")
    assert should_pack("configs/benchmark.yaml")
    assert should_pack("STATUS.md")


def test_colab_notebooks_use_one_verified_immutable_source_pin():
    notebook_paths = [
        Path("notebooks/01_colab_setup_and_preliminary.ipynb"),
        Path("notebooks/02_colab_single_gpu_baseline.ipynb"),
        Path("notebooks/03_distributed_gpu_experiments.ipynb"),
        Path("notebooks/03_kaggle_two_gpu.ipynb"),
        Path("notebooks/04_results_and_decision_guide.ipynb"),
    ]
    assert all(path.is_file() for path in notebook_paths)
    pins = set()
    for path in notebook_paths:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
        config = next(source for source in sources if "REPO_COMMIT =" in source)
        pin = re.search(r'REPO_COMMIT = "([0-9a-f]{40})"', config)
        assert pin is not None, path
        pins.add(pin.group(1))
        bootstrap = next(source for source in sources if '"fetch"' in source)
        assert '["git", "fetch", "origin"]' in bootstrap
        assert "rev-parse" in bootstrap and "checked_out != REPO_COMMIT" in bootstrap
        assert '["git", "fetch", "origin", "main"]' not in bootstrap
    assert len(pins) == 1
    generator = Path("scripts/build_notebooks.py").read_text(encoding="utf-8")
    generator_pin = re.search(r'REPO_COMMIT = "([0-9a-f]{40})"', generator)
    assert generator_pin is not None
    assert pins == {generator_pin.group(1)}


def test_distributed_notebook_checks_dependency_aware_launch_gate():
    notebook = json.loads(Path("notebooks/03_distributed_gpu_experiments.ipynb").read_text())
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    launch_cell = next(source for source in sources if "NCCL launch permitted for Ring" in source)
    worker_cell = next(source for source in sources if "Skipped torchrun" in source)
    assert "if not launch:" in worker_cell
    assert 'dependencies.get("ring_flash_attn", False)' in launch_cell
