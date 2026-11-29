from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize(
    ("problem", "expected_verdicts"),
    [
        ("accounting", ["unsat"] * 5),
        ("request_limits", ["unsat"] * 1),
        ("query_pagination", ["unsat"] * 2),
        ("scratch_files", ["unsat"] * 1),
        ("trace_window", ["unsat"] * 2),
        ("allocation_aliases", ["unsat"] * 2),
        ("sanitizer_population", ["unsat"] * 2),
        ("process_group_settlement", ["sat", "sat", "unsat", "sat", "unsat"]),
        ("process_signal_denial", ["sat", "unsat", "unsat", "sat"]),
        ("process_population", ["sat", "sat", "unsat", "unsat", "sat", "unsat", "sat", "unsat"]),
        ("writable_tree", ["sat", "unsat", "sat"]),
        ("scratch_commitment", ["unsat"] * 4),
        ("writable_admission", ["sat", "unsat", "unsat"]),
        ("writable_settlement", ["sat", "unsat", "unsat", "sat", "unsat"]),
        ("baseline_ownership", ["sat", "unsat", "unsat", "sat"]),
    ],
)
def test_model_verdicts_match(problem: str, expected_verdicts: list[str]) -> None:
    solver = shutil.which("z3")
    if solver is None:
        pytest.skip("The formal models require the Z3 executable")
    result = subprocess.run(
        [solver, str(Path(__file__).with_name(f"{problem}.smt2"))],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.splitlines() == expected_verdicts
