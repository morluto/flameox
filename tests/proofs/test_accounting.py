from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize(
    ("problem", "obligations"),
    [
        ("accounting", 6),
        ("recursive_attribution", 2),
        ("request_limits", 1),
        ("query_pagination", 2),
        ("scratch_files", 1),
        ("trace_window", 2),
        ("int96_range", 1),
        ("allocation_aliases", 2),
        ("perfetto_duration", 2),
        ("sanitizer_population", 2),
        ("provider_activation", 2),
        ("worker_output_budget", 5),
    ],
)
def test_accounting_has_no_counterexample(problem: str, obligations: int) -> None:
    solver = shutil.which("z3")
    if solver is None:
        pytest.skip("The integer accounting proofs require the Z3 executable")
    result = subprocess.run(
        [solver, str(Path(__file__).with_name(f"{problem}.smt2"))],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.splitlines() == ["unsat"] * obligations
