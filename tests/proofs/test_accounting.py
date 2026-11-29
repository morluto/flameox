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
        ("accounting", ["unsat"] * 6),
        ("recursive_attribution", ["unsat"] * 2),
        ("request_limits", ["unsat"] * 1),
        ("query_pagination", ["unsat"] * 2),
        ("scratch_files", ["unsat"] * 1),
        ("native_input", ["unsat"] * 4),
        ("trace_window", ["unsat"] * 2),
        ("int96_range", ["unsat"] * 1),
        ("allocation_aliases", ["unsat"] * 2),
        ("perfetto_duration", ["unsat"] * 2),
        ("sanitizer_population", ["unsat"] * 2),
        ("native_decoder_invocation", ["sat", "sat", "unsat", "unsat", "unsat", "sat"]),
        ("conversion_pagination", ["sat", "sat", "unsat", "unsat", "sat"]),
        ("conversion_cache_admission", ["sat", "unsat", "unsat"]),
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
