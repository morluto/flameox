from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.optional
@pytest.mark.process
def test_integer_accounting_has_no_counterexample() -> None:
    solver = shutil.which("z3")
    if solver is None:
        pytest.skip("The integer accounting proofs require the Z3 executable")
    result = subprocess.run(
        [solver, str(Path(__file__).with_name("accounting.smt2"))],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.splitlines() == ["unsat", "unsat", "unsat"]
