from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize(
    ("problem", "verdicts"),
    [
        ("accounting", ["unsat"] * 6),
        ("recursive_attribution", ["unsat"] * 2),
        ("request_limits", ["unsat"]),
        ("query_pagination", ["unsat"] * 2),
        ("capture_limit_receipt", ["sat", "sat", "unsat", "unsat", "unsat"]),
        ("rescue_lookup", ["sat", "sat", "unsat", "unsat", "unsat"]),
        ("console_retention", ["sat", "unsat", "unsat", "unsat", "sat", "unsat"]),
        ("session_close", ["sat", "unsat", "unsat", "unsat", "unsat"]),
        ("collector_publication", ["sat", "sat", "unsat", "unsat", "unsat"]),
        ("capture_release", ["sat", "unsat", "unsat", "unsat", "sat", "unsat", "unsat"]),
        ("replay_admission", ["sat", "unsat", "unsat", "unsat"]),
        ("profiler_cleanup", ["sat", "unsat", "unsat", "unsat"]),
        ("rescue_parent", ["sat", "sat", "unsat", "unsat", "unsat"]),
        ("scratch_files", ["unsat"]),
        ("capture_output_lookup", ["sat", "unsat", "unsat", "unsat"]),
        ("native_output_receipt", ["sat", "unsat", "unsat", "unsat"]),
        ("native_input", ["unsat"] * 4 + ["sat", "unsat", "unsat"]),
        ("capture_source_ownership", ["sat", "unsat", "unsat", "unsat"]),
        ("native_source_lookup", ["sat", "unsat", "unsat", "unsat"]),
        ("native_source_inventory", ["sat", "unsat", "unsat", "unsat"]),
        ("repository_publication", ["sat", "unsat", "unsat", "unsat", "sat", "unsat", "unsat"]),
        ("repository_read", ["sat", "sat", "unsat", "unsat"]),
        ("evidence_materialization", ["sat", "unsat", "unsat"]),
        ("rescue_publication", ["sat", "unsat", "unsat", "unsat"]),
        ("nvbench_device_identity", ["sat", "unsat", "unsat", "sat", "unsat"]),
        ("converter_inventory_bound", ["sat", "unsat", "unsat"]),
        ("trace_window", ["unsat"] * 2),
        ("analysis_source_mapping", ["sat", "unsat", "unsat"]),
        ("int96_range", ["unsat"]),
        ("allocation_aliases", ["unsat"] * 2),
        ("perfetto_duration", ["unsat"] * 2),
        ("sanitizer_population", ["unsat"] * 2),
        ("worker_output_budget", ["unsat"] * 7 + ["sat", "unsat", "unsat"]),
        ("worker_input_rejection", ["sat", "unsat", "unsat", "sat", "unsat"]),
        ("native_decoder_invocation", ["sat", "sat", "unsat", "unsat", "unsat", "sat"]),
        ("conversion_pagination", ["sat", "sat", "unsat", "unsat", "sat"]),
        ("conversion_cache_admission", ["sat", "unsat", "unsat"]),
        ("converter_workspace", ["sat", "unsat", "unsat", "unsat", "sat", "unsat"]),
        ("provider_activation", ["unsat"] * 2),
        ("process_group_settlement", ["sat", "sat", "unsat", "sat", "unsat"]),
        ("process_signal_denial", ["sat", "unsat", "unsat", "sat", "sat", "unsat"]),
        ("process_population", ["sat", "sat", "unsat", "unsat", "sat", "unsat", "sat", "unsat"]),
        ("writable_tree", ["sat", "unsat", "sat"]),
        ("scratch_commitment", ["unsat"] * 4),
        ("writable_admission", ["sat", "unsat", "unsat"]),
        ("writable_settlement", ["sat", "unsat", "unsat", "sat", "unsat"]),
        ("baseline_ownership", ["sat", "unsat", "unsat", "sat"]),
        ("client_config_creation", ["sat", "unsat", "unsat", "unsat", "sat"]),
        ("client_config_selection", ["sat", "unsat", "unsat"]),
        ("cooperating_publication", ["sat", "unsat", "sat"]),
        ("publication_directory", ["sat", "unsat", "unsat", "sat", "unsat"]),
        ("perfetto_process_group", ["sat", "unsat", "unsat"]),
        ("benchmark_fork_lock", ["sat", "unsat", "unsat"]),
        ("torch_duration", ["unsat"] * 3),
    ],
)
def test_model_verdicts_match(problem: str, verdicts: list[str]) -> None:
    solver = shutil.which("z3")
    if solver is None:
        pytest.skip("The model checks require the Z3 executable")
    result = subprocess.run(
        [solver, str(Path(__file__).with_name(f"{problem}.smt2"))],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.splitlines() == verdicts
