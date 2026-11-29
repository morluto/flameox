from __future__ import annotations

import cProfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


@pytest.mark.process
@pytest.mark.parametrize("format_name", ["pstats", "compute-sanitizer"])
@settings(max_examples=5, deadline=None)
@given(padding=st.integers(1, 64))
def test_native_worker_rejects_a_same_length_revision_before_publishing(
    format_name: str, padding: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "native"
        if format_name == "pstats":
            profiler = cProfile.Profile()
            profiler.runcall(sum, range(padding))
            profiler.dump_stats(str(path))
            operation = "rank_cpu_hotspots"
        else:
            path.write_bytes(
                b"<ComputeSanitizerOutput><record><kind>Race</kind>"
                b"</record></ComputeSanitizerOutput>"
            )
            operation = "inspect_sanitizer_failures"
        original = path.read_bytes() + b" " * padding
        path.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        dispatch = runtime.workers.run_typed_sync_session

        def revise_source(*args: Any, **kwargs: Any) -> Any:
            path.write_bytes(original[:-1] + b"\t")
            return dispatch(*args, **kwargs)

        try:
            source = PathSource(path=str(path), format=format_name)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.workers, "run_typed_sync_session", revise_source)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, [source], {})
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            assert failure.value.message == "The worker input changed after admission."
            path.write_bytes(original)
            result = runtime.analyze(operation, [source], {})
            assert result["blocks"][1]["rows"]
        finally:
            runtime.close()
