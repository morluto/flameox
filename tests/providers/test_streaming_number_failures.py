from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


@pytest.mark.process
@pytest.mark.parametrize("kind", ["cpu", "heap"])
@settings(max_examples=5, deadline=None)
@given(exponent=st.integers(10**19, 10**20), negative=st.booleans())
@example(exponent=10**19, negative=False)
def test_v8_unrepresentable_native_number_reports_input_failure(
    kind: str, exponent: int, negative: bool
) -> None:
    profile = (
        {"nodes": [], "samples": []}
        if kind == "cpu"
        else {"head": {"id": 1, "callFrame": {}, "children": [], "selfSize": 0}, "samples": []}
    )
    suffix = "cpuprofile" if kind == "cpu" else "heapprofile"
    operation = "rank_cpu_hotspots" if kind == "cpu" else "rank_allocation_hotspots"
    native = json.dumps(profile)[:-1] + f',"metadata":1e{"-" if negative else ""}{exponent}}}'
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / f"profile.{suffix}"
        path.write_text(native)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(operation, [PathSource(path=str(path))], {})
            assert failure.value.code == "DECODE_FAILURE"
            assert failure.value.message.startswith("V8 profile input is malformed")
            assert "stderr" not in failure.value.details
        finally:
            runtime.close()
