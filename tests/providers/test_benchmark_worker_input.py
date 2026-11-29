from __future__ import annotations

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyperf
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


@pytest.mark.process
@pytest.mark.parametrize(
    ("encoding", "invalid_header"),
    [("samples", False), ("pyperf", False), ("pyperf-gzip", False), ("pyperf-gzip", True)],
)
@settings(max_examples=5, deadline=None)
@given(count=st.integers(1, 50))
@example(count=4)
def test_benchmark_worker_checks_the_admitted_bytes_before_reporting(
    encoding: str, invalid_header: bool, count: int
) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "native"
        if encoding == "samples":
            source_format = "samples"
            payload = {
                "schema_version": "flameox.benchmark-samples.v1",
                "producer": "test",
                "benchmarks": [
                    {
                        "name": "work",
                        "unit": "count",
                        "measurement_clock": "host_monotonic",
                        "synchronization": "not_required",
                        "samples": [count],
                    }
                ],
            }
            written = json.dumps(payload).encode()
        else:
            source_format = "pyperf"
            run = pyperf.Run([count], metadata={"name": "work", "loops": 1, "unit": "integer"})
            pyperf.BenchmarkSuite([pyperf.Benchmark([run])]).dump(str(path))
            written = path.read_bytes()

        if encoding == "pyperf-gzip":
            original = gzip.compress(written, mtime=0)
            if invalid_header:
                revised = original[:2] + b"\x00" + original[3:]
            else:
                # A timestamp revision leaves the decoded benchmark unchanged.
                revised = original[:4] + b"\x01" + original[5:]
        else:
            original = written + b" "
            revised = written + b"\t"

        path.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        dispatch = runtime.workers.run_typed_sync_session

        def revise_source(*args: Any, **kwargs: Any) -> Any:
            path.write_bytes(revised)
            return dispatch(*args, **kwargs)

        try:
            source = PathSource(path=str(path), format=source_format)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.workers, "run_typed_sync_session", revise_source)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_benchmarks", [source], {})
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            assert failure.value.message == "The worker input changed after admission."

            for payload_bytes in (original, revised):
                path.write_bytes(payload_bytes)
                if invalid_header and payload_bytes == revised:
                    with pytest.raises(RuntimeFailure) as malformed:
                        runtime.analyze("summarize_benchmarks", [source], {})
                    assert malformed.value.code == "DECODE_FAILURE"
                    continue
                result = runtime.analyze("summarize_benchmarks", [source], {})
                (row,) = result["blocks"][1]["rows"]
                assert row["benchmark"] == "work"
                assert row["value_int"] == count
        finally:
            runtime.close()
