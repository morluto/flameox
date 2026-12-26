from __future__ import annotations

import cProfile
import gzip
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import pyperf
import pytest

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


def assert_worker_rejects_revision(
    runtime: AnalysisRuntime, operation: str, source: PathSource, revised: bytes
) -> None:
    path = Path(source.path)
    original = path.read_bytes()
    assert len(original) == len(revised) and original != revised
    dispatch = runtime.workers.run_typed_sync_session

    def revise_source(*args: Any, **kwargs: Any) -> Any:
        path.write_bytes(revised)
        return dispatch(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime.workers, "run_typed_sync_session", revise_source)
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [source], {})
    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
    assert failure.value.message == "The worker input changed after admission."
    path.write_bytes(original)


@pytest.mark.process
@pytest.mark.parametrize("format_name", ["pstats", "compute-sanitizer"])
def test_native_worker_rejects_a_same_length_revision_before_publishing(
    tmp_path: Path, format_name: str
) -> None:
    path = tmp_path / "native"
    if format_name == "pstats":
        profiler = cProfile.Profile()
        profiler.runcall(sum, range(10))
        profiler.dump_stats(str(path))
        operation = "rank_cpu_hotspots"
    else:
        path.write_bytes(
            b"<ComputeSanitizerOutput><record><kind>Race</kind></record></ComputeSanitizerOutput>"
        )
        operation = "inspect_sanitizer_failures"
    original = path.read_bytes() + b" "
    path.write_bytes(original)
    source = PathSource(path=str(path), format=format_name)
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        assert_worker_rejects_revision(runtime, operation, source, original[:-1] + b"\t")
        assert runtime.analyze(operation, [source], {})["blocks"][1]["rows"]


@pytest.mark.process
@pytest.mark.parametrize(
    ("encoding", "invalid_header"),
    [("samples", False), ("pyperf", False), ("pyperf-gzip", False), ("pyperf-gzip", True)],
)
def test_benchmark_worker_checks_the_admitted_bytes_before_reporting(
    tmp_path: Path, encoding: str, invalid_header: bool
) -> None:
    path = tmp_path / "native"
    count = 4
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
    source = PathSource(path=str(path), format=source_format)
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        assert_worker_rejects_revision(runtime, "summarize_benchmarks", source, revised)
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
