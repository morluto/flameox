from __future__ import annotations

import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flameox.execution import ProcessExecutionError
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure


@pytest.mark.process
@pytest.mark.parametrize("exporter", ["xcrun", "nsys"])
@pytest.mark.parametrize("failure_mode", ["nonzero", "missing", "timeout"])
def test_native_export_failure_discards_partial_files_and_retry_reuses_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exporter: str, failure_mode: str
) -> None:
    """Real fault-injection executables exercise the broker, not native vendor exporters."""
    mode = tmp_path / "mode"
    mode.write_text(failure_mode)
    calls = tmp_path / "calls"
    fixture = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"name": ["work"], "duration": [42]}), fixture)
    executable = tmp_path / exporter
    executable.write_text(
        f"#!{sys.executable}\n"
        "import shutil, sys, time\n"
        "from pathlib import Path\n"
        f"mode = Path({str(mode)!r}).read_text()\n"
        f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')\n"
        "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "(output.parent / 'partial-sidecar').write_text('partial')\n"
        "if mode != 'missing':\n"
        f"    if {exporter!r} == 'nsys':\n"
        "        output = output.with_suffix('.parquetdir')\n"
        "        output.mkdir()\n"
        f"        shutil.copyfile({str(fixture)!r}, output / 'CUDA_GPU_KERN_SUM.parquet')\n"
        "    else:\n"
        "        output.write_text('<trace><run name=\"sample\"/></trace>')\n"
        "if mode == 'timeout': time.sleep(30)\n"
        "if mode == 'success': print('x' * 2048)\n"
        "sys.exit(7 if mode == 'nonzero' else 0)\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    native = tmp_path / "native"
    native.write_bytes(b"native artifact")
    source = PathSource(path=str(native), format="xctrace" if exporter == "xcrun" else "nsys-rep")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_trace",
                [source],
                {},
                limits=RequestLimits(timeout_seconds=2 if failure_mode == "timeout" else 20),
            )
        assert failure.value.code == (
            "DECODE_FAILURE" if failure_mode == "nonzero" else "EXECUTION_FAILURE"
        )
        if failure_mode == "timeout":
            cause = failure.value.__cause__
            assert isinstance(cause, ProcessExecutionError)
            assert cause.process.cancellation_cause is not None
            assert cause.process.cancellation_cause.value == "timeout"
            assert cause.process.cleanup_complete
        assert not list((runtime.scratch / "conversions").iterdir())

        mode.write_text("success")
        first = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=1))
        second = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=2))
        assert first["coverage"]["rows_returned"] >= 1
        assert second["coverage"]["complete"]
        assert calls.read_text().splitlines() == ["run", "run"]
        with pytest.raises(RuntimeFailure) as constrained:
            runtime.analyze(
                "summarize_trace", [source], {}, limits=RequestLimits(max_output_bytes=1024)
            )
        assert constrained.value.code == "EXECUTION_FAILURE"
        # Each change to an execution ceiling requires one new native export.
        for limits in (
            RequestLimits(timeout_seconds=60),
            RequestLimits(max_memory_bytes=512 * 1024**2),
        ):
            for page_size in (1, 2):
                request = limits.model_copy(update={"max_rows": page_size})
                runtime.analyze("summarize_trace", [source], {}, limits=request)
        assert calls.read_text().splitlines() == ["run"] * 5
    finally:
        runtime.close()


@pytest.mark.process
def test_perf_decoder_budget_applies_after_an_unconstrained_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    perf = tmp_path / "perf"
    perf.write_text(f"#!{sys.executable}\nprint(' 1 leaf+0x0\\n' * 150)")
    perf.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    native = tmp_path / "perf.data"
    native.write_bytes(b"native profile")
    sources = [PathSource(path=str(native), format="perf-data")]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        tight = RequestLimits(max_output_bytes=1024)
        with pytest.raises(RuntimeFailure) as cold:
            runtime.analyze("rank_cpu_hotspots", sources, {}, limits=tight)
        full = runtime.analyze(
            "rank_cpu_hotspots", sources, {}, limits=RequestLimits(max_output_bytes=4096)
        )
        assert full["blocks"][0]["values"]["sample_count"] == 150
        with pytest.raises(RuntimeFailure) as warm:
            runtime.analyze("rank_cpu_hotspots", sources, {}, limits=tight)
        assert warm.value.code == cold.value.code
    finally:
        runtime.close()
