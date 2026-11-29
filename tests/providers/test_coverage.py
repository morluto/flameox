from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from coverage import CoverageData
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    MAX_ROWS,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.workers.protocol import WORKER_NATIVE_INPUT


@pytest.mark.process
@pytest.mark.parametrize(
    ("measured_rows", "limits"),
    [
        pytest.param(3, RequestLimits(max_rows=2, max_output_bytes=16_384), id="complete"),
        pytest.param(1_205, RequestLimits(max_rows=100), id="provider-prefix"),
    ],
)
def test_coverage_pages_return_the_ordered_available_prefix(
    tmp_path: Path, measured_rows: int, limits: RequestLimits
) -> None:
    source = tmp_path / "module.py"
    source.write_text("\n" * measured_rows)
    artifact = tmp_path / ".coverage"
    data = CoverageData(basename=str(artifact))
    data.add_lines({str(source): set(range(1, measured_rows + 1))})
    data.write()
    original = artifact.read_bytes()
    store = tmp_path / ".flameox"
    runtime = AnalysisRuntime(evidence_directory=store)
    available = min(measured_rows, MAX_ROWS + 1)
    continuation = None
    page_size = limits.max_rows
    try:
        for offset in range(0, available, page_size):
            page = runtime.analyze(
                "summarize_coverage",
                [PathSource(path=str(artifact))],
                {},
                limits=limits,
                continuation=continuation,
            )
            assert page["provider"]["id"] == "coverage.py"
            assert page["blocks"][0]["values"] == {
                "file_count": 1,
                "line_count": measured_rows,
                "arc_count": 0,
            }
            stop = min(offset + page_size, available)
            rows = page["blocks"][1]["rows"]
            assert [row["line_from"] for row in rows] == list(range(offset + 1, stop + 1))
            assert page["coverage"] == {
                "rows_observed": measured_rows,
                "rows_returned": stop - offset,
                "complete": stop == measured_rows,
            }
            continuation = page["continuation"]
            if stop < available:
                assert continuation is not None
                assert page["truncation"] == {"reason": "row_limit", "next_offset": stop}
            elif available < measured_rows:
                assert continuation is None
                assert page["truncation"] == {"reason": "provider_limit", "next_offset": stop}
                assert any(f"truncated to {available}" in item for item in page["limitations"])
            else:
                assert continuation is None
                assert page["truncation"] is None
    finally:
        runtime.close()

    assert artifact.read_bytes() == original
    assert not store.exists()


@pytest.mark.process
@settings(max_examples=8, deadline=None)
@given(prefix_length=st.integers(0, 1024))
@example(prefix_length=0)
@example(prefix_length=16)
def test_rejected_coverage_preserves_native_bytes_across_retries(prefix_length: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / ".coverage"
        data = CoverageData(basename=str(artifact))
        data.add_lines({"unit.py": {1}})
        data.write()
        original = artifact.read_bytes()[:prefix_length]
        artifact.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for _ in range(2):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(
                        "summarize_coverage",
                        [PathSource(path=str(artifact), format="coverage")],
                        {},
                    )
                assert artifact.read_bytes() == original
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("ceiling", ["bytes", "files"])
@pytest.mark.parametrize("margin", [-1, 0, 1], ids=["below", "exact", "above"])
@settings(max_examples=4, deadline=None)
@given(lines=st.integers(1, 8), output_bytes=st.integers(4_096, 32_768))
def test_coverage_preflights_input_and_protocol_scratch_together(
    ceiling: str, margin: int, lines: int, output_bytes: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / ".coverage"
        data = CoverageData(basename=str(path))
        data.add_lines({"unit.py": set(range(1, lines + 1))})
        data.write()
        original = path.read_bytes()
        sources = [PathSource(path=str(path), format="coverage")]
        limits = RequestLimits(max_output_bytes=output_bytes)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.MonkeyPatch.context() as patch:
                if ceiling == "bytes":
                    patch.setattr(
                        "flameox.runtime.MAX_SESSION_SCRATCH_BYTES",
                        len(original) + 512 + output_bytes + margin,
                    )
                else:
                    patch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_FILES", 3 + margin)

                if margin < 0:
                    patch.setattr(
                        runtime.broker,
                        "run_sync",
                        lambda *_args, **_kwargs: pytest.fail("worker launched before admission"),
                    )
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze("summarize_coverage", sources, {}, limits=limits)
                    assert failure.value.code == "LIMIT_EXCEEDED"
                    assert not (runtime.scratch / "artifact-workers").exists()
                    patch.undo()
                result = runtime.analyze("summarize_coverage", sources, {}, limits=limits)
            assert result["blocks"][0]["values"]["line_count"] == lines
            assert path.read_bytes() == original
        finally:
            runtime.close()

@pytest.mark.process
@pytest.mark.parametrize("stage", ["free-space", "write", "verify"])
@settings(max_examples=4, deadline=None)
@given(lines=st.integers(1, 8), failure_errno=st.sampled_from([errno.ENOSPC, errno.EACCES]))
def test_coverage_staging_io_failure_preserves_input_and_allows_retry(
    stage: str, lines: int, failure_errno: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / ".coverage"
        data = CoverageData(basename=str(path))
        data.add_lines({"unit.py": set(range(1, lines + 1))})
        data.write()
        original = path.read_bytes()
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [PathSource(path=str(path), format="coverage")]
        failure = OSError(failure_errno, "test staging I/O failure")
        original_open = Path.open
        original_disk_usage = shutil.disk_usage
        original_os_open = os.open
        injected = False

        def disk_usage(target: str | Path) -> Any:
            nonlocal injected
            if stage == "free-space" and Path(target).parent.name == "artifact-workers":
                injected = True
                raise failure
            return original_disk_usage(target)

        def open_file(target: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            nonlocal injected
            if stage == "write" and target.name == WORKER_NATIVE_INPUT and mode == "xb":
                injected = True
                raise failure
            return original_open(target, mode, *args, **kwargs)

        def open_descriptor(
            target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            nonlocal injected
            if stage == "verify" and Path(os.fsdecode(target)).name == WORKER_NATIVE_INPUT:
                injected = True
                raise failure
            return original_os_open(target, flags, mode, dir_fd=dir_fd)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(shutil, "disk_usage", disk_usage)
                patch.setattr(Path, "open", open_file)
                patch.setattr(os, "open", open_descriptor)
                with pytest.raises(RuntimeFailure) as rejected:
                    runtime.analyze("summarize_coverage", sources, {})
                assert rejected.value.code == "IO_FAILURE"
            assert injected
            assert path.read_bytes() == original
            assert not list((runtime.scratch / "artifact-workers").iterdir())
            result = runtime.analyze("summarize_coverage", sources, {})
            assert result["blocks"][0]["values"]["line_count"] == lines
        finally:
            runtime.close()

        finally:
            runtime.close()


@pytest.mark.process
@given(
    additional=st.sets(st.tuples(st.integers(1, 8), st.integers(1, 8)), max_size=5),
    page_size=st.integers(3, 10),
)
@settings(max_examples=8, deadline=None)
def test_coverage_returns_each_native_line_and_arc_context_across_pages(
    additional: set[tuple[int, int]], page_size: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / ".coverage"
        data = CoverageData(basename=str(path))
        samples = {
            "test.red": {"a.py": {(-1, 1), (1, 2), (2, 4), *additional}},
            "test[red]": {"a.py": {(-1, 1), (1, 3), (2, 4)}},
            "": {"z.py": {(2, -1)}},
            "sentinel": {"a.py": {(-3, -3)}},
        }
        for context, by_file in samples.items():
            data.set_context(context)
            data.add_arcs(by_file)
        data.write()
        native = CoverageData(basename=str(path))
        native.read()
        expected: set[tuple[str, str, int, int | None, str | None]] = set()
        for context in native.measured_contexts():
            native.set_query_context(context)
            for filename in native.measured_files():
                for line in native.lines(filename) or []:
                    expected.add(("line_hit", filename, line, None, context or None))
                for start, end in native.arcs(filename) or []:
                    expected.add(("branch_arc", filename, start, end, context or None))

        source = PathSource(path=str(path), format="coverage")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        continuation = None
        rows: list[dict[str, Any]] = []
        try:
            while True:
                page = runtime.analyze(
                    "summarize_coverage",
                    [source],
                    {},
                    limits=RequestLimits(max_rows=page_size),
                    continuation=continuation,
                )
                rows.extend(page["blocks"][1]["rows"])
                continuation = page["continuation"]
                if continuation is None:
                    break
        finally:
            runtime.close()

    actual = [(r["kind"], r["file"], r["line_from"], r["line_to"], r["context"]) for r in rows]
    assert set(actual) == expected and len(actual) == len(expected)
    assert page["blocks"][0]["values"] == {
        "file_count": 2,
        "line_count": sum(kind == "line_hit" for kind, *_ in expected),
        "arc_count": sum(kind == "branch_arc" for kind, *_ in expected),
    }
    assert page["coverage"]["rows_observed"] == len(expected)
    assert page["coverage"]["complete"] is True
