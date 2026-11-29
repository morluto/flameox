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
def test_coverage_data_uses_isolated_reader_and_continuation(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("one = 1\ntwo = 2\nthree = 3\n")
    artifact = tmp_path / ".coverage"
    data = CoverageData(basename=str(artifact))
    data.add_lines({str(source): {1, 2, 3}})
    data.write()
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        first = runtime.analyze(
            "summarize_coverage",
            [PathSource(path=str(artifact))],
            {},
            limits=RequestLimits(max_rows=2),
        )
        second = runtime.analyze(
            "summarize_coverage",
            [PathSource(path=str(artifact))],
            {},
            limits=RequestLimits(max_rows=2),
            continuation=first["continuation"],
        )
    finally:
        runtime.close()

    assert first["provider"]["id"] == "coverage.py"
    assert first["blocks"][0]["values"] == {
        "file_count": 1,
        "line_count": 3,
        "arc_count": 0,
    }
    assert [row["line_from"] for row in first["blocks"][1]["rows"]] == [1, 2]
    assert [row["line_from"] for row in second["blocks"][1]["rows"]] == [3]
    assert not (tmp_path / ".flameox").exists()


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


@pytest.mark.process
def test_provider_continuation_stops_at_a_truthfully_reported_bounded_prefix(
    tmp_path: Path,
) -> None:
    source = tmp_path / "module.py"
    source.write_text("\n" * 1_205)
    artifact = tmp_path / ".coverage"
    data = CoverageData(basename=str(artifact))
    data.add_lines({str(source): set(range(1, 1_206))})
    data.write()
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    pages: list[dict[str, Any]] = []
    continuation: str | None = None
    try:
        while True:
            page = runtime.analyze(
                "summarize_coverage",
                [PathSource(path=str(artifact))],
                {},
                limits=RequestLimits(max_rows=100),
                continuation=continuation,
            )
            pages.append(page)
            continuation = page["continuation"]
            if continuation is None:
                break
    finally:
        runtime.close()

    rows = [row for page in pages for row in page["blocks"][1]["rows"]]
    assert len(rows) == MAX_ROWS + 1
    assert [row["line_from"] for row in rows] == list(range(1, MAX_ROWS + 2))
    assert pages[-1]["coverage"] == {
        "rows_returned": 1,
        "rows_observed": 1_205,
        "complete": False,
    }
    assert pages[-1]["truncation"] == {"reason": "provider_limit", "next_offset": 1_001}
    assert any("truncated to 1001" in item for item in pages[0]["limitations"])
