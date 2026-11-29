from __future__ import annotations

import asyncio
import ctypes
import errno
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.execution import ExecutionOutcome, ExecutionRequest
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.source_files import NativeSource, sha256_file
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.memray_contract import (
    MEMRAY_WORKER,
    MemrayExtractionLimits,
    MemrayWorkerRequest,
)


@pytest.mark.process
@pytest.mark.requires_memray
@pytest.mark.parametrize("table", ["frames", "frame_measurements"])
@settings(max_examples=4, deadline=None)
@given(pages=st.integers(1, 8), failure_errno=st.sampled_from([errno.ENOSPC, errno.EACCES]))
def test_memray_table_publication_failure_preserves_input_and_allows_retry(
    table: str, pages: int, failure_errno: int
) -> None:
    memray = pytest.importorskip("memray")
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "native.bin"
        with memray.Tracker(artifact):
            retained = bytearray(pages * 8_192)
        original = artifact.read_bytes()
        pending = root / "pending"
        pending.touch()
        worker = f"""
from pathlib import Path
import pyarrow.parquet as parquet
from flameox.workers.memray import main

real_writer = parquet.ParquetWriter

def open_writer(where, *args, **kwargs):
    path = Path(where)
    if path.name == {table + ".parquet"!r}:
        if {table == "frame_measurements"!r}:
            assert path.with_name("frames.parquet").is_file()
        Path({str(pending)!r}).unlink()
        raise OSError({failure_errno}, "test Memray table creation failure")
    return real_writer(where, *args, **kwargs)

parquet.ParquetWriter = open_writer
raise SystemExit(main())
"""
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [PathSource(path=str(artifact), format="memray")]
        run = runtime.broker.run_sync

        def run_with_fault(request: ExecutionRequest) -> ExecutionOutcome:
            assert request.argv[1:3] == ("-m", "flameox.workers.memray")
            return run(
                request.model_copy(
                    update={"argv": (request.argv[0], "-c", worker, *request.argv[3:])}
                )
            )

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.broker, "run_sync", run_with_fault)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("rank_retained_memory", sources, {})
                assert not pending.exists()
                assert failure.value.code == "IO_FAILURE"
            assert artifact.read_bytes() == original
            assert not list((runtime.scratch / "artifact-workers").iterdir())
            result = runtime.analyze("rank_retained_memory", sources, {})
            assert result["blocks"][0]["values"]["retained_end_bytes"] >= len(retained)
        finally:
            runtime.close()


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.requires_memray
@pytest.mark.parametrize("operation", ["rank_allocation_hotspots", "rank_retained_memory"])
@settings(max_examples=5, deadline=None)
@given(depth=st.integers(2, 9), allocation_count=st.integers(2, 6))
@example(depth=0, allocation_count=4)
@example(depth=2, allocation_count=4)
def test_memray_native_profile_attributes_and_bounds_nested_allocations(
    operation: str, depth: int, allocation_count: int
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        memray = pytest.importorskip("memray")
        capture = tmp_path / "nested-memory.bin"

        def allocate_leaf() -> list[bytearray]:
            return [bytearray(8_192) for _ in range(allocation_count)]

        def call_leaf(remaining: int) -> list[bytearray]:
            if remaining:
                return call_leaf(remaining - 1)
            return allocate_leaf()

        with memray.Tracker(str(capture)):
            retained = call_leaf(depth)

        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                operation,
                [PathSource(path=str(capture), format="memray", producer="memray")],
                {},
                limits=RequestLimits(max_rows=100 if depth else 1),
            )
        finally:
            runtime.close()

        assert retained
        assert result["blocks"][0]["values"]["total_allocated_bytes"] > 0
        row = result["blocks"][1]["rows"][0]
        assert row["function"] == "allocate_leaf"
        assert row["inclusive_bytes"] >= row["self_bytes"]
        assert row["allocation_count"] == allocation_count
        if depth == 0:
            assert result["coverage"]["rows_returned"] == 1
            assert result["coverage"]["rows_observed"] > 1
            assert result["coverage"]["complete"] is False
            assert result["truncation"]["reason"] == "row_limit"
            assert any("bounded" in item for item in result["limitations"])
            return

        with memray.FileReader(str(capture)) as reader:
            population = (
                reader.get_leaked_allocation_records()
                if operation == "rank_retained_memory"
                else reader.get_high_watermark_allocation_records()
            )
            records = [
                (record.stack_trace(), record.size, record.n_allocations) for record in population
            ]
        recursive_locations = {
            frame for stack, _, _ in records for frame in stack if stack.count(frame) > 1
        }
        assert recursive_locations
        rows = {
            (row["function"], row["file"], row["line"]): row for row in result["blocks"][1]["rows"]
        }
        for frame in recursive_locations:
            assert rows[frame]["inclusive_bytes"] == sum(
                size for stack, size, _ in records if frame in stack
            )
            assert rows[frame]["allocation_count"] == sum(
                count for stack, _, count in records if frame in stack
            )


@pytest.mark.process
@pytest.mark.requires_memray
def test_direct_memray_capture_uses_typed_argv_and_preserves_native_output(
    tmp_path: Path,
) -> None:
    pytest.importorskip("memray")

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "retained = [bytearray(4096) for _ in range(8)]"],
                    cwd=str(tmp_path),
                    provider_id="memray",
                    capture_arguments={"native": False},
                ),
                "rank_allocation_hotspots",
                limits=RequestLimits(max_rows=10),
            )
            preserved = runtime.preserve_evidence(result["analysis_id"])
            manifest = runtime.read_evidence(preserved["evidence_id"])
        finally:
            runtime.close()

        execution = result["capture"]["executions"][0]
        assert execution["capture_argv"][1:4] == ["-m", "memray", "run"]
        assert result["provider"]["id"] == "memray"
        assert {item["role"] for item in manifest["body"]["artifacts"]} == {
            "capture-0001/memory",
        }

    asyncio.run(exercise())


@pytest.mark.process
@pytest.mark.requires_memray
@pytest.mark.parametrize(("frame_limit", "row_limit"), [(1, 1), (3, 4), (4, 2), (5, 5)])
def test_memray_worker_emits_only_frames_referenced_by_bounded_measurements(
    tmp_path: Path, frame_limit: int, row_limit: int
) -> None:
    memray = pytest.importorskip("memray")
    capture = tmp_path / "many-frames.bin"
    allocators: list[Callable[[], bytearray]] = []
    for index in range(100):
        namespace: dict[str, object] = {}
        exec(
            compile("def allocate(): return bytearray(8192)", f"frame{index}.py", "exec"), namespace
        )
        allocator = namespace["allocate"]
        assert callable(allocator)
        allocators.append(allocator)
    with memray.Tracker(str(capture)):
        retained = [allocate() for allocate in allocators]
    assert len(retained) == 100
    digest, size = sha256_file(capture)
    source = NativeSource(capture, digest, size, "memray", None, "memory")
    request = MemrayWorkerRequest(
        metric="memory.high_watermark",
        limits=MemrayExtractionLimits(
            max_input_bytes=1 << 20,
            max_provider_records=10_000,
            max_frames=frame_limit,
            max_stack_depth=100,
            max_aggregate_rows=row_limit,
            max_output_bytes=1 << 20,
        ),
    )
    harness = IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    with harness.run_staged_input_session(MEMRAY_WORKER, request, source) as (result, job_root):
        frames = pq.read_table(job_root / "frames.parquet").to_pylist()
        measurements = pq.read_table(job_root / "frame_measurements.parquet").to_pylist()
        assert 0 < len(frames) <= frame_limit
        assert 0 < len(measurements) <= row_limit
        assert {row["frame_id"] for row in frames} == {row["frame_id"] for row in measurements}
        assert result.coverage.frame_contributions_dropped > 0
    assert not job_root.exists()


@pytest.mark.process
@pytest.mark.requires_memray
@settings(max_examples=4, deadline=None)
@given(
    retained_pages=st.integers(4, 24),
    extra_pages=st.integers(1, 24),
    aggregated=st.booleans(),
)
@example(retained_pages=4, extra_pages=8, aggregated=False)
@example(retained_pages=8, extra_pages=4, aggregated=True)
def test_memray_retained_projection_uses_its_own_bounds_and_preserves_totals(
    retained_pages: int, extra_pages: int, aggregated: bool
) -> None:
    import json
    import mmap

    memray = pytest.importorskip("memray")

    def transient_leaf() -> None:
        with mmap.mmap(-1, (retained_pages + extra_pages) * mmap.PAGESIZE):
            pass

    def retained_leaf() -> mmap.mmap:
        return mmap.mmap(-1, retained_pages * mmap.PAGESIZE)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        capture = root / "mixed.bin"
        file_format = (
            memray.FileFormat.AGGREGATED_ALLOCATIONS
            if aggregated
            else memray.FileFormat.ALL_ALLOCATIONS
        )
        with memray.Tracker(str(capture), file_format=file_format):
            transient_leaf()
            retained = retained_leaf()
        retained.close()

        with memray.FileReader(str(capture)) as native:
            expected_peak = native.metadata.peak_memory
            expected_end = sum(record.size for record in native.get_leaked_allocation_records())
        expected_totals: tuple[int, int] | tuple[None, None] = (None, None)
        if not aggregated:
            stats = root / "stats.json"
            subprocess.run(
                [sys.executable, "-m", "memray", "stats", "--json", "-o", str(stats), str(capture)],
                check=True,
                capture_output=True,
            )
            reported = json.loads(stats.read_bytes())
            expected_totals = reported["total_bytes_allocated"], reported["total_num_allocations"]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            sources = [PathSource(path=str(capture), format="memray")]
            limits = RequestLimits(max_rows=1)
            peak = runtime.analyze("rank_allocation_hotspots", sources, {}, limits=limits)
            end = runtime.analyze("rank_retained_memory", sources, {}, limits=limits)
        finally:
            runtime.close()

    assert end["blocks"][1]["rows"][0]["function"] == "retained_leaf"
    for result in (peak, end):
        metrics = result["blocks"][0]["values"]
        assert (
            metrics["total_allocated_bytes"],
            metrics["allocation_operations"],
        ) == expected_totals
        assert metrics["peak_memory_bytes"] == expected_peak
        assert metrics["retained_end_bytes"] == expected_end
    assert expected_peak > expected_end > 0


@pytest.fixture(scope="module")
def native_allocator(tmp_path_factory: pytest.TempPathFactory) -> Callable[[int], int]:
    pytest.importorskip("memray")
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("The native allocation fixture requires pthreads and a C compiler")
    root = tmp_path_factory.mktemp("memray-allocator")
    library = root / "allocator.so"
    subprocess.run(
        [
            cc,
            "-shared",
            "-fPIC",
            "-pthread",
            str(Path(__file__).parent / "fixtures/native_allocation.c"),
            "-o",
            str(library),
        ],
        check=True,
    )
    allocate = ctypes.CDLL(str(library)).allocate_on_thread
    allocate.argtypes = [ctypes.c_size_t]
    allocate.restype = ctypes.c_void_p
    return cast(Callable[[int], int], allocate)


@pytest.mark.process
@pytest.mark.requires_memray
@settings(max_examples=5, deadline=None)
@given(sizes=st.lists(st.integers(8_192, 131_072), min_size=1, max_size=4))
@example(sizes=[123_456])
def test_memray_accounts_for_selected_records_without_python_stacks(
    native_allocator: Callable[[int], int], sizes: list[int]
) -> None:
    memray = pytest.importorskip("memray")
    free = ctypes.CDLL(None).free
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    with TemporaryDirectory() as directory:
        path = Path(directory) / "native.bin"
        with memray.Tracker(str(path)):
            pointers = [native_allocator(size) for size in sizes]
            retained = bytearray(16_384)
        for pointer in pointers:
            free(pointer)
        assert retained
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            for operation in ("rank_allocation_hotspots", "rank_retained_memory"):
                with memray.FileReader(str(path)) as reader:
                    native = (
                        reader.get_high_watermark_allocation_records()
                        if operation == "rank_allocation_hotspots"
                        else reader.get_leaked_allocation_records()
                    )
                    missing = [r.size for r in native if not r.stack_trace()]
                assert sum(missing) >= sum(sizes)
                source = [PathSource(path=str(path), format="memray")]
                limits = RequestLimits(max_rows=1)
                result = runtime.analyze(operation, source, {}, limits=limits)
                for offset in range(1, result["coverage"]["rows_observed"]):
                    assert not result["coverage"]["complete"]
                    assert result["truncation"] == {"reason": "row_limit", "next_offset": offset}
                    assert result["continuation"]
                    result = runtime.analyze(
                        operation, source, {}, limits=limits, continuation=result["continuation"]
                    )
                assert result["coverage"]["complete"] is False
                assert result["continuation"] is None
                assert result["truncation"] is None
                metrics = result["blocks"][0]["values"]
                assert metrics["selected_bytes_without_python_stack"] == sum(missing)
                assert metrics["selected_records_without_python_stack"] == len(missing)
        finally:
            runtime.close()
