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
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import NativeSource, sha256_file
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.memray_contract import (
    MEMRAY_WORKER,
    MemrayExtractionLimits,
    MemrayWorkerRequest,
)


@pytest.mark.process
@pytest.mark.requires_memray
@pytest.mark.parametrize(
    ("table", "fault"),
    [
        (table, fault)
        for table in ("frames", "frame_measurements")
        for fault in (errno.ENOSPC, errno.EACCES, "occupied")
    ]
    + [("frames", "size")],
)
def test_memray_table_publication_failure_preserves_input_and_allows_retry(
    tmp_path: Path, table: str, fault: int | str
) -> None:
    memray = pytest.importorskip("memray")
    root = tmp_path.resolve()
    artifact = root / "native.bin"
    with memray.Tracker(artifact):
        retained = bytearray(16_384)
    original = artifact.read_bytes()
    pending, previous = root / "pending", root / "previous"
    pending.touch()
    worker = f"""
import json
import sys
from pathlib import Path
import pyarrow.parquet as parquet
from flameox.workers.memray import main
from flameox.workers.parquet_schemas import SCHEMAS

job = Path(sys.argv[sys.argv.index("--response") + 1]).parent
table = {table!r}
fault = {fault!r}
target = job / f"{{table}}.parquet"
real_writer = parquet.ParquetWriter

def open_writer(where, schema, *args, **kwargs):
    if schema == SCHEMAS[table]:
        if table == "frame_measurements":
            assert (job / "frames.parquet").is_file()
        Path({str(pending)!r}).unlink()
        raise OSError(fault, "test Memray table creation failure")
    return real_writer(where, schema, *args, **kwargs)

if fault == "occupied":
    target.write_bytes(b'earlier worker table')
    Path({str(pending)!r}).unlink()
elif fault == "size":
    request = Path(sys.argv[sys.argv.index("--request") + 1])
    payload = json.loads(request.read_bytes())
    payload["payload"]["limits"]["max_output_bytes"] = 1
    request.write_text(json.dumps(payload))
    Path({str(pending)!r}).unlink()
else:
    parquet.ParquetWriter = open_writer
code = main()
if fault == "occupied":
    Path({str(previous)!r}).write_bytes(target.read_bytes())
elif fault == "size":
    Path({str(previous)!r}).write_text("published" if target.exists() else "absent")
raise SystemExit(code)
"""

    runtime = AnalysisRuntime(evidence_directory=root / "store")
    sources = [PathSource(path=str(artifact), format="memray")]
    run = runtime.broker.run_sync

    def run_with_fault(request: ExecutionRequest) -> ExecutionOutcome:
        assert request.argv[1:3] == ("-m", "flameox.workers.memray")
        return run(
            request.model_copy(update={"argv": (request.argv[0], "-c", worker, *request.argv[3:])})
        )

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime.broker, "run_sync", run_with_fault)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("rank_retained_memory", sources, {})
            assert not pending.exists()
            assert failure.value.code == ("LIMIT_EXCEEDED" if fault == "size" else "IO_FAILURE")
            if fault == "occupied":
                assert previous.read_bytes() == b"earlier worker table"
            if fault == "size":
                assert previous.read_text() == "absent"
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
        total_bytes = sum(item.byte_length for item in result.files)
    assert not job_root.exists()

    def with_budget(maximum_bytes: int) -> MemrayWorkerRequest:
        return request.model_copy(
            update={"limits": request.limits.model_copy(update={"max_output_bytes": maximum_bytes})}
        )

    with harness.run_staged_input_session(MEMRAY_WORKER, with_budget(total_bytes), source) as (
        exact,
        _,
    ):
        assert sum(item.byte_length for item in exact.files) == total_bytes
    with (
        pytest.raises(DomainError) as rejected,
        harness.run_staged_input_session(MEMRAY_WORKER, with_budget(total_bytes - 1), source),
    ):
        pytest.fail("Memray admitted the combined tables over budget")
    assert rejected.value.code is ErrorCode.LIMIT_EXCEEDED


@pytest.mark.anyio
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
async def test_memray_retained_projection_uses_its_own_bounds_and_preserves_totals(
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
        # Two readers of one capture must get their own metrics on the same MCP session (#305).
        from mcp import Client

        from flameox.mcp.server import FlameoxServer

        server = FlameoxServer(evidence_directory=root / "store", limits=RequestLimits(max_rows=1))
        args = {"sources": [{"path": str(capture), "format": "memray"}], "page_size": 1}
        async with Client(server, raise_exceptions=True) as client:
            first, second = await asyncio.gather(
                client.call_tool("rank_allocation_hotspots", args),
                client.call_tool("rank_retained_memory", args),
            )
            assert not first.is_error and not second.is_error
            peak, end = first.structured_content, second.structured_content
            assert peak is not None and end is not None

    assert peak["blocks"][1]["rows"][0]["function"] == "transient_leaf"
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


@pytest.mark.process
@pytest.mark.requires_memray
@settings(max_examples=4, deadline=None)
@given(depth=st.integers(12, 64), limit=st.integers(1, 3))
@example(depth=40, limit=1)
def test_memray_tied_callers_cannot_displace_the_allocating_leaf(depth: int, limit: int) -> None:
    memray = pytest.importorskip("memray")
    # Give every caller the same inclusive weight and a distinct relative source location.
    code = ["def leaf(): return bytearray(999999)"]
    for i in range(depth):
        caller = "leaf" if i == 0 else f"f{i - 1}"
        code.append(f"def f{i}(): return {caller}()")
    scope: dict[str, Callable[[], bytearray]] = {}
    exec(compile("\n".join(code), "sample.py", "exec"), scope)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        capture = root / "memory.bin"
        with memray.Tracker(str(capture)):
            retained = scope[f"f{depth - 1}"]()
        source = NativeSource(capture, *sha256_file(capture), "memray", None, "memory")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for operation in ("rank_retained_memory", "rank_allocation_hotspots"):
                result = runtime.memray.analyze(
                    operation,
                    source,
                    max_rows=limit,
                    max_input_bytes=1 << 20,
                    max_output_bytes=1 << 20,
                    timeout_seconds=30,
                    maximum_rss_bytes=1 << 30,
                )
                first = result.blocks[1]["rows"][0]
                assert (first["function"], first["file"]) == ("leaf", "sample.py")
                assert first["self_bytes"] == first["inclusive_bytes"] >= len(retained)
        finally:
            runtime.close()


@settings(max_examples=6, deadline=None)
@given(count=st.sampled_from([2, 511, 512, 513]), size=st.integers(2**31, 2**32))
@example(count=513, size=2**31)
def test_recursive_memray_batches_preserve_wide_totals(count: int, size: int) -> None:
    from types import SimpleNamespace

    from flameox.workers.memray import _aggregate, _AggregationState

    # Each record credits two distinct frames. Cross the 1024-contribution flush
    # with a repeated leaf and a sample count that exceeds signed 64-bit range.
    leaf = ("allocate", "work.py", 2)
    caller = ("caller", "work.py", 1)
    records = (
        SimpleNamespace(
            size=size,
            n_allocations=2**63 if i == 0 else 1,
            stack_trace=lambda: [leaf, caller, leaf],
        )
        for i in range(count)
    )
    limits = MemrayExtractionLimits(
        max_input_bytes=1 << 20,
        max_provider_records=count,
        max_frames=2,
        max_stack_depth=3,
        max_aggregate_rows=2,
        max_output_bytes=1 << 20,
    )
    state = _AggregationState(limits=limits)
    try:
        total, coverage = _aggregate(records, metric="memory.retained_end", state=state)
        projection = state.finalize()
    finally:
        state.close()
    assert total == count * size
    assert coverage.within_limits
    samples = 2**63 + count - 1
    assert sorted(row[2:] for row in projection.aggregates) == [
        (0, total, samples),
        (total, total, samples),
    ]
