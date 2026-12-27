from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.pagination import analysis_continuation
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    PathSource,
    RequestLimits,
    RuntimeFailure,
)


@pytest.mark.parametrize("operation", ["inspect_gpu_launches", "preview_artifact"])
@pytest.mark.parametrize("shape", ["root", "struct", "list_struct"])
def test_parquet_rejects_duplicate_sibling_field_names(
    tmp_path: Path, operation: str, shape: str
) -> None:
    directory = tmp_path / "report.parquetdir"
    directory.mkdir()
    path = directory / "CUDA_GPU_KERN_SUM.parquet"
    fields = [pa.array([3]), pa.array([7])]
    names = ["duration", "duration"]
    if shape == "root":
        table = pa.Table.from_arrays(fields, names=names)
    else:
        column = pa.StructArray.from_arrays(fields, names=names)
        nested = pa.ListArray.from_arrays([0, 1], column) if shape == "list_struct" else column
        table = pa.table({"activity": nested})
    pq.write_table(table, path)
    source = (
        PathSource(path=str(path), format="parquet")
        if operation == "preview_artifact"
        else PathSource(path=str(directory), format="nsys-parquet")
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [source], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.parametrize("collision", [False, True])
@settings(max_examples=6, deadline=None)
@given(native_id=st.integers(2**53, 2**64 - 1))
@example(native_id=18_302_628_885_633_695_744)
@example(native_id=2**53)
@example(native_id=2**64 - 1)
def test_nsight_systems_projects_native_uint64_identifiers_losslessly(
    native_id: int, collision: bool
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        parquetdir = tmp_path / "report.parquetdir"
        parquetdir.mkdir()
        pq.write_table(
            pa.table(
                {"correlationId": pa.array([native_id], type=pa.uint64())}
                | ({"table": ["native-table-value"]} if collision else {})
            ),
            parquetdir / "CUDA_GPU_KERN_SUM.parquet",
        )
        # Instant NVTX events have no end. Keep them distinct from a range ending at zero.
        pq.write_table(
            pa.table(
                {
                    "end": pa.array([None, 0, native_id], type=pa.uint64()),
                    "payload": [b"abc", None, b""],
                }
            ),
            parquetdir / "NVTX_EVENTS.parquet",
        )
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                "inspect_gpu_launches",
                [PathSource(path=str(parquetdir), format="nsys-parquet")],
                {},
            )
            events = runtime.analyze(
                "summarize_trace_operations",
                [PathSource(path=str(parquetdir), format="nsys-parquet")],
                {},
            )
            assert events["blocks"][1]["rows"] == [
                {"table": "NVTX_EVENTS", "end": None, "payload": "b'abc'"},
                {"table": "NVTX_EVENTS", "end": 0, "payload": None},
                {"table": "NVTX_EVENTS", "end": str(native_id), "payload": "b''"},
            ]
            preserved = runtime.preserve_evidence(result["analysis_id"])
        finally:
            runtime.close()

    row = result["blocks"][1]["rows"][0]
    assert row["table"] == "CUDA_GPU_KERN_SUM"
    native_row = row["value"] if collision else row
    assert native_row["correlationId"] == str(native_id)
    if collision:
        assert native_row["table"] == "native-table-value"
    assert preserved["evidence_id"]


@pytest.mark.parametrize(
    "device_table",
    [
        None,
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
        "CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS",
        "CUPTI_ACTIVITY_KIND_GRAPH_HOST_NODE_AND_HOST_LAUNCH",
    ],
)
def test_nsight_graph_activity_is_separate_from_host_callbacks(
    tmp_path: Path, device_table: str | None
) -> None:
    parquetdir = tmp_path / "report.parquetdir"
    parquetdir.mkdir()
    for table in (
        "CUDA_API_TRACE",
        "CUDA_GRAPH_EVENTS",
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE_METADATA",
        "CUDA_HOST_CALLBACK",
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
    ):
        pq.write_table(
            pa.table({"name": ["cudaGetDeviceCount"]}),
            parquetdir / f"{table}.parquet",
        )
    if device_table:
        pq.write_table(
            pa.table({"deviceId": [0], "start": [3], "end": [8]}),
            parquetdir / f"{device_table}.parquet",
        )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_gpu_launches",
            [PathSource(path=str(parquetdir), format="nsys-parquet")],
            {},
        )
    finally:
        runtime.close()

    assert result["blocks"][0]["values"] == {
        "table_count": int(device_table is not None),
        "row_count": int(device_table is not None),
        "accelerator_activity_observed": device_table is not None,
    }
    assert [row["table"] for row in result["blocks"][1]["rows"]] == (
        [device_table] if device_table else []
    )
    assert ("no_accelerator_activity_observed" in result["limitations"]) == (device_table is None)


@settings(max_examples=8, deadline=None)
@given(
    start=st.integers(0, 2**62),
    duration=st.integers(0, 10**6),
    gap=st.integers(0, 260),
    reverse=st.booleans(),
)
@example(start=2**53 + 1, duration=1, gap=256, reverse=True)
@example(start=0, duration=0, gap=0, reverse=False)
def test_nsight_native_cuda_tables_separate_host_operations_from_device_activity(
    start: int,
    duration: int,
    gap: int,
    reverse: bool,
) -> None:
    with TemporaryDirectory() as directory:
        _check_native_tables(Path(directory), start, duration, gap, reverse)


def _check_native_tables(
    tmp_path: Path, start: int, duration: int, gap: int, reverse: bool
) -> None:
    # Native table names and columns from Nsight Systems 2026.1 parquetdir exports.
    # Runtime/driver APIs can exist without a device launch; CUPTI is not a GPU-only family.
    parquetdir = tmp_path / "report.parquetdir"
    parquetdir.mkdir()
    for table in (
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
        "CUPTI_ACTIVITY_KIND_OVERHEAD",
        "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        data = {"start": [1, 3], "end": [2, 4], "correlationId": [7, 8]}
        if table.endswith("_KERNEL"):
            data.update(
                start=[start, 3], end=[start + duration, 2], shortName=[4, 9], demangledName=[6, 6]
            )
        pq.write_table(pa.table(data), parquetdir / f"{table}.parquet")
    # Conflicting IDs can straddle reader batches, in either order.
    names = ["first", "second"]
    if reverse:
        names.reverse()
    pq.write_table(
        pa.table(
            {
                "id": [4, 6, *([7] * gap), 6],
                "value": ["add_one", names[0], *(["other"] * gap), names[1]],
            }
        ),
        parquetdir / "StringIds.parquet",
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    sources = [PathSource(path=str(parquetdir), format="nsys-parquet")]
    try:
        summary = runtime.analyze("summarize_trace", sources, {})
        operations = runtime.analyze("summarize_trace_operations", sources, {})
        launches = runtime.analyze("inspect_gpu_launches", sources, {})
        bounded = runtime.analyze(
            "inspect_gpu_launches", sources, {}, limits=RequestLimits(max_rows=1)
        )
    finally:
        runtime.close()

    assert summary["coverage"]["rows_observed"] == 17 + gap
    assert {row["table"] for row in operations["blocks"][1]["rows"]} == {
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
        "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
    }
    assert {row["table"] for row in launches["blocks"][1]["rows"]} == {
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    }
    assert launches["coverage"] == {
        "rows_returned": 6,
        "rows_observed": 6,
        "complete": True,
    }
    assert bounded["coverage"] == {
        "rows_returned": 1,
        "rows_observed": 6,
        "complete": False,
    }
    kernel, unknown = launches["blocks"][1]["rows"][:2]
    assert bounded["blocks"][1]["rows"] == [kernel]
    assert kernel["table"] == "CUPTI_ACTIVITY_KIND_KERNEL"
    assert kernel["shortName"] == 4 and kernel["duration_ns"] == duration
    assert "duration_ns" not in unknown
    assert kernel["resolved_names"] == {"shortName": "add_one"}
    assert "resolved_names" not in unknown
    assert "unresolved_kernel_names" in launches["limitations"]


@given(
    metadata=st.dictionaries(
        st.sampled_from(
            ("MPI_RANKS", "OSRT_CALLCHAINS", "NVTX_PAYLOAD_SCHEMA_ENTRIES", "VULKAN_MEMORY_TYPES")
        ),
        st.integers(1, 3),
        min_size=1,
    ),
    operations=st.dictionaries(
        st.sampled_from(
            ("MPI_P2P_EVENTS", "OSRT_API", "CUDA_API_TRACE", "NVTX_EVENTS", "VULKAN_API")
        ),
        st.integers(0, 3),
    ),
    max_rows=st.integers(1, 5),
    lifecycle_count=st.integers(0, 1),
)
@example(metadata={"MPI_RANKS": 1}, operations={"MPI_P2P_EVENTS": 0}, max_rows=1, lifecycle_count=0)
@settings(max_examples=24, deadline=None)
def test_nsight_systems_trace_projections_select_semantic_table_families(
    metadata: dict[str, int], operations: dict[str, int], max_rows: int, lifecycle_count: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        export = root / "report.parquetdir"
        export.mkdir()
        populations = {
            **metadata,
            **operations,
            "PROCESS_LIFECYCLE": lifecycle_count,
            "CUDA_GPU_KERN_SUM": 1,
        }
        for name, count in populations.items():
            pq.write_table(
                pa.table({"id": pa.array(range(count), pa.int64())}), export / f"{name}.parquet"
            )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        source = [PathSource(path=str(export), format="nsys-parquet")]
        try:
            full = runtime.analyze("summarize_trace", source, {})
            result = runtime.analyze(
                "summarize_trace_operations", source, {}, limits=RequestLimits(max_rows=max_rows)
            )
            lifecycle = runtime.analyze("summarize_trace_lifecycle", source, {})
        finally:
            runtime.close()
    assert full["blocks"][0]["values"] == {
        "row_count": sum(populations.values()),
        "table_count": len(populations),
    }
    assert {r["table"] for r in full["blocks"][1]["rows"]} == {
        name for name, count in populations.items() if count
    }
    events = [
        {"table": name, "id": i} for name, count in sorted(operations.items()) for i in range(count)
    ]
    assert result["blocks"][0]["values"] == {
        "operation_row_count": len(events),
        "row_count": len(events),
        "table_count": len(operations),
    }
    assert result["blocks"][1]["rows"] == events[:max_rows]
    assert result["coverage"]["complete"] == (len(events) <= max_rows)
    assert ("no_operations_activity_observed" in result["limitations"]) == (not events)
    assert [row["table"] for row in lifecycle["blocks"][1]["rows"]] == [
        "PROCESS_LIFECYCLE"
    ] * lifecycle_count
    assert ("no_lifecycle_activity_observed" in lifecycle["limitations"]) == (lifecycle_count == 0)


@pytest.mark.parametrize(
    "convert",
    [
        pytest.param(False, id="parquetdir"),
        pytest.param(
            True,
            id="report-export",
            marks=[
                pytest.mark.process,
                pytest.mark.skipif(os.name != "posix", reason="Uses a local exporter executable"),
            ],
        ),
    ],
)
@settings(max_examples=4, deadline=None)
@given(page_size=st.integers(1, 3), extra_tables=st.integers(0, 3))
@example(page_size=1, extra_tables=0)
def test_nsight_pages_and_warm_reads_use_the_whole_table_inventory(
    convert: bool, page_size: int, extra_tables: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        export = root / "report.parquetdir"
        export.mkdir()
        tables = ["CUDA_GPU_Z.parquet", "cuda_gpu_a.PARQUET", "cuda_gpu_b.Parquet"]
        tables.extend(f"cuda_gpu_extra_{number}.parquet" for number in range(extra_tables))
        for name in reversed(tables):
            pq.write_table(pa.table({"start_ns": [1]}), export / name)
        (export / "CUDA_GPU_directory.parquet").mkdir()
        source = PathSource(path=str(export), format="nsys-parquet")
        calls = root / "exports"
        if convert:
            report = root / "input.nsys-rep"
            report.write_bytes(b"native report fixture")
            executable = root / "nsys"
            executable.write_text(
                f"#!{sys.executable}\n"
                "import shutil, sys\nfrom pathlib import Path\n"
                f"with Path({str(calls)!r}).open('a') as stream: stream.write('export\\n')\n"
                "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
                "output = output.with_suffix('.parquetdir')\n"
                f"shutil.copytree({str(export)!r}, output)\n"
            )
            executable.chmod(0o755)
            patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
            source = PathSource(path=str(report), format="nsys-rep")

        runtime = AnalysisRuntime(evidence_directory=root / "store")
        expected = [Path(name).stem for name in tables]
        try:
            names: list[str] = []
            token = None
            while True:
                page = runtime.analyze(
                    "inspect_gpu_launches",
                    [source],
                    {},
                    limits=RequestLimits(max_rows=page_size),
                    continuation=token,
                )
                assert page["provider"]["id"] == "nsight-systems-parquetdir"
                assert page["coverage"]["rows_observed"] == len(tables)
                names.extend(row["table"] for row in page["blocks"][1]["rows"])
                assert page["blocks"][0]["values"]["row_count"] == len(tables)
                assert "caller mutation" not in page["limitations"]
                page["blocks"][0]["values"].clear()
                page["blocks"][1]["rows"][0].clear()
                page["limitations"].append("caller mutation")
                token = page["continuation"]
                if token is None:
                    break
            assert names == expected
            if convert:
                warm = runtime.analyze(
                    "inspect_gpu_launches", [source], {}, limits=RequestLimits(max_rows=len(tables))
                )
                assert [row["table"] for row in warm["blocks"][1]["rows"]] == expected
                assert calls.read_text().splitlines() == ["export"]
        finally:
            runtime.close()
        assert not (root / "store").exists()


@pytest.mark.process
@pytest.mark.parametrize("native_report", [False, True], ids=["parquetdir", "converted-report"])
def test_nsight_rejects_pages_from_the_host_ordered_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_report: bool
) -> None:
    export = tmp_path / "tables"
    export.mkdir()
    pq.write_table(pa.table({"id": [1, 2]}), export / "CUDA_GPU_KERNEL.parquet")
    source = PathSource(path=str(export), format="nsys-parquet")
    if native_report:
        report = tmp_path / "input.nsys-rep"
        report.write_bytes(b"native report fixture")
        exporter = tmp_path / "nsys"
        exporter.write_text(
            f"#!{sys.executable}\n"
            "import shutil, sys\nfrom pathlib import Path\n"
            "dest = Path(sys.argv[sys.argv.index('--output') + 1]).with_suffix('.parquetdir')\n"
            f"shutil.copytree({str(export)!r}, dest)\n"
        )
        exporter.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
        source = PathSource(path=str(report), format="nsys-rep")

    limits = RequestLimits(max_rows=1)
    operation = "inspect_gpu_launches"
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        first = runtime.analyze(operation, [source], {}, limits=limits)
        preserved = runtime.preserve_evidence(first["analysis_id"])
        manifest = runtime.read_evidence(preserved["evidence_id"])
        legacy = dict(manifest["body"]["analysis_request"])
        legacy.pop("offset")
        # The old reader identified Flameox and the native exporter, when present.
        legacy["projection_implementation"] = {
            name: version
            for name, version in legacy["projection_implementation"].items()
            if name in {"flameox", "nsys"}
        }
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                operation,
                [source],
                {},
                limits=limits,
                continuation=analysis_continuation(legacy, 1),
            )
        assert failure.value.code == "INVALID_INPUT"
        second = runtime.analyze(
            operation, [source], {}, limits=limits, continuation=first["continuation"]
        )
        assert second["blocks"][1]["rows"][0]["id"] == 2
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "operation,table",
    [
        ("inspect_gpu_launches", "CUDA_GPU_KERN_SUM"),
        ("summarize_trace", "CUDA_GPU_KERN_SUM"),
        ("summarize_trace_operations", "CUDA_API_TRACE"),
        ("summarize_trace_lifecycle", "PROCESS"),
    ],
)
def test_nsight_systems_rejects_malformed_selected_tables(
    tmp_path: Path, operation: str, table: str
) -> None:
    report = tmp_path / "report.parquetdir"
    report.mkdir()
    native = report / f"{table}.parquet"
    native.write_bytes(b"not parquet")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as caught:
            runtime.analyze(operation, [PathSource(path=str(report), format="nsys-parquet")], {})
        assert caught.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()
    assert native.read_bytes() == b"not parquet"


@given(
    metadata=st.sets(
        st.sampled_from(
            (
                "TARGET_INFO_GPU",
                "TARGET_INFO_SYSTEM_ENV",
                "PROCESSES",
                "ProcessStreams",
                "ThreadNames",
            )
        ),
        min_size=1,
    ),
    events=st.sets(
        st.sampled_from(
            (
                "TARGET_INFO_SESSION_START_TIME",
                "SCHED_EVENTS",
                "GPU_CONTEXT_SWITCH_EVENTS",
                "PROCESS_LIFECYCLE",
            )
        )
    ),
    max_rows=st.integers(1, 3),
)
@settings(max_examples=24, deadline=None)
def test_nsight_lifecycle_counts_only_event_tables(
    metadata: set[str], events: set[str], max_rows: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        export = root / "report.parquetdir"
        export.mkdir()
        for name in metadata | events:
            pq.write_table(pa.table({"id": [1]}), export / f"{name}.parquet")
        source = [PathSource(path=str(export), format="nsys-parquet")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace_lifecycle", source, {}, limits=RequestLimits(max_rows=max_rows)
            )
            assert result["blocks"][0]["values"]["lifecycle_row_count"] == len(events)
            assert [row["table"] for row in result["blocks"][1]["rows"]] == sorted(events)[
                :max_rows
            ]
            assert result["coverage"]["complete"] == (len(events) <= max_rows)
            assert ("no_lifecycle_activity_observed" in result["limitations"]) == (not events)
            full = runtime.analyze("summarize_trace", source, {})
            assert {row["table"] for row in full["blocks"][1]["rows"]} == metadata | events
        finally:
            runtime.close()


@given(
    domains=st.lists(
        st.sampled_from(["cuda", "nvtx", "osrt", "cublas", "cudnn"]),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    tail=st.lists(st.sampled_from(["--resolve-symbols=true", "--", "", "two words"]), max_size=5),
)
@example(domains=["cuda"], tail=["--resolve-symbols=true"])
def test_nsight_capture_disables_symbol_downloads_only_for_the_profiler(
    domains: list[str], tail: list[str]
) -> None:
    from flameox.providers.capture import build_capture_invocation
    from flameox.runtime_contracts import NsightSystemsCaptureArguments

    target = ["./workload", *tail]
    argv = build_capture_invocation(
        "nsight-systems",
        target,
        {},
        NsightSystemsCaptureArguments.model_validate({"trace": domains}),
        Path.cwd(),
        lambda _, name: name,
    ).argv
    assert argv[-len(target) :] == tuple(target)
    options = argv[: -len(target)]
    assert [s for s in options if s.startswith("--resolve-symbols")] == ["--resolve-symbols=false"]
    assert f"--trace={','.join(domains)}" in options
