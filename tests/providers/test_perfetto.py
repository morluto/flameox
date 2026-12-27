from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import psutil
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure
from flameox.runtime_errors import DomainError
from flameox.workers.perfetto_process import trace_processor_endpoint
from tests.support.revisions import assert_worker_rejects_revision


def _trace_processor() -> str | None:
    configured = os.environ.get("FLAMEOX_TRACE_PROCESSOR")
    if configured:
        return shutil.which(configured)
    return shutil.which("trace_processor_shell") or shutil.which("trace_processor")


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX decoder script")
@settings(max_examples=4, deadline=None)
@given(duration=st.integers(1, 100))
def test_trace_processor_launch_failure_preserves_the_admitted_trace(duration: int) -> None:
    pytest.importorskip("perfetto")
    binary = _trace_processor()
    if binary is None:
        pytest.skip("Trace Processor executable unavailable")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        interpreter = root / "decoder-interpreter"
        launcher = root / "trace_processor"
        launcher.write_text(f'#!{interpreter}\nexec {shlex.quote(binary)} "$@"\n')
        launcher.chmod(0o700)
        patch.setenv("FLAMEOX_TRACE_PROCESSOR", str(launcher))
        artifact = root / "trace.json"
        trace = {
            "traceEvents": [
                {"name": "work", "ph": "X", "pid": 1, "tid": 1, "ts": 1, "dur": duration}
            ]
        }
        artifact.write_text(json.dumps(trace))
        source = PathSource(path=str(artifact), format="chrome-trace")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_trace", [source], {})
            assert failure.value.code == "EXECUTION_FAILURE"
            assert str(root) not in failure.value.message
            assert json.loads(artifact.read_bytes()) == trace
            interpreter.symlink_to("/bin/sh")
            retry = runtime.analyze("summarize_trace", [source], {})
            (row,) = retry["blocks"][1]["rows"]
            assert row["name"] == "work"
            assert row["dur"] == duration * 1_000
        finally:
            runtime.close()


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("operation", ["summarize_trace", "inspect_trace_window"])
@pytest.mark.parametrize("revision", ["tail", "invalid_prefix"])
@settings(max_examples=4, deadline=None)
@given(duration=st.integers(1, 100))
@example(duration=5)
def test_perfetto_uses_the_admitted_bytes_for_each_query(
    operation: str, revision: str, duration: int
) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("Trace Processor executable unavailable")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "trace"
        events = [{"name": "work", "ph": "X", "pid": 1, "tid": 1, "ts": 1, "dur": duration}]
        if revision == "invalid_prefix":
            original = json.dumps(
                {"traceEvents": events, "metadata": {"fixture": "x" * (2 * 1024 * 1024)}}
            ).encode()
            invalid = b"not a supported native trace"
            revised = invalid + original[len(invalid) :]
        else:
            written = json.dumps({"traceEvents": events}).encode()
            original = written + b" "
            revised = written + b"\t"
        path.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        args = {"start_ns": 0, "end_ns": 200_000} if operation == "inspect_trace_window" else {}
        source = PathSource(path=str(path), format="chrome-trace")
        try:
            assert len(original) == len(revised)
            assert_worker_rejects_revision(runtime, operation, source, revised, arguments=args)
            if revision == "invalid_prefix":
                path.write_bytes(revised)
                with pytest.raises(RuntimeFailure) as decode:
                    runtime.analyze(operation, [source], args)
                assert decode.value.code == "DECODE_FAILURE"

            path.write_bytes(original)
            result = runtime.analyze(operation, [source], args)
            (row,) = result["blocks"][1]["rows"]
            assert row["name"] == "work"
            assert row["dur"] == duration * 1_000
        finally:
            runtime.close()


@pytest.mark.golden
@pytest.mark.process
@pytest.mark.optional
def test_chrome_trace_projects_native_perfetto_evidence(tmp_path: Path) -> None:
    pytest.importorskip("perfetto", reason="Perfetto Python package is not installed")
    binary = _trace_processor()
    if binary is None:
        pytest.skip("Trace Processor executable not found on PATH or FLAMEOX_TRACE_PROCESSOR")

    trace = tmp_path / "trace.json"
    host = dict(pid=1, tid=7, ph="X", cat="python")
    events = [
        dict(host, name="process_name", ph="M", args={"name": "server"}),
        dict(host, name="thread_name", ph="M", args={"name": "worker"}),
        dict(host, name="request", ts=100, dur=600),
        dict(host, name="load_model", ts=150, dur=300),
        dict(
            host,
            name="aten::matmul",
            cat="cpu_op",
            ts=200,
            dur=100,
            args={"Input Shapes": "[2, 3]", "filename": "model.py", "line": 42},
        ),
        dict(host, name="event_loop", pid=2, tid=9, ts=800, dur=50),
    ]
    trace.write_text(json.dumps({"traceEvents": events}))

    runtime = AnalysisRuntime(
        evidence_directory=tmp_path / ".flameox", limits=RequestLimits(max_rows=1_000)
    )
    source = [PathSource(path=str(trace), format="chrome-trace")]
    try:
        summary = runtime.analyze("summarize_trace", source, {})
        call_graph = runtime.analyze("inspect_trace_call_graph", source, {})
        pytorch = runtime.analyze("summarize_pytorch_trace", source, {})
        window = runtime.analyze(
            "inspect_trace_window", source, {"start_ns": 240_000, "end_ns": 250_000}
        )
        large_trace = tmp_path / "many-edges.json"
        large_trace.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        {"name": "root", "ph": "X", "ts": 0, "dur": 3_000, "pid": 1, "tid": 1},
                        *[
                            {
                                "name": f"child-{index}",
                                "ph": "X",
                                "ts": index * 2 + 1,
                                "dur": 1,
                                "pid": 1,
                                "tid": 1,
                            }
                            for index in range(1_005)
                        ],
                    ]
                }
            )
        )
        limited = runtime.analyze(
            "inspect_trace_call_graph",
            [PathSource(path=str(large_trace), format="chrome-trace")],
            {},
            limits=RequestLimits(max_rows=1_000),
        )
    finally:
        runtime.close()

    summary_rows = summary["blocks"][1]["rows"]
    assert [row["name"] for row in summary_rows] == [
        "request",
        "load_model",
        "aten::matmul",
        "event_loop",
    ]
    assert [(row["process_name"], row["thread_name"]) for row in summary_rows] == [
        ("server", "worker"),
        ("server", "worker"),
        ("server", "worker"),
        ("pid:2", "tid:9"),
    ]
    assert summary_rows[2]["input_shapes"] == "[2, 3]"
    assert summary_rows[2]["input_shapes_status"] == "text"
    assert summary_rows[2]["filename"] == "model.py"
    assert summary_rows[2]["line"] == 42
    assert call_graph["blocks"][1]["rows"] == [
        {
            "parent": "request",
            "child": "load_model",
            "sample_count": 1,
            "inclusive_duration_ns": 300_000,
        },
        {
            "parent": "load_model",
            "child": "aten::matmul",
            "sample_count": 1,
            "inclusive_duration_ns": 100_000,
        },
    ]
    assert [row["name"] for row in pytorch["blocks"][1]["rows"]] == ["aten::matmul"]
    assert [row["name"] for row in window["blocks"][1]["rows"]] == [
        "request",
        "load_model",
        "aten::matmul",
    ]
    assert window["blocks"][0]["values"]["matching_slice_count"] == 3
    assert limited["coverage"] == {
        "rows_observed": 1_005,
        "rows_returned": 1_000,
        "complete": False,
    }
    assert limited["blocks"][0]["values"]["edge_count"] == 1_005
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.process
@pytest.mark.optional
@given(
    duration_us=st.integers(1, 8_000_000_000_000_000),
    reversed_order=st.booleans(),
)
@example(duration_us=6_000_000_000_000_000, reversed_order=False)
@settings(max_examples=7, deadline=None)
def test_call_graph_ranks_and_pages_by_exact_inclusive_duration(
    duration_us: int, reversed_order: bool
) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")

    # Group names sort in the opposite order from their durations. Wide
    # neighbors differ by only one microsecond and can round to the same float.
    measurements = [
        ("a", duration_us),
        ("a", duration_us),
        ("b", duration_us),
        ("b", duration_us + 1),
        ("c", duration_us * 2 + 1 if duration_us < 4_000_000_000_000_000 else duration_us),
    ]
    events = []
    for track, (name, duration) in enumerate(measurements, 1):
        events.extend(
            [
                {
                    "name": "parent",
                    "ph": "X",
                    "ts": 0,
                    "dur": duration + 10,
                    "pid": track,
                    "tid": track,
                },
                {"name": name, "ph": "X", "ts": 1, "dur": duration, "pid": track, "tid": track},
            ]
        )
    if reversed_order:
        events.reverse()

    with TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.json"
        trace.write_text(json.dumps({"traceEvents": events}))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        rows = []
        try:
            operation = "inspect_trace_call_graph"
            sources = [PathSource(path=str(trace), format="chrome-trace")]
            limits = RequestLimits(max_rows=1)
            continuation = None
            for _ in range(3):
                result = runtime.analyze(
                    operation, sources, {}, limits=limits, continuation=continuation
                )
                assert result["coverage"]["rows_observed"] == 3
                rows.extend(result["blocks"][1]["rows"])
                continuation = result["continuation"]
            assert continuation is None
        finally:
            runtime.close()

    expected = []
    for name in ("a", "b", "c"):
        durations = [duration for label, duration in measurements if label == name]
        expected.append((name, len(durations), 1000 * sum(durations)))
    assert [
        (row["child"], row["sample_count"], int(row["inclusive_duration_ns"])) for row in rows
    ] == sorted(expected, key=lambda entry: (-entry[2], entry[0]))
    assert all(row["parent"] == "parent" for row in rows)


@pytest.mark.process
@pytest.mark.optional
def test_allocation_bytes_agree_across_native_field_spellings(tmp_path: Path) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")
    events: list[dict[str, Any]] = []
    expected: list[int | str | None] = []
    for amount, value in (
        (-(2**62), str(-(2**62))),
        (-8, -8),
        (0, 0),
        (2**53 - 1, 2**53 - 1),
        (2**53, str(2**53)),
        (2**62, str(2**62)),
    ):
        for args in (
            {"Bytes": amount},
            {"Allocation Bytes": amount},
            {"Bytes": amount, "Allocation Bytes": amount},
            {"Bytes": amount, "Allocation Bytes": amount + 1},
        ):
            i = len(events)
            events.append(dict(name=str(i), ph="X", pid=1, tid=1, ts=i * 2 + 1, dur=1, args=args))
        expected.extend((value, value, value, None))
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        for operation in ("summarize_trace", "summarize_pytorch_trace"):
            result = runtime.analyze(
                operation, [PathSource(path=str(path), format="chrome-trace")], {}
            )
            assert [row["allocation_bytes"] for row in result["blocks"][1]["rows"]] == expected


@pytest.mark.process
@pytest.mark.optional
@settings(max_examples=5, deadline=None)
@given(others=st.integers(0, 8), matches=st.integers(0, 8), origin=st.integers(5, 50))
@example(others=1_005, matches=1_008, origin=9)
def test_projection_counts_and_window_membership_precede_pagination(
    others: int, matches: int, origin: int
) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")
    with TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.json"

        def event(name: str, ts: int, dur: int) -> dict[str, object]:
            return {"name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 1, "ph": "X"}

        trace.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        event("ends-at-start", origin - 2, 2) | {"args": {"Input Dims": [[], []]}},
                        event("left-instant", origin, 0),
                        event("right-instant", origin + 1, 0),
                        *[event("ATEN::other", origin + 2 + i * 2, 1) for i in range(others)],
                        *[
                            event(f"shape-{i}", origin + 2 + (others + i) * 2, 1)
                            | {"args": {"Input Dims": [[], [i, origin], *([[]] * (i % 3))]}}
                            for i in range(matches)
                        ],
                    ]
                }
            )
        )
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        sources = [PathSource(path=str(trace), format="chrome-trace")]
        try:
            summary = runtime.analyze(
                "summarize_trace", sources, {}, limits=RequestLimits(max_rows=3)
            )
            torch = runtime.analyze(
                "summarize_pytorch_trace", sources, {}, limits=RequestLimits(max_rows=3)
            )
            window = runtime.analyze(
                "inspect_trace_window",
                sources,
                {
                    "start_ns": origin * 1_000,
                    "end_ns": (origin + 1) * 1_000,
                },
            )
        finally:
            runtime.close()
    empty_arrays = summary["blocks"][1]["rows"][0]
    assert (empty_arrays["input_shapes"], empty_arrays["input_shapes_status"]) == (
        None,
        "unavailable",
    )
    positive = 1 + others + matches
    assert (
        summary["blocks"][0]["values"]["slice_count"]
        == summary["coverage"]["rows_observed"]
        == positive
    )
    assert torch["blocks"][0]["values"] == {
        "source_slice_count": positive,
        "pytorch_event_count": matches,
        "gpu_kernel_count": 0,
    }
    assert torch["coverage"] == {
        "rows_observed": matches,
        "rows_returned": min(3, matches),
        "complete": matches <= 3,
    }
    assert [r["name"] for r in torch["blocks"][1]["rows"]] == [
        f"shape-{i}" for i in range(min(matches, 3))
    ]
    for row in torch["blocks"][1]["rows"]:
        assert row["input_shapes"] is None
        assert row["input_shapes_status"] == "indexed_only"
    assert [r["name"] for r in window["blocks"][1]["rows"]] == ["left-instant"]


@pytest.mark.optional
@pytest.mark.process
def test_slice_native_identifiers_are_independent_across_pages(tmp_path: Path) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")
    observations = [
        (
            {"correlation": 34417, "external id": 537, "device": 4, "stream": 23},
            ("34417", "537", "4", "23"),
        ),
        (
            {"correlationId": "537", "External id": "34417", "deviceId": "10", "streamId": "9"},
            ("537", "34417", "10", "9"),
        ),
        (
            {
                "Correlation ID": "0",
                "correlation": 0,
                "Device": "4",
                "device": 4,
                "stream": 11,
                "streamId": 9,
            },
            ("0", None, "4", None),
        ),
        ({"External id": 2**32 - 1, "Stream": 23}, (None, "4294967295", None, "23")),
        (
            {
                "correlation": "17",
                "Correlation ID": "17x",
                "external id": "17",
                "device": 2,
                "deviceId": "10",
                "stream": 11,
            },
            (None, "17", None, "11"),
        ),
        (
            {
                "correlationId": "9",
                "External id": "9",
                "external id": "9x",
                "streamId": "9",
                "Stream": 9,
            },
            ("9", None, None, "9"),
        ),
    ]
    path = tmp_path / "trace.json"
    events = [
        {"name": "launch", "ph": "X", "pid": 1, "tid": 1, "ts": i * 2, "dur": 1, "args": args}
        for i, (args, _) in enumerate(observations)
    ]
    path.write_text(json.dumps({"traceEvents": events}))
    with closing(AnalysisRuntime(limits=RequestLimits(max_rows=3))) as runtime:
        sources = [PathSource(path=str(path), format="chrome-trace")]
        first = runtime.analyze("summarize_trace", sources, {})
        second = runtime.analyze("summarize_trace", sources, {}, continuation=first["continuation"])
    observed = [
        (row["correlation_id"], row.get("external_id"), row["device"], row["stream"])
        for page in (first, second)
        for row in page["blocks"][1]["rows"]
    ]
    assert observed == [identity for _, identity in observations]


def _memory_track(trace: Any, uuid: int, name: str) -> None:
    track = trace.packet.add(trusted_packet_sequence_id=1).track_descriptor
    track.uuid, track.name = uuid, name
    track.counter.unit, track.counter.unit_multiplier = track.counter.UNIT_SIZE_BYTES, 1024
    for i, sample in enumerate((0, 32, 0)):
        point = trace.packet.add(timestamp=20 + i, trusted_packet_sequence_id=1).track_event
        point.type, point.track_uuid, point.counter_value = point.TYPE_COUNTER, uuid, sample


def _rocprof_summary(trace: Any, tmp_path: Path) -> dict[str, Any]:
    source = tmp_path / "trace.pftrace"
    source.write_bytes(trace.SerializeToString())
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        return runtime.analyze(
            "summarize_trace", [PathSource(path=str(source), format="rocprof-pftrace")], {}
        )


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize(
    ("count", "width", "limited"), [(32, 200, False), (33, 200, True), (1, 201, True)]
)
def test_rocprof_counter_only_limits(tmp_path: Path, count: int, width: int, limited: bool) -> None:
    proto = pytest.importorskip("perfetto.protos.perfetto.trace.perfetto_trace_pb2")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")
    trace = proto.Trace()
    names = [f"SCRATCH MEMORY on Agent [{i}]".ljust(width, "x") for i in range(count)]
    for i, name in enumerate(names, 1):
        _memory_track(trace, i, name)
    result = _rocprof_summary(trace, tmp_path)
    metrics = result["blocks"][0]["values"]
    assert metrics["slice_count"] == 0 and not result["blocks"][1]["rows"]
    counters = metrics["rocprof_memory_counters"]
    assert [c["name"] for c in counters] == [name[:200] for name in names[:32]]
    assert result["coverage"]["complete"] is not limited
    assert result["continuation"] is None
    assert (result["truncation"] or {}).get("reason") == ("provider_limit" if limited else None)


@pytest.mark.optional
@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(
    correlation=st.integers(0, 2**64 - 1),
    stream=st.integers(0, 2**64 - 1),
    alias=st.sampled_from(["stream_ID", "stream_id"]),
)
@example(correlation=2**64 - 2, stream=0, alias="stream_ID")
@example(correlation=0, stream=2**64 - 1, alias="stream_id")
def test_rocprof_slice_ids_copy_endpoints_and_memory_counters(
    correlation: int, stream: int, alias: str
) -> None:
    proto = pytest.importorskip("perfetto.protos.perfetto.trace.perfetto_trace_pb2")
    if _trace_processor() is None:
        pytest.skip("A native Trace Processor executable is required")
    trace = proto.Trace()
    for i, category in enumerate(("hip_api", "kernel_dispatch", "memory_copy", "app")):
        begin = trace.packet.add(timestamp=10 + 2 * i, trusted_packet_sequence_id=1).track_event
        begin.type = begin.TYPE_SLICE_BEGIN
        begin.categories.append(category)
        begin.name = category
        annotate = begin.debug_annotations.add
        annotate(name="corr_id", uint_value=correlation)
        annotate(name=alias, uint_value=stream)
        annotate(name="agent", string_value="Agent-2")
        annotate(name="src_agent", string_value="Agent-0")
        annotate(name="dst_agent", string_value="Agent-2")
        annotate(name="copy_bytes", uint_value=2**64 - 1)
        other = "stream_id" if alias == "stream_ID" else "stream_ID"
        if category == "kernel_dispatch":
            annotate(name=other, uint_value=stream)
        if category == "memory_copy":
            annotate(name=other, uint_value=stream ^ 1)
        end = trace.packet.add(timestamp=11 + 2 * i, trusted_packet_sequence_id=1).track_event
        end.type = end.TYPE_SLICE_END

    name = "ALLOCATE BYTES on Agent [2] (GPU)"
    _memory_track(trace, 42, name)
    with TemporaryDirectory() as directory:
        summary = _rocprof_summary(trace, Path(directory))
    (counter,) = summary["blocks"][0]["values"]["rocprof_memory_counters"]
    assert counter["name"] == name
    assert (counter["sample_count"], counter["peak_sample_bytes"]) == (3, 32768)
    rows = summary["blocks"][1]["rows"]
    copy = rows[2]
    assert (copy["src_agent"], copy["dst_agent"]) == ("Agent-0", "Agent-2")
    assert (copy["copy_bytes"], copy["allocation_bytes"]) == (str(2**64 - 1), None)
    assert {"src_agent", "dst_agent", "copy_bytes"}.isdisjoint(rows[3])
    corr = str(correlation)
    assert [(row["correlation_id"], row["device"], row["stream"]) for row in rows] == [
        (corr, None, str(stream)),
        (corr, "Agent-2", str(stream)),
        (corr, None, None),
        (None, None, None),
    ]


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local Trace Processor wrapper")
@pytest.mark.parametrize(
    "change",
    ["configured-reader", "symlink-target", "symlink-with-startup-error", "forwarded-path"],
)
@settings(max_examples=3, deadline=None)
@given(tag=st.integers(1, 1_024))
@example(tag=1)
def test_perfetto_binds_reader_before_projection(change: str, tag: int) -> None:
    pytest.importorskip("perfetto")
    binary = _trace_processor()
    if binary is None:
        pytest.skip("A native Trace Processor executable is required")
    trace_processor = Path(binary).resolve(strict=True)
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as ambient:
        root = Path(directory).resolve()
        launches = root / "launches"
        admitted = root / f"admitted-{tag}"
        later = root / f"later-{tag}"
        selected = root / "processor"
        retarget_on_launch = root / "retarget-on-launch"
        startup_error = root / "startup-error"
        retargets = change in {"symlink-target", "symlink-with-startup-error"}
        for wrapper in (admitted, later):
            wrapper.write_text(
                "#!/bin/sh\n"
                f"printf '%s %s\\n' {wrapper.name} \"$PATH\" >> {shlex.quote(str(launches))}\n"
                f"if [ -f {shlex.quote(str(retarget_on_launch))} ]; then "
                f"/bin/ln -sfn {shlex.quote(str(later))} {shlex.quote(str(selected))}; fi\n"
                f"if [ -f {shlex.quote(str(startup_error))} ]; then exit 17; fi\n"
                f'exec {shlex.quote(str(trace_processor))} "$@"\n'
            )
            wrapper.chmod(0o755)
        selected.symlink_to(admitted)
        first_path = str(root / "first-path")
        second_path = str(root / "second-path")
        ambient.setenv("FLAMEOX_TRACE_PROCESSOR", str(selected))
        ambient.setenv("PATH", first_path)
        source = root / "trace.json"
        source.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        {"name": name, "ph": "X", "pid": 1, "tid": 1, "ts": ts, "dur": 1}
                        for ts, name in enumerate(("first", "second"), 1)
                    ]
                }
            )
        )
        inputs = [PathSource(path=str(source), format="chrome-trace")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")

        def analyze(rows: int = 1, continuation: str | None = None) -> dict[str, Any]:
            return runtime.analyze(
                "summarize_trace",
                inputs,
                {},
                limits=RequestLimits(max_rows=rows),
                continuation=continuation,
            )

        def select_later(environment: pytest.MonkeyPatch) -> None:
            if change == "configured-reader":
                environment.setenv("FLAMEOX_TRACE_PROCESSOR", str(later))
            elif change == "forwarded-path":
                environment.setenv("PATH", second_path)
            else:
                selected.unlink()
                selected.symlink_to(later)

        def identity(result: dict[str, Any]) -> str:
            evidence = runtime.preserve_evidence(result["analysis_id"])["evidence_id"]
            request = runtime.read_evidence(evidence)["body"]["analysis_request"]
            return str(request["projection_implementation"]["perfetto"])

        try:
            first = analyze()
            assert first["blocks"][1]["rows"][0]["name"] == "first"
            first_identity = identity(first)
            assert launches.read_text().splitlines() == [f"{admitted.name} {first_path}"]
            launches.unlink()
            assert analyze() == first
            assert not launches.exists()
            dispatch = runtime._provider_analysis

            def select_after_admission(*args: Any, **kwargs: Any) -> Any:
                with pytest.MonkeyPatch.context() as switched:
                    select_later(switched)
                    try:
                        return dispatch(*args, **kwargs)
                    finally:
                        if retargets:
                            selected.unlink()
                            selected.symlink_to(admitted)

            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(runtime, "_provider_analysis", select_after_admission)
                if retargets:
                    with pytest.raises(RuntimeFailure) as failure:
                        analyze(rows=2)
                    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                    assert not launches.exists()
                else:
                    pinned = analyze(rows=2)
                    assert [row["name"] for row in pinned["blocks"][1]["rows"]] == [
                        "first",
                        "second",
                    ]
                    assert launches.read_text().splitlines() == [f"{admitted.name} {first_path}"]
                    assert identity(pinned) == first_identity
                    launches.unlink()

            if change == "symlink-with-startup-error":
                startup_error.touch()
                with pytest.raises(RuntimeFailure) as stable_failure:
                    analyze(rows=2)
                assert stable_failure.value.code == "DECODE_FAILURE"
                assert launches.read_text().splitlines() == [f"{admitted.name} {first_path}"]
                launches.unlink()

            if retargets:
                retarget_on_launch.touch()
                with pytest.raises(RuntimeFailure) as failure:
                    analyze(rows=2)
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                assert launches.read_text().splitlines() == [f"{admitted.name} {first_path}"]
                retarget_on_launch.unlink()
                startup_error.unlink(missing_ok=True)
                launches.unlink()

            select_later(ambient)
            with pytest.raises(RuntimeFailure) as failure:
                analyze(continuation=first["continuation"])
            assert failure.value.code == "INVALID_INPUT"
            assert not launches.exists()
            refreshed = analyze()
            assert identity(refreshed) != first_identity
            new_wrapper, new_path = (
                (admitted, second_path) if change == "forwarded-path" else (later, first_path)
            )
            assert launches.read_text().splitlines() == [f"{new_wrapper.name} {new_path}"]
            ambient.setenv("FLAMEOX_TRACE_PROCESSOR", str(root / "missing"))
            with pytest.raises(RuntimeFailure) as failure:
                analyze()
            assert failure.value.code == "UNAVAILABLE_CAPABILITY"
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX process sessions")
@pytest.mark.parametrize("failure_mode", ["worker-crash", "request-timeout"])
@settings(max_examples=3, deadline=None)
@given(delay_ms=st.integers(0, 30))
def test_trace_processor_is_settled_when_its_request_fails(
    failure_mode: str, delay_ms: int
) -> None:
    pytest.importorskip("perfetto")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        pid_path = root / "processor.pid"
        executable = root / "trace_processor"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import os, time\n"
            "from pathlib import Path\n"
            "import psutil\n"
            "parent = psutil.Process(os.getppid())\n"
            "assert 'flameox.workers.perfetto' in parent.cmdline()\n"
            f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
            f"time.sleep({delay_ms} / 1000)\n"
            + ("parent.kill()\n" if failure_mode == "worker-crash" else "")
            + "time.sleep(30)\n"
        )
        executable.chmod(0o755)
        patch.setenv("FLAMEOX_TRACE_PROCESSOR", str(executable))
        artifact = root / "trace.json"
        artifact.write_text('{"traceEvents":[]}')
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        # Keep the entire startup and failure between periodic process scans.
        runtime.workers.runtime = replace(
            runtime.workers.runtime, resource_sampling_interval_ms=10_000
        )
        timed_out = failure_mode == "request-timeout"

        def surviving_processor() -> psutil.Process | None:
            try:
                process = psutil.Process(int(pid_path.read_text()))
                return process if str(executable) in process.cmdline() else None
            except (FileNotFoundError, psutil.NoSuchProcess):
                return None

        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_trace",
                    [PathSource(path=str(artifact), format="chrome-trace")],
                    {},
                    limits=RequestLimits(timeout_seconds=4 if timed_out else 15),
                )
            assert failure.value.code == ("EXECUTION_FAILURE" if timed_out else "DECODE_FAILURE")
            assert pid_path.exists()
            assert surviving_processor() is None
        finally:
            if process := surviving_processor():
                with suppress(psutil.NoSuchProcess):
                    process.kill()
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX process sessions")
def test_trace_processor_keeps_startup_stderr_in_the_local_exception_chain() -> None:
    marker = "flag-rejected-for-test"
    with TemporaryDirectory() as directory:
        executable = Path(directory) / "trace_processor"
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            f"sys.stderr.write({chr(120) * 4000!r} + {marker!r})\n"
            "sys.stderr.flush()\n"
        )
        executable.chmod(0o755)
        with pytest.raises(DomainError) as failure, trace_processor_endpoint(executable):
            pass
        assert failure.value.code.value == "DECODE_FAILURE"
        assert failure.value.message == "Trace Processor did not open its loopback endpoint."
        assert marker not in failure.value.message
        captured = failure.value.__cause__
        assert isinstance(captured, RuntimeError)
        assert marker in str(captured)
        assert len(str(captured)) <= 2000
        assert str(captured).count("x") <= 2000


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX process sessions")
def test_trace_processor_launches_and_answers_a_native_query() -> None:
    pytest.importorskip("perfetto")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        executable = root / "trace_processor"
        executable.write_text(
            "\n".join(
                (
                    f"#!{sys.executable}",
                    "import os",
                    "from http.server import BaseHTTPRequestHandler, HTTPServer",
                    "import psutil",
                    "from perfetto.trace_processor.platform import PlatformDelegate",
                    "from perfetto.trace_processor.protos import ProtoFactory",
                    "parent = psutil.Process(os.getppid())",
                    "assert 'flameox.workers.perfetto' in parent.cmdline()",
                    "PROTOS = ProtoFactory(PlatformDelegate())",
                    "class Handler(BaseHTTPRequestHandler):",
                    "    def log_message(self, *_args: object) -> None:",
                    "        return",
                    "    def _reply(self, payload: bytes) -> None:",
                    "        self.send_response(200)",
                    "        self.send_header('Content-Length', str(len(payload)))",
                    "        self.end_headers()",
                    "        self.wfile.write(payload)",
                    "    def do_POST(self) -> None:",
                    "        length = int(self.headers.get('Content-Length', '0'))",
                    "        self.rfile.read(length)",
                    "        if self.path == '/query':",
                    "            result = PROTOS.QueryResult()",
                    "            result.batch.add().is_last_batch = True",
                    "        else:",
                    "            result = PROTOS.AppendTraceDataResult()",
                    "        self._reply(result.SerializeToString())",
                    "    def do_GET(self) -> None:",
                    "        self._reply(b'')",
                    "HTTPServer(('127.0.0.1', 0), Handler).serve_forever()",
                    "",
                )
            )
        )
        executable.chmod(0o755)
        patch.setenv("FLAMEOX_TRACE_PROCESSOR", str(executable))
        artifact = root / "trace.json"
        artifact.write_text('{"traceEvents":[]}')
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace",
                [PathSource(path=str(artifact), format="chrome-trace")],
                {},
            )
            assert result["blocks"][1]["rows"] == []
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX process sessions")
def test_trace_processor_query_succeeds_when_the_decoder_writes_large_stderr() -> None:
    pytest.importorskip("perfetto")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        executable = root / "trace_processor"
        executable.write_text(
            "\n".join(
                (
                    f"#!{sys.executable}",
                    "import os",
                    "import sys",
                    "from http.server import BaseHTTPRequestHandler, HTTPServer",
                    "import psutil",
                    "from perfetto.trace_processor.platform import PlatformDelegate",
                    "from perfetto.trace_processor.protos import ProtoFactory",
                    "parent = psutil.Process(os.getppid())",
                    "assert 'flameox.workers.perfetto' in parent.cmdline()",
                    "PROTOS = ProtoFactory(PlatformDelegate())",
                    "class Handler(BaseHTTPRequestHandler):",
                    "    def log_message(self, *_args: object) -> None:",
                    "        return",
                    "    def _reply(self, payload: bytes) -> None:",
                    "        self.send_response(200)",
                    "        self.send_header('Content-Length', str(len(payload)))",
                    "        self.end_headers()",
                    "        self.wfile.write(payload)",
                    "    def do_POST(self) -> None:",
                    "        length = int(self.headers.get('Content-Length', '0'))",
                    "        self.rfile.read(length)",
                    "        if self.path == '/query':",
                    "            result = PROTOS.QueryResult()",
                    "            result.batch.add().is_last_batch = True",
                    "        else:",
                    "            result = PROTOS.AppendTraceDataResult()",
                    "        self._reply(result.SerializeToString())",
                    "    def do_GET(self) -> None:",
                    "        self._reply(b'')",
                    "server = HTTPServer(('127.0.0.1', 0), Handler)",
                    "sys.stderr.write('y' * (1024 * 1024))",
                    "sys.stderr.flush()",
                    "server.serve_forever()",
                    "",
                )
            )
        )
        executable.chmod(0o755)
        patch.setenv("FLAMEOX_TRACE_PROCESSOR", str(executable))
        artifact = root / "trace.json"
        artifact.write_text('{"traceEvents":[]}')
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace",
                [PathSource(path=str(artifact), format="chrome-trace")],
                {},
            )
            assert result["blocks"][1]["rows"] == []
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX process sessions")
def test_trace_processor_query_returns_after_a_wrapper_without_exec() -> None:
    pytest.importorskip("perfetto")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        child = root / "trace_processor_child.py"
        child.write_text(
            "\n".join(
                (
                    "import sys",
                    "from http.server import BaseHTTPRequestHandler, HTTPServer",
                    "from perfetto.trace_processor.platform import PlatformDelegate",
                    "from perfetto.trace_processor.protos import ProtoFactory",
                    "PROTOS = ProtoFactory(PlatformDelegate())",
                    "class Handler(BaseHTTPRequestHandler):",
                    "    def log_message(self, *_args):",
                    "        return",
                    "    def _reply(self, payload: bytes) -> None:",
                    "        self.send_response(200)",
                    "        self.send_header('Content-Length', str(len(payload)))",
                    "        self.end_headers()",
                    "        self.wfile.write(payload)",
                    "    def do_POST(self) -> None:",
                    "        length = int(self.headers.get('Content-Length', '0'))",
                    "        self.rfile.read(length)",
                    "        if self.path == '/query':",
                    "            result = PROTOS.QueryResult()",
                    "            result.batch.add().is_last_batch = True",
                    "        else:",
                    "            result = PROTOS.AppendTraceDataResult()",
                    "        self._reply(result.SerializeToString())",
                    "    def do_GET(self) -> None:",
                    "        self._reply(b'')",
                    "HTTPServer(('127.0.0.1', 0), Handler).serve_forever()",
                    "",
                )
            )
        )
        executable = root / "trace_processor"
        executable.write_text(
            "\n".join(
                (
                    f"#!{sys.executable}",
                    "import os",
                    "import subprocess",
                    "import sys",
                    "import psutil",
                    "parent = psutil.Process(os.getppid())",
                    "assert 'flameox.workers.perfetto' in parent.cmdline()",
                    f"child = {str(child)!r}",
                    "process = subprocess.Popen([sys.executable, child], stderr=sys.stderr)",
                    "process.wait()",
                    "",
                )
            )
        )
        executable.chmod(0o755)
        patch.setenv("FLAMEOX_TRACE_PROCESSOR", str(executable))
        artifact = root / "trace.json"
        artifact.write_text('{"traceEvents":[]}')
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace",
                [PathSource(path=str(artifact), format="chrome-trace")],
                {},
                limits=RequestLimits(timeout_seconds=15),
            )
            assert result["blocks"][1]["rows"] == []
        finally:
            runtime.close()


@pytest.mark.optional
@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(
    api=st.sampled_from(("cuda_runtime", "cuda_driver", "other")),
    shared_id=st.integers(0, 2**32 - 1),
    tail=st.integers(0, 10),
)
@example(api="cuda_runtime", shared_id=3, tail=1_000)
@example(api="cuda_driver", shared_id=0, tail=0)
@example(api="other", shared_id=3, tail=1)
def test_pytorch_kernel_links_require_unique_native_flow(
    api: str, shared_id: int, tail: int
) -> None:
    pytest.importorskip("perfetto")
    if _trace_processor() is None:
        pytest.skip("Trace Processor executable not found")
    # Numeric identities collide deliberately, including on the unlinked kernel.
    ids = {"External id": shared_id, "correlation": shared_id}
    host = dict(pid=1, tid=1, ph="X")
    gpu = dict(pid=2, tid=7, ph="X", cat="kernel", dur=3, args={"device": 0, "stream": 7, **ids})
    events = [
        dict(host, name="aten::mm", cat="cpu_op", ts=1, dur=10, args=ids),
        dict(host, name="cudaLaunchKernel", cat=api, ts=2, dur=2),
        dict(host, name="ac2g", cat="ac2g", ph="s", id=9, ts=3),
        dict(gpu, name="gemm", ts=12),
        dict(pid=2, tid=7, name="ac2g", cat="ac2g", ph="f", bp="e", id=9, ts=13),
        dict(gpu, name="unlinked", ts=16),
        dict(host, name="cudaLaunchKernel", cat="cuda_runtime", ts=5, dur=3),
        dict(gpu, name="ambiguous", ts=20),
        dict(gpu, name="copy", cat="gpu_memcpy", ts=24),
        dict(gpu, name="zero", cat="gpu_memset", ts=28),
        *[dict(gpu, name="tail", ts=32 + 4 * i) for i in range(tail)],
        *[dict(host, name="ac2g", cat="ac2g", ph="s", id=t, ts=t) for t in [3, 6]],
        *[dict(pid=2, tid=7, name="ac2g", cat="ac2g", ph="f", bp="e", id=t, ts=21) for t in [3, 6]],
    ]
    with TemporaryDirectory() as directory:
        trace = Path(directory) / "kineto.json"
        trace.write_text(json.dumps({"traceEvents": events}))
        runtime = AnalysisRuntime()
        try:
            result = runtime.analyze(
                "summarize_pytorch_trace",
                [PathSource(path=str(trace), format="pytorch")],
                {},
                limits=RequestLimits(max_rows=6),
            )
        finally:
            runtime.close()
    assert result["blocks"][0]["values"]["gpu_kernel_count"] == 3 + tail
    op, linked, unlinked, ambiguous, copy, zero = result["blocks"][1]["rows"]
    assert linked["event_kind"] == "gpu_kernel"
    expected = (op["id"], "aten::mm") if api != "other" else (None, None)
    assert (linked["operator_slice_id"], linked["operator_name"]) == expected
    for row in (unlinked, ambiguous):
        assert row["operator_slice_id"] is row["operator_name"] is None
    assert (copy["event_kind"], zero["event_kind"]) == ("gpu_memcpy", "gpu_memset")
