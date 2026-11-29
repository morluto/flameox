from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    EvidenceSource,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("revision", ["unchanged", "longer", "shorter", "same_size"])
@settings(max_examples=5, deadline=None)
@given(padding=st.integers(1, 24))
def test_otlp_worker_requires_the_admitted_source_identity(revision: str, padding: int) -> None:
    pytest.importorskip("opentelemetry.proto")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        path = root / "trace.json"
        original = b"{}" + b" " * padding
        revised = {
            "unchanged": original,
            "longer": original + b" ",
            "shorter": original[:-1],
            "same_size": original[:-1] + b"\t",
        }[revision]
        path.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            provider = runtime.otlp.analyze

            def analyze_revised_source(*args: Any, **kwargs: Any) -> Any:
                path.write_bytes(revised)
                return provider(*args, **kwargs)

            patch.setattr(runtime.otlp, "analyze", analyze_revised_source)
            sources = [PathSource(path=str(path), format="otlp")]
            if revision == "unchanged":
                result = runtime.analyze("summarize_trace", sources, {})
                assert result["coverage"]["rows_observed"] == 0
            else:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_trace", sources, {})
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                assert failure.value.message == "The OTLP artifact changed after source admission."
        finally:
            runtime.close()


def _write_otlp_trace(
    path: Path,
    *,
    include_event: bool = False,
    timestamp_offset: int = 0,
    json_encoding: bool = False,
    duration_ns: int = 10,
    malformed_window_start: int | None = None,
) -> None:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    request = ExportTraceServiceRequest()
    resource_spans = request.resource_spans.add()
    scope_spans = resource_spans.scope_spans.add()
    scope_spans.scope.name = "test-scope"
    for index, start in enumerate((100, 200, 300), 1):
        span = scope_spans.spans.add()
        span.trace_id = bytes.fromhex("01" * 16)
        span.span_id = index.to_bytes(8, "big")
        span.name = f"span-{index}"
        span.start_time_unix_nano = timestamp_offset + start
        span.end_time_unix_nano = timestamp_offset + start + duration_ns
        if include_event and index == 2:
            event = span.events.add()
            event.name = "checkpoint"
            event.time_unix_nano = timestamp_offset + start + 5
    if malformed_window_start is not None:
        bad_scope = request.resource_spans.add().scope_spans.add()
        for index, start in enumerate((0, malformed_window_start + 2), 1):
            span = bad_scope.spans.add(
                name="invalid-window-span",
                trace_id=b"r" * 16,
                span_id=index.to_bytes(8),
                start_time_unix_nano=start,
                end_time_unix_nano=malformed_window_start + 1,
            )
            span.events.add(name="invalid-window-event", time_unix_nano=malformed_window_start)
    if json_encoding:
        from google.protobuf.json_format import MessageToJson  # type: ignore[import-untyped]

        path.write_text(" " * 5_000 + MessageToJson(request))
    else:
        path.write_bytes(request.SerializeToString())


@pytest.mark.process
def test_otlp_partial_rows_continue_without_repository_state(tmp_path: Path) -> None:
    trace = tmp_path / "trace.otlp"
    _write_otlp_trace(trace, include_event=True)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        first = runtime.analyze(
            "summarize_trace",
            [PathSource(path=str(trace), format="otlp")],
            {},
            limits=RequestLimits(max_rows=3),
        )
        second = runtime.analyze(
            "summarize_trace",
            [PathSource(path=str(trace), format="otlp")],
            {},
            limits=RequestLimits(max_rows=3),
            continuation=first["continuation"],
        )
    finally:
        runtime.close()

    assert first["provider"]["id"] == "otlp"
    assert first["coverage"] == {"rows_returned": 3, "rows_observed": 6, "complete": False}
    assert [(row["table"], row["name"]) for row in second["blocks"][1]["rows"]] == [
        ("spans", "span-2"),
        ("spans", "span-3"),
        ("events", "checkpoint"),
    ]
    assert second["coverage"]["complete"] is True
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.process
@pytest.mark.parametrize("json_encoding", [False, True])
@pytest.mark.parametrize(
    ("timestamp_offset", "string_bounds"),
    [(0, False), (1_791_720_000_000_000_000, False), (1_791_720_000_000_000_000, True)],
)
def test_otlp_window_filters_inside_isolated_parser(
    tmp_path: Path, timestamp_offset: int, string_bounds: bool, json_encoding: bool
) -> None:
    trace = tmp_path / "trace.otlp"
    _write_otlp_trace(trace, timestamp_offset=timestamp_offset, json_encoding=json_encoding)
    bounds: dict[str, int | str] = {
        "start_ns": timestamp_offset + 150,
        "end_ns": timestamp_offset + 250,
    }
    if string_bounds:
        bounds = {key: str(value) for key, value in bounds.items()}
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_trace_window",
            [PathSource(path=str(trace), format="otlp")],
            bounds,
        )
        preserved = runtime.preserve_evidence(result["analysis_id"])
    finally:
        runtime.close()

    span_rows = [row for row in result["blocks"][1]["rows"] if row["table"] == "spans"]
    assert [row["name"] for row in span_rows] == ["span-2"]
    if timestamp_offset:
        assert span_rows[0]["start_time_unix_nano"] == str(timestamp_offset + 200)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        manifest = reopened.read_evidence(preserved["evidence_id"])
        saved_bounds = manifest["body"]["analysis_request"]["arguments"]
        assert saved_bounds == (
            {key: str(value) for key, value in bounds.items()} if timestamp_offset else bounds
        )
        projection = reopened.read_evidence_agent_projection(preserved["evidence_id"])
        replayed = reopened.analyze(
            "inspect_trace_window",
            [EvidenceSource.model_validate(item) for item in projection["analysis_sources"]],
            saved_bounds,
        )
        assert replayed["blocks"] == result["blocks"]
    finally:
        reopened.close()


@pytest.mark.process
def test_otlp_window_filters_before_applying_the_normalization_row_limit(tmp_path: Path) -> None:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    request = ExportTraceServiceRequest()
    for _index in range(1_001):
        request.resource_spans.add().scope_spans.add()
    matching_scope = request.resource_spans.add().scope_spans.add()
    matching = matching_scope.spans.add()
    matching.trace_id = bytes.fromhex("01" * 16)
    matching.span_id = bytes.fromhex("02" * 8)
    matching.name = "matching-span"
    matching.start_time_unix_nano = 200
    matching.end_time_unix_nano = 210
    trace = tmp_path / "trace.otlp"
    trace.write_bytes(request.SerializeToString())

    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_trace_window",
            [PathSource(path=str(trace), format="otlp")],
            {"start_ns": 150, "end_ns": 250},
        )
    finally:
        runtime.close()

    assert result["coverage"]["complete"] is True
    assert [row["name"] for row in result["blocks"][1]["rows"] if row["table"] == "spans"] == [
        "matching-span"
    ]


@pytest.mark.process
def test_otlp_protobuf_that_resembles_json_keeps_its_native_encoding(tmp_path: Path) -> None:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    request = ExportTraceServiceRequest()
    request.resource_spans.add().scope_spans.add().scope.name = "x" * 117
    payload = request.SerializeToString()
    assert payload.startswith(b"\n{")
    artifact = tmp_path / "misleading.json"
    artifact.write_bytes(payload)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "summarize_trace", [PathSource(path=str(artifact), format="otlp")], {}
        )
        assert result["blocks"][0]["values"]["resources_count"] == 1
        assert result["blocks"][0]["values"]["scopes_count"] == 1
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("json_encoding", [False, True])
@pytest.mark.parametrize("label", ["NaN", "Infinity", "-Infinity"])
def test_otlp_nonfinite_attributes_preserve_native_types(
    tmp_path: Path, json_encoding: bool, label: str
) -> None:
    import json

    from google.protobuf.json_format import MessageToJson
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    request = ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id = bytes.fromhex("01" * 16)
    span.span_id = bytes.fromhex("02" * 8)
    span.name = "nonfinite-attribute"
    span.start_time_unix_nano = 1
    span.end_time_unix_nano = 5
    span.attributes.add(key="double").value.double_value = float(label)
    span.attributes.add(key="string").value.string_value = label
    span.attributes.add(key="integer").value.int_value = 2**63 - 1
    span.attributes.add(key="array").value.array_value.values.add().double_value = float(label)
    artifact = tmp_path / "trace.otlp"
    artifact.write_bytes(
        MessageToJson(request).encode("utf-8") if json_encoding else request.SerializeToString()
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        sources = [PathSource(path=str(artifact), format="otlp")]
        summary = runtime.analyze("summarize_trace", sources, {})
        attributes = json.loads(
            next(row for row in summary["blocks"][1]["rows"] if row["table"] == "spans")[
                "attributes_json"
            ]
        )
        tagged = {"type": "double", "value": label}
        assert attributes == {
            "double": tagged,
            "string": label,
            "integer": 2**63 - 1,
            "array": [tagged],
        }
        operations = runtime.analyze("summarize_trace_operations", sources, {})
        assert operations["blocks"][1]["rows"][0]["operation"] == span.name
        preserved = runtime.preserve_evidence(summary["analysis_id"])
        replay = runtime.analyze(
            "summarize_trace",
            [EvidenceSource(kind="evidence", evidence_id=preserved["evidence_id"])],
            {},
        )
        assert replay["blocks"] == summary["blocks"]
    finally:
        runtime.close()


@pytest.mark.process
@given(
    origin=st.integers(1, 2**63 - 1000),
    start=st.integers(75, 325),
    width=st.integers(1, 110),
    use_json=st.booleans(),
    duration=st.integers(0, 10),
)
@example(origin=1, start=100, width=100, use_json=False, duration=0)
@settings(max_examples=20, deadline=None)
def test_native_otlp_window_returns_exactly_overlapping_spans(
    origin: int, start: int, width: int, use_json: bool, duration: int
) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "trace"
        _write_otlp_trace(
            artifact,
            timestamp_offset=origin,
            json_encoding=use_json,
            duration_ns=duration,
            malformed_window_start=origin + start,
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "inspect_trace_window",
                [PathSource(path=str(artifact), format="otlp")],
                {"start_ns": str(origin + start), "end_ns": str(origin + start + width)},
            )
        finally:
            runtime.close()
    expected = [
        origin + tick
        for tick in (100, 200, 300)
        if (
            start <= tick < start + width
            if duration == 0
            else max(start, tick) < min(start + width, tick + duration)
        )
    ]
    rows = result["blocks"][1]["rows"]
    assert all(row.get("resource_ordinal", 0) == 0 for row in rows)
    assert all(row.get("source_ordinal", 0) < 3 for row in rows)
    assert (
        sorted(int(row["start_time_unix_nano"]) for row in rows if row["table"] == "spans")
        == expected
    )
    assert result["blocks"][0]["values"]["spans_without_valid_interval"] == 2
    assert not result["coverage"]["complete"]


@pytest.mark.process
@given(
    trace_ids=st.lists(st.binary(min_size=16, max_size=16), min_size=2, max_size=2, unique=True),
    span_ids=st.lists(st.binary(min_size=8, max_size=8), min_size=3, max_size=3, unique=True),
)
@example(trace_ids=[bytes(16)] * 2, span_ids=[bytes(8)] * 3)
@settings(max_examples=10, deadline=None)
def test_native_json_and_protobuf_preserve_the_same_otlp_identities(
    trace_ids: list[bytes], span_ids: list[bytes]
) -> None:
    import base64
    import json
    from tempfile import TemporaryDirectory

    from google.protobuf.json_format import MessageToDict, MessageToJson
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    trace_id, linked_trace_id = trace_ids
    span_id, parent_id, linked_span_id = span_ids
    identifiers = {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_id,
        "linked_trace_id": linked_trace_id,
        "linked_span_id": linked_span_id,
    }
    expected_limitations = {f"{key}:all_zero" for key, raw in identifiers.items() if not any(raw)}
    expected_ids = {
        key: raw.hex() if any(raw) else "invalid-" + raw.hex() for key, raw in identifiers.items()
    }
    request = ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    span = scope.spans.add(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_id,
        start_time_unix_nano=1,
        end_time_unix_nano=2,
    )
    span.links.add(trace_id=linked_trace_id, span_id=linked_span_id)
    span.attributes.add(key="traceId").value.bytes_value = trace_id
    document = MessageToDict(request)
    json_span = document["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    json_span.update(
        traceId=trace_id.hex().upper(),
        spanId=span_id.hex(),
        parentSpanId=parent_id.hex().upper(),
        links=[{"traceId": linked_trace_id.hex(), "spanId": linked_span_id.hex().upper()}],
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "trace"
        source = PathSource(path=str(path), format="otlp")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        projections = []
        try:
            for payload in (
                request.SerializeToString(),
                json.dumps(document).encode(),
                MessageToJson(request).encode(),
            ):
                path.write_bytes(payload)
                observed = runtime.analyze("summarize_trace", [source], {})
                assert set(observed["limitations"]) == expected_limitations
                projections.append(observed["blocks"])
        finally:
            runtime.close()

    protobuf, native_json, proto_json = projections
    assert protobuf == native_json == proto_json
    rows = protobuf[1]["rows"]
    (span_row,) = [row for row in rows if row["table"] == "spans"]
    (link_row,) = [row for row in rows if row["table"] == "links"]
    for row, fields in (
        (span_row, ("trace_id", "span_id", "parent_span_id")),
        (link_row, ("trace_id", "span_id", "linked_trace_id", "linked_span_id")),
    ):
        assert {key: row[key] for key in fields} == {key: expected_ids[key] for key in fields}
    assert json.loads(span_row["attributes_json"]) == {
        "traceId": {"type": "bytes", "base64": base64.b64encode(trace_id).decode("ascii")}
    }


@pytest.mark.process
@given(
    start=st.integers(1, 2**63),
    duration=st.integers(0, 3),
    event_at_end=st.lists(st.booleans(), min_size=1, max_size=5),
)
@settings(max_examples=10, deadline=None)
def test_otlp_lifecycle_orders_boundary_events_in_native_order(
    start: int, duration: int, event_at_end: list[bool]
) -> None:
    from tempfile import TemporaryDirectory

    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    request = ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    for trace_number in (2, 1):
        span = scope.spans.add(
            trace_id=trace_number.to_bytes(16),
            span_id=b"i" * 8,
            name=f"span-{trace_number}",
            start_time_unix_nano=start,
            end_time_unix_nano=start + duration,
        )
        for ordinal, at_end in enumerate(event_at_end):
            span.events.add(name=f"event-{ordinal}", time_unix_nano=start + duration * at_end)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "trace"
        path.write_bytes(request.SerializeToString())
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace_lifecycle", [PathSource(path=str(path), format="otlp")], {}
            )
        finally:
            runtime.close()
    rows = result["blocks"][1]["rows"]
    timeline = [(int(row["time_unix_nano"]), row["trace_id"]) for row in rows]
    assert timeline == sorted(timeline)
    for span in scope.spans:
        transitions = [
            (row["transition"], row["operation"])
            for row in rows
            if row["trace_id"] == span.trace_id.hex()
        ]
        assert transitions == [
            ("span_started", span.name),
            *(
                ("span_event", event.name)
                for event in sorted(span.events, key=lambda e: e.time_unix_nano)
            ),
            ("span_ended", span.name),
        ]


@pytest.mark.process
@pytest.mark.parametrize("operation", ["summarize_trace_operations", "summarize_trace_lifecycle"])
@given(
    repeated=st.sampled_from((1, 2, 3, 1_003)),
    padding=st.sampled_from(("resources", "links")),
    duration=st.one_of(st.integers(1, 7), st.integers(2**53, 2**63)),
)
@example(repeated=1, padding="resources", duration=1)
@example(repeated=1_003, padding="links", duration=7)
@example(repeated=1, padding="resources", duration=2**53 + 1)
@example(repeated=3, padding="links", duration=2**53)
@settings(max_examples=4, deadline=None)
def test_otlp_projections_rank_the_full_native_population(
    operation: str, repeated: int, padding: str, duration: int
) -> None:
    from tempfile import TemporaryDirectory

    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    request = ExportTraceServiceRequest()
    if padding == "resources":
        for _ in range(1_001):
            request.resource_spans.add()
    scope = request.resource_spans.add().scope_spans.add()
    durations = [duration + index % 3 for index in range(repeated)]
    for index, span_duration in enumerate(durations):
        start = 50 + index * 10
        span = scope.spans.add(
            name="repeat",
            trace_id=b"t" * 16,
            span_id=(index + 1).to_bytes(8),
            start_time_unix_nano=start,
            end_time_unix_nano=start + span_duration,
        )
    if padding == "links":
        for _ in range(1_001):
            span.links.add(trace_id=b"l" * 16, span_id=b"s" * 8)
    last = scope.spans.add(
        name="late-record",
        trace_id=b"t" * 16,
        span_id=b"z" * 8,
        start_time_unix_nano=10,
        end_time_unix_nano=20_000,
    )
    last.events.add(name="first-event", time_unix_nano=11)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "trace"
        artifact.write_bytes(request.SerializeToString())
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                operation,
                [PathSource(path=str(artifact), format="otlp")],
                {},
                limits=RequestLimits(max_rows=2),
            )
        finally:
            runtime.close()
    metrics, table = result["blocks"]
    if operation == "summarize_trace_operations":
        assert result["coverage"] == {"rows_observed": 2, "rows_returned": 2, "complete": True}
        assert metrics["values"]["span_count"] == repeated + 1
        total = sum(durations)
        mean_ns = Fraction(total, repeated)
        expected = [
            ("late-record", 1, 19_990, 19_990, 19_990),
            (
                "repeat",
                repeated,
                total,
                mean_ns if mean_ns.denominator == 1 else float(mean_ns),
                max(durations),
            ),
        ]
        for row, (name, calls, total_ns, mean, maximum) in zip(
            table["rows"], sorted(expected, key=lambda item: (-item[2], item[0])), strict=True
        ):
            assert (row["operation"], row["call_count"]) == (name, calls)
            assert int(row["total_duration_ns"]) == total_ns
            assert int(row["max_duration_ns"]) == maximum
            actual_mean = row["mean_duration_ns"]
            assert (int(actual_mean) if isinstance(actual_mean, str) else actual_mean) == mean
    else:
        assert result["coverage"] == {
            "rows_observed": 2 * (repeated + 1) + 1,
            "rows_returned": 2,
            "complete": False,
        }
        assert metrics["values"]["event_count"] == 1
        assert [(row["transition"], row["operation"]) for row in table["rows"]] == [
            ("span_started", "late-record"),
            ("span_event", "first-event"),
        ]


@pytest.mark.process
@given(
    raw_id=st.binary(min_size=8, max_size=8),
    invalid=st.sampled_from(["!", " ", ".", "\x00", "é"]),
    extension=st.from_regex(r"future[A-Z][A-Za-z]{0,10}", fullmatch=True),
    value=st.one_of(st.none(), st.integers(), st.lists(st.text(max_size=15), max_size=4)),
)
@settings(max_examples=5, deadline=None)
@example(extension="futureMetadata", value=37, raw_id=b"\xff" * 8, invalid="!")
def test_otlp_json_extensions_preserve_known_trace_evidence(
    extension: str, value: object, raw_id: bytes, invalid: str
) -> None:
    import base64
    import json
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        trace = Path(directory) / "trace"
        _write_otlp_trace(trace, include_event=True, json_encoding=True)
        document = json.loads(trace.read_bytes())
        resource = document["resourceSpans"][0]
        scope = resource["scopeSpans"][0]
        span = scope["spans"][1]
        span["parentSpanId"] = raw_id.hex()
        attribute = {"bytesValue": base64.b64encode(raw_id).decode()}
        span["attributes"] = [{"key": "payload", "value": attribute}]
        trace.write_text(json.dumps(document))
        runtime = AnalysisRuntime()
        sources = [PathSource(path=str(trace), format="otlp")]
        try:
            original = runtime.analyze("summarize_trace", sources, {})
            span["parentSpanId"] = base64.urlsafe_b64encode(raw_id).decode().rstrip("=")
            attribute["bytesValue"] = span["parentSpanId"]
            for message in (document, resource, scope, scope["scope"], span, span["events"][0]):
                message[extension] = {"kind": "unknown-to-this-reader", "payload": value}
            trace.write_text(json.dumps(document))
            extended = runtime.analyze("summarize_trace", sources, {})
            span["parentSpanId"] += invalid
            trace.write_text(json.dumps(document))
            with pytest.raises(RuntimeFailure) as malformed:
                runtime.analyze("summarize_trace", sources, {})
            assert malformed.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()
    assert original["blocks"][0]["values"]["spans_count"] == 3
    assert extended["blocks"] == original["blocks"]


@pytest.mark.process
@pytest.mark.parametrize(
    "document",
    [
        {"resourceLogs": []},
        {"arbitrary": {"spans": []}},
        {"resourceSpans": [{"scopeSpans": [{"spans": [{"kind": "UNRECOGNIZED_KIND"}]}]}]},
        {"resourceSpans": "invalid", "future": 1},
        {"resourceSpans": [{"scopeSpans": [{"spans": [{"parentSpanId": "!!!!"}]}]}]},
        {
            "resourceSpans": [
                {"resource": {"attributes": [{"key": "x", "value": {"bytesValue": "Y!Q=="}}]}}
            ]
        },
    ],
)
def test_otlp_json_rejects_unrecognized_envelopes_and_invalid_known_fields(
    tmp_path: Path, document: dict[str, object]
) -> None:
    import json

    from flameox.runtime_contracts import RuntimeFailure

    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(document))
    runtime = AnalysisRuntime()
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("summarize_trace", [PathSource(path=str(trace), format="otlp")], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
def test_otlp_operations_rank_groups_beyond_the_worker_row_limit() -> None:
    from tempfile import TemporaryDirectory

    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    # The worker receives a row limit of 1,001; more distinct groups prove ranking precedes bounds.
    group_count = 1_005
    request = ExportTraceServiceRequest()
    scope = request.resource_spans.add().scope_spans.add()
    for index in range(group_count):
        scope.spans.add(
            name=f"operation-{index:04d}",
            trace_id=b"t" * 16,
            span_id=(index + 1).to_bytes(8),
            start_time_unix_nano=100,
            end_time_unix_nano=100 + 1 + index % 3,
        )
    scope.spans.add(
        name="slowest-last",
        trace_id=b"t" * 16,
        span_id=b"z" * 8,
        start_time_unix_nano=100,
        end_time_unix_nano=1_000_000,
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "trace"
        artifact.write_bytes(request.SerializeToString())
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_trace_operations",
                [PathSource(path=str(artifact), format="otlp")],
                {},
                limits=RequestLimits(max_rows=2),
            )
        finally:
            runtime.close()
    metrics, table = result["blocks"]
    assert metrics["values"]["operation_count"] == group_count + 1
    assert metrics["values"]["span_count"] == group_count + 1
    assert result["coverage"]["rows_observed"] == group_count + 1
    assert result["coverage"]["rows_returned"] == 2
    assert result["coverage"]["complete"] is False
    assert [row["operation"] for row in table["rows"]] == ["slowest-last", "operation-0002"]


@pytest.mark.parametrize("duplicate", [False, True])
def test_otlp_json_rejects_duplicate_members(tmp_path: Path, duplicate: bool) -> None:
    pytest.importorskip("opentelemetry.proto")
    names = '"name":"declared","name":"override"' if duplicate else '"name":"declared"'
    span = (
        f'{{"traceId":"{"ab" * 16}","spanId":"{"cd" * 8}",{names},'
        '"startTimeUnixNano":"1","endTimeUnixNano":"5"}'
    )
    path = tmp_path / "trace.json"
    path.write_text(f'{{"resourceSpans":[{{"scopeSpans":[{{"spans":[{span}]}}]}}]}}')
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        sources = [PathSource(path=str(path), format="otlp")]
        if duplicate:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_trace_operations", sources, {})
            assert failure.value.code == "DECODE_FAILURE"
        else:
            result = runtime.analyze("summarize_trace_operations", sources, {})
            assert [row["operation"] for row in result["blocks"][1]["rows"]] == ["declared"]
    finally:
        runtime.close()
