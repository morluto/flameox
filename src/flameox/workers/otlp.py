from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from heapq import nsmallest
from pathlib import Path
from typing import Any

from flameox.workers.otlp_contract import (
    OTLP_WORKER,
    OtlpInventoryCounts,
    OtlpLifecycleCounts,
    OtlpOperation,
    OtlpOperationCounts,
    OtlpRow,
    OtlpWorkerRequest,
    OtlpWorkerResult,
)
from flameox.workers.otlp_parser import SpanDiagnostics, inventory_rows, read_otlp, span_duration
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker


def _handle(request: OtlpWorkerRequest, _job_root: Path) -> OtlpWorkerResult:
    trace = read_otlp(
        Path(request.artifact_path),
        size_bytes=request.artifact_size_bytes,
        expected_sha256=request.artifact_sha256,
    )
    diagnostics = SpanDiagnostics()
    if request.operation in {OtlpOperation.SUMMARY, OtlpOperation.WINDOW}:
        return _inventory(trace, diagnostics, request)
    spans = (
        span
        for resource in trace.resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    )
    if request.operation is OtlpOperation.OPERATIONS:
        return _operations(spans, diagnostics, request.row_limit)
    return _lifecycle(spans, diagnostics, request.row_limit)


def _inventory(
    trace: Any, diagnostics: SpanDiagnostics, request: OtlpWorkerRequest
) -> OtlpWorkerResult:
    tables: dict[str, list[OtlpRow]] = {
        "resources": [],
        "scopes": [],
        "spans": [],
        "events": [],
        "links": [],
    }
    counts: Counter[str] = Counter()
    observed = 0
    for table, row in inventory_rows(
        trace, diagnostics, start_ns=request.start_ns, end_ns=request.end_ns
    ):
        observed += 1
        counts[table] += 1
        if observed > request.row_limit:
            diagnostics.messages.add("otlp_row_limit_exceeded")
            break
        tables[table].append({"table": table, **row})
    if malformed := diagnostics.spans_without_valid_interval:
        diagnostics.messages.add(f"Skipped {malformed} span(s) without a valid time interval.")
    return OtlpWorkerResult(
        rows=tuple(row for rows in tables.values() for row in rows),
        metrics=OtlpInventoryCounts(
            resources_count=counts["resources"],
            scopes_count=counts["scopes"],
            spans_count=counts["spans"],
            events_count=counts["events"],
            links_count=counts["links"],
            counts_are_lower_bounds=observed > request.row_limit,
            spans_without_valid_interval=diagnostics.spans_without_valid_interval
            if request.operation is OtlpOperation.WINDOW
            else None,
        ),
        limitations=tuple(sorted(diagnostics.messages)),
    )


def _operations(spans: Iterator[Any], diagnostics: SpanDiagnostics, limit: int) -> OtlpWorkerResult:
    aggregates: dict[tuple[str, int, int], list[int]] = defaultdict(lambda: [0, 0, 0])
    span_count = missing = 0
    for span in spans:
        diagnostics.span_ids(span, span_count)
        span_count += 1
        duration = span_duration(span.start_time_unix_nano, span.end_time_unix_nano)
        if duration is None:
            missing += 1
            continue
        key = (span.name, span.kind, span.status.code)
        aggregate = aggregates[key]
        aggregate[0] += 1
        aggregate[1] += duration
        aggregate[2] = max(aggregate[2], duration)
    if missing:
        diagnostics.messages.add(f"{missing} span(s) without a valid duration were omitted.")
    rows: list[OtlpRow] = []
    for (name, kind, status), (calls, total, maximum) in nsmallest(
        limit, aggregates.items(), key=lambda item: (-item[1][1], item[0])
    ):
        whole_ns, remainder = divmod(total, calls)
        rows.append(
            {
                "operation": name,
                "span_kind": kind,
                "status_code": status,
                "call_count": calls,
                "total_duration_ns": total,
                "mean_duration_ns": total / calls if remainder else whole_ns,
                "max_duration_ns": maximum,
            }
        )
    return OtlpWorkerResult(
        metrics=OtlpOperationCounts(
            operation_count=len(aggregates), span_count=span_count, missing_duration_count=missing
        ),
        rows=tuple(rows),
        limitations=tuple(sorted(diagnostics.messages)),
    )


def _lifecycle(spans: Iterator[Any], diagnostics: SpanDiagnostics, limit: int) -> OtlpWorkerResult:
    span_count = event_count = transition_count = 0

    def transitions() -> Iterator[tuple[tuple[int, str, str, int], OtlpRow]]:
        nonlocal span_count, event_count, transition_count
        for span in spans:
            trace_id, span_id, parent_id = diagnostics.span_ids(span, span_count)
            span_count += 1
            base: OtlpRow = {
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_id,
                "operation": span.name,
            }
            start, end = span.start_time_unix_nano, span.end_time_unix_nano
            if start:
                transition_count += 1
                yield (
                    (start, span_id, trace_id, 0),
                    {**base, "transition": "span_started", "time_unix_nano": start},
                )
            for event in span.events:
                timestamp = event.time_unix_nano
                event_count += 1
                transition_count += 1
                yield (
                    (timestamp, span_id, trace_id, 1),
                    {
                        **base,
                        "parent_span_id": None,
                        "operation": event.name,
                        "transition": "span_event",
                        "time_unix_nano": timestamp,
                    },
                )
            if end:
                transition_count += 1
                yield (
                    (end, span_id, trace_id, 2),
                    {**base, "transition": "span_ended", "time_unix_nano": end},
                )

    earliest = nsmallest(limit, transitions(), key=lambda entry: entry[0])
    return OtlpWorkerResult(
        metrics=OtlpLifecycleCounts(
            transition_count=transition_count, span_count=span_count, event_count=event_count
        ),
        rows=tuple(row for _, row in earliest),
        limitations=tuple(sorted(diagnostics.messages)),
    )


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=OTLP_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="OTLP artifact is invalid",
            caught=(OSError, TypeError, ValueError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
