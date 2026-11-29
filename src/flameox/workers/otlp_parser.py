from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flameox.canonical import unique_json_object
from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.otlp_contract import OtlpRow


def _read_admitted_bytes(path: Path, *, size_bytes: int, expected_sha256: str) -> bytes:
    message = "The OTLP artifact changed after source admission."
    try:
        with (
            BoundedFileSystem((path.parent,)).open_regular(
                path, max_bytes=size_bytes
            ) as descriptor,
            os.fdopen(descriptor, "rb", closefd=False) as stream,
        ):
            readable = min(size_bytes, os.fstat(descriptor).st_size)
            payload = stream.read(readable + 1)
    except (DomainError, OSError) as error:
        raise DomainError(ErrorCode.MISSING_OR_CHANGED_INPUT, message) from error
    if len(payload) != size_bytes or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise DomainError(ErrorCode.MISSING_OR_CHANGED_INPUT, message)
    return payload


def read_otlp(path: Path, *, size_bytes: int, expected_sha256: str) -> Any:
    payload = _read_admitted_bytes(path, size_bytes=size_bytes, expected_sha256=expected_sha256)
    try:
        from google.protobuf import json_format  # type: ignore[import-untyped]
        from google.protobuf.message import DecodeError  # type: ignore[import-untyped]
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceRequest,
        )
    except ImportError as error:
        raise DomainError(
            ErrorCode.UNAVAILABLE_CAPABILITY,
            "OTLP extraction requires the optional trace provider packages.",
        ) from error
    request = ExportTraceServiceRequest()
    try:
        if payload.lstrip().startswith(b"{"):
            try:
                document = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_json_object)
            except (UnicodeDecodeError, json.JSONDecodeError):
                # Binary protobuf tag/length bytes can resemble whitespace followed by a brace.
                pass
            else:
                if document and not ({"resourceSpans", "resource_spans"} & document.keys()):
                    raise ValueError("Unrecognized OTLP trace envelope")
                _prepare_json_message(document, request.DESCRIPTOR)
                json_format.ParseDict(document, request, ignore_unknown_fields=False)
                return request
        request.ParseFromString(payload)
    except (
        DecodeError,
        json_format.ParseError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
    ) as error:
        raise DomainError(
            ErrorCode.DECODE_FAILURE, "Malformed OTLP protobuf or protobuf JSON."
        ) from error
    return request


_HEX_ID_WIDTHS = {"traceId": 32, "spanId": 16, "parentSpanId": 16}


def _prepare_json_message(document: object, descriptor: Any) -> None:
    if not isinstance(document, dict):
        return
    by_json_name = descriptor.fields_by_camelcase_name
    by_proto_name = descriptor.fields_by_name
    for key in tuple(document):
        field = by_json_name.get(key) or by_proto_name.get(key)
        if field is None:
            # ParseDict's permissive mode also discards invalid names on known enums.
            del document[key]
            continue
        value = document[key]
        if field.message_type is not None:
            for item in value if isinstance(value, list) else (value,):
                _prepare_json_message(item, field.message_type)
            continue
        # OTLP encodes these bytes as hex; the protobuf JSON decoder expects base64.
        width = _HEX_ID_WIDTHS.get(key)
        if (
            width is not None
            and isinstance(value, str)
            and len(value) == width
            and re.fullmatch(r"[0-9a-fA-F]+", value)
        ):
            document[key] = base64.b64encode(bytes.fromhex(value)).decode("ascii")
        elif field.type == field.TYPE_BYTES and isinstance(value, str):
            # ProtoJSON accepts both alphabets with optional padding. Its Python
            # decoder also discards punctuation, which can turn a parent into a root.
            data_length = len(value.rstrip("="))
            if (
                not re.fullmatch(r"[A-Za-z0-9+/_-]*={0,2}", value)
                or data_length % 4 == 1
                or (data_length != len(value) and len(value) % 4 != 0)
            ):
                raise ValueError("Invalid base64 in OTLP bytes field")


@dataclass
class SpanDiagnostics:
    identities: set[tuple[str, str]] = field(default_factory=set)
    messages: set[str] = field(default_factory=set)
    spans_without_valid_interval: int = 0

    def warn(self, message: str) -> None:
        # Reserve room for a summary and projection-wide limitations in the worker response.
        if len(self.messages) < 1_000:
            self.messages.add(message)
        elif message not in self.messages:
            self.messages.add("Additional OTLP diagnostic details were omitted.")

    def identifier(self, raw: bytes, width: int, label: str) -> str:
        if len(raw) != width:
            self.warn(f"{label}:invalid_length:{len(raw)}")
            return f"invalid-{raw.hex()}"
        if not any(raw):
            self.warn(f"{label}:all_zero")
            return f"invalid-{raw.hex()}"
        return raw.hex()

    def span_ids(self, span: Any, ordinal: int) -> tuple[str, str, str | None]:
        trace_id = self.identifier(span.trace_id, 16, "trace_id")
        span_id = self.identifier(span.span_id, 8, "span_id")
        parent = (
            self.identifier(span.parent_span_id, 8, "parent_span_id")
            if span.parent_span_id
            else None
        )
        identity = (trace_id, span_id)
        if identity in self.identities:
            self.warn(f"span:{ordinal}:duplicate_identity")
        self.identities.add(identity)
        if not span.start_time_unix_nano or not span.end_time_unix_nano:
            self.warn(f"span:{ordinal}:missing_timestamp")
        elif span.end_time_unix_nano < span.start_time_unix_nano:
            self.warn(f"span:{ordinal}:end_before_start")
        return trace_id, span_id, parent


def span_duration(start: int, end: int) -> int | None:
    return end - start if start and end and end >= start else None


def inventory_rows(
    request: Any, diagnostics: SpanDiagnostics, *, start_ns: int | None, end_ns: int | None
) -> Iterator[tuple[str, OtlpRow]]:
    source_ordinal = 0
    windowed = start_ns is not None and end_ns is not None
    for resource_ordinal, resource_spans in enumerate(request.resource_spans):
        resource = resource_spans.resource
        resource_row: OtlpRow = {
            "resource_ordinal": resource_ordinal,
            "schema_url": resource_spans.schema_url or None,
            "attributes_json": _json(_attributes(resource.attributes)),
            "dropped_attributes_count": resource.dropped_attributes_count,
        }
        resource_added = False
        if not windowed:
            yield "resources", resource_row
            resource_added = True
        for scope_ordinal, scope_spans in enumerate(resource_spans.scope_spans):
            scope = scope_spans.scope
            scope_row: OtlpRow = {
                "resource_ordinal": resource_ordinal,
                "scope_ordinal": scope_ordinal,
                "name": scope.name,
                "version": scope.version or None,
                "schema_url": scope_spans.schema_url or None,
                "attributes_json": _json(_attributes(scope.attributes)),
                "dropped_attributes_count": scope.dropped_attributes_count,
            }
            scope_added = False
            if not windowed:
                yield "scopes", scope_row
                scope_added = True
            for span in scope_spans.spans:
                start = int(span.start_time_unix_nano)
                end = int(span.end_time_unix_nano)
                duration = span_duration(start, end)
                if start_ns is not None and end_ns is not None:
                    if duration is None:
                        diagnostics.spans_without_valid_interval += 1
                        source_ordinal += 1
                        continue
                    instant_at_start = duration == 0 and start == start_ns
                    if start >= end_ns or (end <= start_ns and not instant_at_start):
                        source_ordinal += 1
                        continue
                if not resource_added:
                    yield "resources", resource_row
                    resource_added = True
                if not scope_added:
                    yield "scopes", scope_row
                    scope_added = True
                trace_id, span_id, parent_id = diagnostics.span_ids(span, source_ordinal)
                yield (
                    "spans",
                    {
                        "resource_ordinal": resource_ordinal,
                        "scope_ordinal": scope_ordinal,
                        "source_ordinal": source_ordinal,
                        "trace_id": trace_id,
                        "span_id": span_id,
                        "parent_span_id": parent_id,
                        "name": span.name,
                        "kind": int(span.kind),
                        "start_time_unix_nano": start,
                        "end_time_unix_nano": end,
                        "duration_ns": duration,
                        "trace_state": span.trace_state,
                        "flags": int(span.flags),
                        "status_code": int(span.status.code),
                        "status_message": span.status.message,
                        "attributes_json": _json(_attributes(span.attributes)),
                        "dropped_attributes_count": span.dropped_attributes_count,
                        "dropped_events_count": span.dropped_events_count,
                        "dropped_links_count": span.dropped_links_count,
                    },
                )
                for event_ordinal, event in enumerate(span.events):
                    yield (
                        "events",
                        {
                            "trace_id": trace_id,
                            "span_id": span_id,
                            "source_ordinal": source_ordinal,
                            "event_ordinal": event_ordinal,
                            "time_unix_nano": int(event.time_unix_nano),
                            "name": event.name,
                            "attributes_json": _json(_attributes(event.attributes)),
                            "dropped_attributes_count": event.dropped_attributes_count,
                        },
                    )
                for link_ordinal, link in enumerate(span.links):
                    yield (
                        "links",
                        {
                            "trace_id": trace_id,
                            "span_id": span_id,
                            "source_ordinal": source_ordinal,
                            "link_ordinal": link_ordinal,
                            "linked_trace_id": diagnostics.identifier(
                                link.trace_id, 16, "linked_trace_id"
                            ),
                            "linked_span_id": diagnostics.identifier(
                                link.span_id, 8, "linked_span_id"
                            ),
                            "trace_state": link.trace_state,
                            "flags": int(link.flags),
                            "attributes_json": _json(_attributes(link.attributes)),
                            "dropped_attributes_count": link.dropped_attributes_count,
                        },
                    )
                source_ordinal += 1


def _json(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _attributes(values: Any) -> dict[str, Any]:
    return {item.key: _any_value(item.value) for item in values}


def _any_value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    if kind == "string_value":
        return value.string_value
    if kind == "bool_value":
        return value.bool_value
    if kind == "int_value":
        return value.int_value
    if kind == "double_value":
        number = value.double_value
        if math.isfinite(number):
            return number
        label = "NaN" if math.isnan(number) else "Infinity" if number > 0 else "-Infinity"
        return {"type": "double", "value": label}
    if kind == "bytes_value":
        return {"type": "bytes", "base64": base64.b64encode(value.bytes_value).decode("ascii")}
    if kind == "array_value":
        return [_any_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return _attributes(value.kvlist_value.values)
    return None
