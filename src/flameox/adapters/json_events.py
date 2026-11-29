"""Streaming JSON locations with literal object keys and distinct array positions."""

from __future__ import annotations

import re
from collections.abc import Iterator
from decimal import InvalidOperation
from typing import Any, BinaryIO

import ijson
from ijson.common import ObjectBuilder

from flameox.runtime_errors import DomainError, ErrorCode

_MAX_LIVE_NAMES_AND_OBJECTS = 65_536
_MAX_LIVE_NAME_CHARS = 1_048_576


type JsonLocation = tuple[str | None, ...]


class DuplicateJsonKeyError(ValueError):
    """Raised when one JSON object declares the same member name twice."""


# Before YAJL decodes strings, distinguish escaped backslashes, UTF-16 pairs and
# unpaired surrogate escapes. Other escapes and JSON syntax belong to the parser.
_SURROGATE_ESCAPE = re.compile(
    rb"\\\\|\\u[dD][89abAB][0-9A-Fa-f]{2}(?:\\u[dD][c-fC-F][0-9A-Fa-f]{2})?"
    rb"|\\u[dD][c-fC-F][0-9A-Fa-f]{2}"
)


class _UnicodeScalarReader:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.lookahead = bytearray()
        self.checked = 0

    def read(self, size: int) -> bytes:
        if size == 0:
            return b""
        # A pair occupies twelve ASCII bytes. Validate any escape starting in
        # this read, even when its remaining eleven bytes fall in the next read.
        data = self.lookahead
        while len(data) < size + 11:
            chunk = self.stream.read(size + 11 - len(data))
            if not chunk:
                break
            data.extend(chunk)
        end = min(len(data), size)
        checked = self.checked
        # Ordinary escapes need no scan unless a backslash pair crosses the read boundary.
        if b"\\ud" in data or b"\\uD" in data or data[end - 1 : end + 1] == b"\\\\":
            for escape in _SURROGATE_ESCAPE.finditer(data, checked):
                if escape.start() >= end:
                    break
                checked = escape.end()
                if checked - escape.start() == 6:
                    raise ValueError("Unpaired surrogate escape in JSON string")
        self.checked = max(0, checked - end)
        self.lookahead = data[end:]
        return bytes(data[:end])


def checked_json_events(stream: BinaryIO) -> Iterator[tuple[str, Any]]:
    # An object can be scanned without producing a row. Bound the names held
    # across all still-open objects, releasing its entire budget on end_map.
    objects: list[tuple[set[str], int, int]] = []
    live_entries = live_chars = 0
    try:
        for event, value in ijson.basic_parse(_UnicodeScalarReader(stream)):
            if event == "start_map":
                objects.append((set(), live_entries, live_chars))
                live_entries += 1
            elif event == "map_key":
                names = objects[-1][0]
                if value in names:
                    raise DuplicateJsonKeyError("Duplicate JSON object key")
                live_entries += 1
                live_chars += len(value)
                names.add(value)
            elif event == "end_map":
                _, live_entries, live_chars = objects.pop()
            if live_entries > _MAX_LIVE_NAMES_AND_OBJECTS or live_chars > _MAX_LIVE_NAME_CHARS:
                raise DomainError(
                    ErrorCode.LIMIT_EXCEEDED, "JSON input exceeds its live object-name budget"
                )

            yield event, value
    except (InvalidOperation, OverflowError) as error:
        raise ijson.JSONError("JSON number is outside the decoder range") from error


def parse_json_events(stream: BinaryIO) -> Iterator[tuple[JsonLocation, str, Any]]:
    path: list[str | None] = []
    for event, value in checked_json_events(stream):
        if event == "map_key":
            location = tuple(path[:-1])
            path[-1] = value
        elif event in {"end_map", "end_array"}:
            path.pop()
            location = tuple(path)
        else:
            location = tuple(path)
            if event in {"start_map", "start_array"}:
                path.append(None)
        yield location, event, value


def json_items(stream: BinaryIO, location: JsonLocation) -> Iterator[Any]:
    builder: ObjectBuilder | None = None
    depth = 0
    for current, event, value in parse_json_events(stream):
        if builder is None:
            if current != location or event in {"end_map", "end_array", "map_key"}:
                continue
            builder = ObjectBuilder()
        builder.event(event, value)
        if event in {"start_map", "start_array"}:
            depth += 1
        elif event in {"end_map", "end_array"}:
            depth -= 1
        if depth == 0:
            yield builder.value
            builder = None
