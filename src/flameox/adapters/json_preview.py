"""Single-pass preview projection over literal JSON events."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO

from ijson.common import ObjectBuilder

from flameox.adapters.json_events import checked_json_events
from flameox.filesystem import open_binary
from flameox.runtime_contracts import MAX_SAFE_JSON_INTEGER

type Event = tuple[str, Any]


def _value_events(events: Iterator[Event], first: Event) -> Iterator[Event]:
    """Consume exactly one value, without interpreting map keys as paths."""
    yield first
    depth = int(first[0] in {"start_array", "start_map"})
    while depth:
        event = next(events)
        if event[0] in {"start_array", "start_map"}:
            depth += 1
        elif event[0] in {"end_array", "end_map"}:
            depth -= 1
        yield event


def _array_rows(events: Iterator[Event]) -> Iterator[dict[str, Any]]:
    for first in events:
        if first[0] == "end_array":
            return
        builder = ObjectBuilder()
        for event, value in _value_events(events, first):
            builder.event(event, value)
        value = builder.value
        yield value if isinstance(value, dict) else {"value": value}


def project_json_decimal(token: Decimal | str) -> float | str:
    """Keep numeric JSON when its serialized value round-trips, else return exact decimal text."""
    value = Decimal(token)
    integral = value.to_integral_value()
    if value == integral and value.copy_abs() > MAX_SAFE_JSON_INTEGER:
        # Scientific notation can express a large exponent without allocating its expanded digits.
        return str(integral)
    projected = float(value)
    return projected if Decimal(str(projected)) == value else str(value)


def _preview_events(stream: BinaryIO) -> Iterator[Event]:
    # The float-mode backend also restricts integer tokens to machine width.
    for event, value in checked_json_events(stream):
        if isinstance(value, Decimal):
            value = project_json_decimal(value)
        yield event, value


def iter_json_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Stream array elements, object sections, or a scalar root in document order."""
    with open_binary(path) as stream:
        events = _preview_events(stream)
        first = next(events)
        if first[0] == "start_array":
            yield from _array_rows(events)
        elif first[0] == "start_map":
            for event, key in events:
                if event == "end_map":
                    break
                first = next(events)
                if first[0] == "start_array":
                    for row in _array_rows(events):
                        if "section" in row:
                            row = {"value": row}
                        yield {"section": key, **row}
                elif first[0] == "start_map":
                    for _ in _value_events(events, first):
                        pass
                    yield {"key": key, "value_type": "object"}
                else:
                    yield {"key": key, "value": first[1]}
        else:
            yield {"value": first[1]}
        # Drive the parser through EOF so trailing garbage cannot look complete.
        for _ in events:
            raise ValueError("Unexpected trailing JSON value")
