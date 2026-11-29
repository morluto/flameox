"""Native format readers for generic artifact previews."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Generator
from typing import Any, BinaryIO

from flameox.adapters.json_preview import iter_json_rows, project_json_decimal
from flameox.adapters.text_preview import iter_text_fragments
from flameox.canonical import unique_json_object

_JSON_OBJECT_FORMATS = {"json", "sarif", "pyperf", "nvbench", "kernel-validation", "coverage"}


def iter_preview_rows(
    stream: BinaryIO, format_name: str, *, text_fragment_chars: int | None = None
) -> Generator[dict[str, Any], None, None]:
    if format_name in {"jsonl", "pytest", "observations"}:
        for record in stream:
            if format_name != "jsonl" and not record.strip():
                continue
            value = json.loads(
                record.decode("utf-8"),
                parse_float=project_json_decimal,
                object_pairs_hook=unique_json_object,
            )
            yield value if isinstance(value, dict) else {"value": value}
    elif format_name in _JSON_OBJECT_FORMATS:
        yield from iter_json_rows(stream)
    elif format_name == "csv":
        text = io.TextIOWrapper(stream, newline="", encoding="utf-8")
        try:
            reader = csv.reader(text, strict=True)
            headers = next(reader, [])
            if len(headers) != len(set(headers)):
                raise ValueError("CSV headers must be distinct")
            for row in reader:
                yield dict(zip(headers, row, strict=True))
        finally:
            text.detach()
    else:
        newline = "\n" if text_fragment_chars is not None else None
        text = io.TextIOWrapper(stream, encoding="utf-8", errors="replace", newline=newline)
        try:
            if text_fragment_chars is not None:
                yield from iter_text_fragments(text, text_fragment_chars)
            else:
                for number, line in enumerate(text, 1):
                    yield {"line": number, "text": line.rstrip("\n")}
        finally:
            text.detach()
