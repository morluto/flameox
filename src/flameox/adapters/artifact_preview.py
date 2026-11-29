"""Native format readers for generic artifact previews."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from typing import Any

from flameox.adapters.json_preview import iter_json_rows, project_json_decimal
from flameox.canonical import unique_json_object
from flameox.filesystem import open_binary, open_text
from flameox.runtime_contracts import RuntimeFailure
from flameox.source_files import NativeSource, directory_files


def iter_preview_rows(source: NativeSource) -> Iterator[dict[str, Any]]:
    path, format_name = source.path, source.format
    if source.directory_members is not None or source.directory_file_count is not None:
        try:
            current = directory_files(path, max_files=source.directory_file_count)
        except RuntimeFailure as error:
            raise RuntimeFailure(
                "MISSING_OR_CHANGED_INPUT", f"Directory changed before preview: {path}"
            ) from error
        if source.directory_members is not None:
            current_names = {item.relative_to(path).as_posix() for item in current}
            admitted_names = {member.relative_path for member in source.directory_members}
            if current_names != admitted_names:
                raise RuntimeFailure(
                    "MISSING_OR_CHANGED_INPUT", f"Directory changed before preview: {path}"
                )
            for member in source.directory_members:
                yield {"path": member.relative_path, "size_bytes": member.size_bytes}
        else:
            for item in current:
                yield {"path": item.relative_to(path).as_posix(), "size_bytes": item.stat().st_size}
    elif path.is_dir():
        raise RuntimeFailure("MISSING_OR_CHANGED_INPUT", f"Input changed before preview: {path}")
    elif format_name == "parquet":
        from flameox.adapters.parquet import open_parquet

        with open_parquet(path, batch_size=256) as parquet:
            yield from parquet.rows
    elif format_name == "csv":
        with open_text(path, newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, strict=True)
            headers = next(reader, [])
            if len(headers) != len(set(headers)):
                raise ValueError("CSV headers must be distinct")
            for row in reader:
                yield dict(zip(headers, row, strict=True))
    elif format_name in {"jsonl", "pytest", "observations"}:
        with open_binary(path) as records:
            for record in records:
                if format_name != "jsonl" and not record.strip():
                    continue
                value = json.loads(
                    record.decode("utf-8"),
                    parse_float=project_json_decimal,
                    object_pairs_hook=unique_json_object,
                )
                yield value if isinstance(value, dict) else {"value": value}
    elif format_name in {
        "json",
        "sarif",
        "pyperf",
        "nvbench",
        "kernel-validation",
        "coverage",
    }:
        yield from iter_json_rows(path)
    else:
        with open_text(path, encoding="utf-8", errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                yield {"line": number, "text": line.rstrip("\n")}
