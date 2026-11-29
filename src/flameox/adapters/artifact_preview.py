"""Native format readers for generic artifact previews."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from flameox.adapters.json_preview import iter_json_rows, project_json_decimal
from flameox.canonical import unique_json_object
from flameox.filesystem import open_text
from flameox.source_files import directory_files


def iter_preview_rows(path: Path, format_name: str) -> Iterator[dict[str, Any]]:
    if path.is_dir():
        for item in directory_files(path):
            yield {"path": item.relative_to(path).as_posix(), "size_bytes": item.stat().st_size}
    elif format_name == "parquet":
        from flameox.adapters.parquet import open_parquet, parquet_rows

        with open_parquet(path) as parquet:
            yield from parquet_rows(parquet, batch_size=256)
    elif format_name == "csv":
        with open_text(path, newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, strict=True)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)):
                raise ValueError("CSV headers must be distinct")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("CSV row does not match its headers")
                yield dict(row)
    elif format_name in {"jsonl", "pytest", "observations"}:
        with open_text(path, encoding="utf-8") as stream:
            for line in stream:
                if format_name != "jsonl" and not line.strip():
                    continue
                value = json.loads(
                    line, parse_float=project_json_decimal, object_pairs_hook=unique_json_object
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
