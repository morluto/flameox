"""Read Arrow rows only when field names identify each value unambiguously."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pyarrow.parquet as pq

from flameox.filesystem import open_binary
from flameox.providers.contracts import ProviderFailure


@contextmanager
def open_parquet(path: Path) -> Iterator[pq.ParquetFile]:
    with open_binary(path) as stream:
        reader = pq.ParquetFile(stream)
        groups = [list(reader.schema_arrow)]
        while groups:
            fields = groups.pop()
            if len({field.name for field in fields}) != len(fields):
                raise ProviderFailure(
                    "DECODE_FAILURE", "Parquet field names must be distinct within each record."
                )
            for field in fields:
                if field.type.num_fields:
                    groups.append([field.type.field(i) for i in range(field.type.num_fields)])
        yield reader
