"""Read Arrow rows only when field names identify each value unambiguously."""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow as pa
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


def _projection_type(dtype: pa.DataType) -> pa.DataType:
    # Format nanoseconds before Python's temporal types lose precision.
    if isinstance(dtype, pa.Time64Type | pa.TimestampType | pa.DurationType) and dtype.unit == "ns":
        return pa.string()
    if isinstance(dtype, pa.StructType):
        return pa.struct([field.with_type(_projection_type(field.type)) for field in dtype])
    if isinstance(dtype, pa.ListType | pa.LargeListType | pa.FixedSizeListType):
        item = dtype.value_field.with_type(_projection_type(dtype.value_type))
        if isinstance(dtype, pa.LargeListType):
            return pa.large_list(item)
        return pa.list_(item, dtype.list_size if isinstance(dtype, pa.FixedSizeListType) else -1)
    if isinstance(dtype, pa.MapType):
        key = _projection_type(dtype.key_type)
        item_type = _projection_type(dtype.item_type)
        if key != dtype.key_type or item_type != dtype.item_type:
            return pa.map_(key, item_type, dtype.keys_sorted)
    return dtype


def parquet_rows(
    reader: pq.ParquetFile, *, batch_size: int
) -> Generator[dict[str, Any], None, None]:
    schema = reader.schema_arrow
    projected = pa.schema([field.with_type(_projection_type(field.type)) for field in schema])
    try:
        for batch in reader.iter_batches(batch_size=batch_size):
            # Python time conversion wraps out-of-range clock ticks into the day.
            batch.validate(full=True)
            if projected != schema:
                batch = batch.cast(projected)
            yield from batch.to_pylist()
    except (pa.ArrowException, OverflowError, ValueError, KeyError) as error:
        raise ProviderFailure("DECODE_FAILURE", "Parquet values could not be decoded.") from error
