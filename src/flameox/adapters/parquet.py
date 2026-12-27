"""Read Arrow rows only when field names identify each value unambiguously."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import anyio
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from flameox.filesystem import open_binary
from flameox.providers.contracts import ProviderFailure


@dataclass(frozen=True)
class ParquetTable:
    row_count: int
    rows: Iterator[dict[str, Any]]


@contextmanager
def open_parquet(path: Path, *, batch_size: int) -> Iterator[ParquetTable]:
    with open_binary(path) as stream, pa.PythonFile(stream) as source:
        reader = pq.ParquetFile(source)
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
        yield ParquetTable(reader.metadata.num_rows, _parquet_rows(reader, source, batch_size))


class _ZonedNanosecondScalar(pa.ExtensionScalar):
    def as_py(self, **_kwargs: Any) -> str | None:
        stamp = self.value
        if stamp is None:
            return None
        assert isinstance(stamp, pa.TimestampScalar) and stamp.value is not None
        seconds, nanos = divmod(stamp.value, 10**9)
        zone = stamp.type.tz
        if zone.startswith(("+", "-")):
            tz = datetime.strptime(zone, "%z").tzinfo
        else:
            # Arrow's timezone database knows historical offsets down to the second.
            instant = pa.scalar(seconds, type=pa.timestamp("s", zone))
            # The stubs specialize this kernel to microseconds. It accepts all timestamp units.
            local_seconds = pc.local_timestamp(instant).value  # type: ignore[arg-type]
            assert local_seconds is not None
            tz = timezone(timedelta(seconds=local_seconds - seconds))
        civil = (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)).astimezone(tz)
        return f"{civil:%Y-%m-%d %H:%M:%S}.{nanos:09d}{civil:%z}"


class _ZonedNanoseconds(pa.ExtensionType):
    """Format zoned values at whole-second precision before reattaching their fraction."""

    def __init__(self, dtype: pa.TimestampType) -> None:
        super().__init__(dtype, "flameox.zoned-nanoseconds")

    def __arrow_ext_serialize__(self) -> bytes:
        return b""

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> _ZonedNanoseconds:
        assert isinstance(storage_type, pa.TimestampType)
        return cls(storage_type)

    def __arrow_ext_scalar_class__(self) -> type[_ZonedNanosecondScalar]:
        return _ZonedNanosecondScalar


def _projection_type(dtype: pa.DataType) -> pa.DataType:
    # Format nanoseconds before Python's temporal types lose precision.
    if isinstance(dtype, pa.TimestampType) and dtype.unit == "ns" and dtype.tz not in (None, "UTC"):
        return _ZonedNanoseconds(dtype)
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


def _validate_int96(fine: Any, coarse: Any) -> None:
    if not fine.is_valid or fine.type == coarse.type:
        return
    if isinstance(fine, pa.TimestampScalar):
        # The ns decoder returns the low 64 bits. A timestamp in the supported
        # range must recover the independently decoded second by floor division.
        if fine.value is None or fine.value // 10**9 != coarse.value:
            raise ValueError("INT96 timestamp does not fit the nanosecond projection")
    elif isinstance(fine, pa.StructScalar):
        for field in fine.type:
            _validate_int96(fine[field.name], coarse[field.name])
    else:
        # Map children are key/value structs. Lists contain their item scalars.
        for child, other in zip(fine.values, coarse.values, strict=True):
            _validate_int96(child, other)


def _parquet_rows(
    reader: pq.ParquetFile, source: pa.NativeFile, batch_size: int
) -> Iterator[dict[str, Any]]:
    schema = reader.schema_arrow
    projected = pa.schema([field.with_type(_projection_type(field.type)) for field in schema])
    try:
        columns: list[str] = []
        coarse_rows: Iterator[Any] = iter(())
        physical = reader.schema
        if any(physical.column(i).physical_type == "INT96" for i in range(len(physical))):
            coarse = pq.ParquetFile(source, coerce_int96_timestamp_unit="s")
            coarse_schema = coarse.schema_arrow
            columns = [f.name for f in schema if f.type != coarse_schema.field(f.name).type]
            coarse_rows = (
                row
                for group in coarse.iter_batches(batch_size=batch_size, columns=columns)
                for row in group.to_struct_array()
            )
        for batch in reader.iter_batches(batch_size=batch_size):
            # Synchronous CLI reads have no AnyIO cancellation scope.
            with suppress(RuntimeError):
                anyio.from_thread.check_cancelled()
            # Python time conversion wraps out-of-range clock ticks into the day.
            batch.validate(full=True)
            if columns:
                for index in range(batch.num_rows):
                    native = next(coarse_rows)
                    for name in columns:
                        _validate_int96(batch.column(name)[index], native[name])
            rendered = batch.cast(projected) if projected != schema else batch
            yield from rendered.to_pylist()
    except (pa.ArrowException, OverflowError, ValueError, KeyError, StopIteration) as error:
        raise ProviderFailure("DECODE_FAILURE", "Parquet values could not be decoded.") from error
