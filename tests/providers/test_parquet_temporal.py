from __future__ import annotations

from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


def _project_row(operation: str, table: pa.Table, *, int96: bool = False) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "tables"
        bundle.mkdir()
        path = bundle / "CUDA_GPU_KERN_SUM.parquet"
        pq.write_table(table, path, use_deprecated_int96_timestamps=int96)
        source = (
            PathSource(path=str(path), format="parquet")
            if operation == "preview_artifact"
            else PathSource(path=str(bundle), format="nsys-parquet")
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            page = runtime.analyze(operation, [source], {})
            (row,) = page["blocks"][1]["rows"]
            assert isinstance(row, dict)
            return row
        finally:
            runtime.close()


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@given(
    samples=st.lists(
        st.tuples(st.integers(0, 999_999_999), st.none() | st.integers(-(2**63), 2**63 - 1)),
        min_size=1,
        max_size=8,
    )
)
@example(samples=[(1, -(2**63)), (2, 2**63 - 1), (123_456_789, -1), (0, None), (0, 1_000)])
@settings(max_examples=12, deadline=None)
def test_parquet_preserves_nanosecond_times_in_nested_rows(
    operation: str, samples: list[tuple[int, int | None]]
) -> None:
    fields = pa.struct(
        [
            ("clock", pa.time64("ns")),
            ("instant", pa.timestamp("ns", "UTC")),
            ("elapsed", pa.duration("ns")),
        ]
    )
    values = [None, *[{"clock": n, "instant": n, "elapsed": t} for n, t in samples]]
    row = _project_row(operation, pa.table({"samples": pa.array([values], type=pa.list_(fields))}))
    assert row["samples"] == [
        None,
        *[
            {
                "clock": f"00:00:00.{n:09d}",
                "instant": f"1970-01-01 00:00:00.{n:09d}Z",
                "elapsed": str(t) if t is not None else None,
            }
            for n, t in samples
        ],
    ]


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@given(
    ticks=st.integers(-(2**63), 2**63 - 1),
    zone=st.sampled_from(["Europe/Paris", "Africa/Monrovia", "+14:00", "-14:00"]),
)
@example(ticks=-2_208_988_800_000_000_001, zone="Europe/Paris")
@example(ticks=-2_208_988_800_000_000_001, zone="Africa/Monrovia")
@example(ticks=9_222_253_200_000_000_000, zone="Europe/Paris")
@example(ticks=2**63 - 1, zone="+14:00")
@example(ticks=-(2**63), zone="-14:00")
@settings(max_examples=8, deadline=None)
def test_zoned_parquet_timestamps_preserve_civil_time_and_instant(
    operation: str, ticks: int, zone: str
) -> None:
    dtype = pa.list_(pa.timestamp("ns", zone))
    row = _project_row(operation, pa.table({"times": pa.array([[None, ticks]], type=dtype)}))
    missing, rendered = row["times"]
    assert missing is None
    clock, fraction_and_offset = rendered.split(".")
    fraction, offset = fraction_and_offset[:9], fraction_and_offset[9:]
    assert len(fraction) == 9 and fraction.isdigit()
    civil = datetime.fromisoformat(clock + offset)
    elapsed = civil - datetime(1970, 1, 1, tzinfo=UTC)
    assert (elapsed.days * 86400 + elapsed.seconds) * 10**9 + int(fraction) == ticks
    if zone.startswith(("+", "-")):
        assert offset == zone.replace(":", "")
    elif ticks == -2_208_988_800_000_000_001:
        assert offset == {"Europe/Paris": "+000921", "Africa/Monrovia": "-004308"}[zone]


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@given(day=st.dates(), micros=st.integers(0, 999_999))
@example(day=date(1500, 1, 1), micros=123_456)
@example(day=date(2500, 7, 6), micros=999_999)
@example(day=date(1969, 12, 31), micros=0)
@example(day=date(2025, 7, 6), micros=123456)
@settings(max_examples=8, deadline=None)
def test_legacy_int96_timestamp_range(operation: str, day: date, micros: int) -> None:
    # Older Arrow writers encode pre-epoch sub-day values inconsistently. Whole
    # days are portable fixtures across the supported writer versions.
    wide = datetime.combine(day, time(0, 0, 0, micros if day.year >= 1970 else 0))
    entries = pa.map_(pa.string(), pa.timestamp("us"))
    dtype = pa.list_(pa.struct([("observed", entries)]))
    data = pa.array([[None, {"observed": [("t", wide), ("t", None)]}]], type=dtype)
    native = pa.table({"data": data, "tick": pa.array([123456789], type=pa.timestamp("ns"))})
    since_epoch = wide - datetime(1970, 1, 1)
    ticks = (
        (since_epoch.days * 86400 + since_epoch.seconds) * 10**6 + since_epoch.microseconds
    ) * 1000
    if not -(2**63) <= ticks < 2**63:
        with pytest.raises(RuntimeFailure) as failure:
            _project_row(operation, native, int96=True)
        assert failure.value.code == "DECODE_FAILURE"
        return
    row = _project_row(operation, native, int96=True)
    assert row["data"] == [
        None,
        {
            "observed": [
                ["t", f"{wide.isoformat(sep=' ', timespec='microseconds')}000"],
                ["t", None],
            ]
        },
    ]
    assert row["tick"] == "1970-01-01 00:00:00.123456789"


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@pytest.mark.parametrize(
    ("native_type", "value"),
    [
        (pa.timestamp("us"), 2**63 - 1),
        (pa.timestamp("us", "Unknown/Example"), 1),
    ],
    ids=["out_of_range", "unknown_zone"],
)
def test_unrepresentable_parquet_temporal_value_has_a_decode_failure(
    operation: str, native_type: pa.DataType, value: int
) -> None:
    with pytest.raises(RuntimeFailure) as failure:
        _project_row(operation, pa.table({"event": pa.array([value], type=native_type)}))
    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@pytest.mark.parametrize(
    ("clock", "ticks_per_second"),
    [
        (pa.time32("s"), 1),
        (pa.time32("ms"), 1_000),
        (pa.time64("us"), 10**6),
        (pa.time64("ns"), 10**9),
    ],
)
@settings(max_examples=8, deadline=None)
@given(seconds=st.integers(-86_400, 172_800), last_tick=st.booleans())
@example(seconds=-1, last_tick=True)
@example(seconds=0, last_tick=False)
@example(seconds=86_399, last_tick=True)
@example(seconds=86_400, last_tick=False)
def test_parquet_clock_admits_exactly_one_day(
    operation: str, clock: pa.DataType, ticks_per_second: int, seconds: int, last_tick: bool
) -> None:
    value = seconds * ticks_per_second + (ticks_per_second - 1 if last_tick else 0)
    table = pa.table({"clock": pa.array([value], type=clock)})
    if 0 <= seconds < 86_400:
        row = _project_row(operation, table)
        hour, minute, second = row["clock"].split(":")
        observed_seconds = int(hour) * 3600 + int(minute) * 60 + Decimal(second)
        assert observed_seconds * ticks_per_second == value
    else:
        with pytest.raises(RuntimeFailure) as failure:
            _project_row(operation, table)
        assert failure.value.code == "DECODE_FAILURE"
