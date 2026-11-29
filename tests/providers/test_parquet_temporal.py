from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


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
    with TemporaryDirectory() as directory:
        bundle = Path(directory)
        path = bundle / "CUDA_GPU_KERN_SUM.parquet"
        fields = pa.struct(
            [
                ("clock", pa.time64("ns")),
                ("instant", pa.timestamp("ns", "UTC")),
                ("elapsed", pa.duration("ns")),
            ]
        )
        values = [None, *[{"clock": n, "instant": n, "elapsed": t} for n, t in samples]]
        pq.write_table(pa.table({"samples": pa.array([values], type=pa.list_(fields))}), path)
        source = (
            PathSource(path=str(path), format="parquet")
            if operation == "preview_artifact"
            else PathSource(path=str(bundle), format="nsys-parquet")
        )
        runtime = AnalysisRuntime(evidence_directory=bundle / "store")
        try:
            page = runtime.analyze(operation, [source], {})
        finally:
            runtime.close()
    assert page["blocks"][1]["rows"][0]["samples"] == [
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
@pytest.mark.parametrize(
    ("native_type", "value"),
    [
        (pa.timestamp("us"), 2**63 - 1),
        (pa.timestamp("us", "Unknown/Example"), 1),
    ],
    ids=["out_of_range", "unknown_zone"],
)
def test_unrepresentable_parquet_temporal_value_has_a_decode_failure(
    tmp_path: Path, operation: str, native_type: pa.DataType, value: int
) -> None:
    path = tmp_path / "CUDA_GPU_KERN_SUM.parquet"
    pq.write_table(pa.table({"event": pa.array([value], type=native_type)}), path)
    source = (
        PathSource(path=str(path), format="parquet")
        if operation == "preview_artifact"
        else PathSource(path=str(tmp_path), format="nsys-parquet")
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [source], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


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
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "tables"
        bundle.mkdir()
        path = bundle / "CUDA_GPU_KERN_SUM.parquet"
        pq.write_table(pa.table({"clock": pa.array([value], type=clock)}), path)
        source = (
            PathSource(path=str(path), format="parquet")
            if operation == "preview_artifact"
            else PathSource(path=str(bundle), format="nsys-parquet")
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            if 0 <= seconds < 86_400:
                page = runtime.analyze(operation, [source], {})
                (row,) = page["blocks"][1]["rows"]
                hour, minute, second = row["clock"].split(":")
                observed_seconds = int(hour) * 3600 + int(minute) * 60 + Decimal(second)
                assert observed_seconds * ticks_per_second == value
            else:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, [source], {})
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()
