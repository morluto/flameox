from __future__ import annotations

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
@given(fractions=st.lists(st.integers(0, 999_999_999), min_size=1, max_size=8))
@example(fractions=[1, 2, 123_456_789])
@settings(max_examples=12, deadline=None)
def test_parquet_preserves_nanosecond_times_in_nested_rows(
    operation: str, fractions: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        bundle = Path(directory)
        path = bundle / "CUDA_GPU_KERN_SUM.parquet"
        fields = pa.struct([("clock", pa.time64("ns")), ("instant", pa.timestamp("ns", "UTC"))])
        values = [None, *[{"clock": n, "instant": n} for n in fractions]]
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
            {"clock": f"00:00:00.{n:09d}", "instant": f"1970-01-01 00:00:00.{n:09d}Z"}
            for n in fractions
        ],
    ]


@pytest.mark.parametrize("operation", ["preview_artifact", "inspect_gpu_launches"])
@pytest.mark.parametrize(
    ("native_type", "value"),
    [
        (pa.timestamp("us"), 2**63 - 1),
        (pa.timestamp("us", "Unknown/Example"), 1),
        (pa.time64("ns"), -1),
    ],
    ids=["out_of_range", "unknown_zone", "invalid_clock"],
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
