from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource


@given(
    st.lists(
        st.tuples(st.integers(-2, 2), st.one_of(st.none(), st.integers(-(2**63), 2**63 - 1))),
        max_size=12,
    )
)
@example([(1, 2**53 + 1), (1, None)])
@settings(max_examples=20, deadline=None)
def test_parquet_map_entries_keep_order_types_and_duplicate_keys(
    entries: list[tuple[int, int | None]],
) -> None:
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "maps.parquet"
        column = pa.array([None, [], entries], type=pa.map_(pa.int64(), pa.int64()))
        pq.write_table(pa.table({"attributes": column}), artifact)
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        finally:
            runtime.close()

    expected = [
        [key, str(value) if value is not None and abs(value) >= 2**53 else value]
        for key, value in entries
    ]
    assert [row["attributes"] for row in result["blocks"][1]["rows"]] == [None, [], expected]


@pytest.mark.parametrize("format_name", ["json", "jsonl", "parquet"])
def test_preview_preserves_native_fields_that_collide_with_provenance(
    tmp_path: Path, format_name: str
) -> None:
    row = {"input_sha256": "native field", "value": "native value"}
    artifact = tmp_path / f"native.{format_name}"
    if format_name == "parquet":
        pq.write_table(pa.Table.from_pylist([row]), artifact)
    else:
        artifact.write_text(json.dumps([row] if format_name == "json" else row))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        observed = result["blocks"][1]["rows"][0]
        assert observed["input_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
        assert observed["value"] == row
    finally:
        runtime.close()
