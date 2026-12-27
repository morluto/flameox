from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure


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
@settings(max_examples=8, deadline=None)
@given(
    native=st.one_of(st.none(), st.text(max_size=64), st.integers(-100, 100)), nested=st.booleans()
)
@example(native="native field", nested=False)
@example(native="0" * 64, nested=True)
def test_preview_preserves_native_fields_that_collide_with_provenance(
    format_name: str, native: str | int | None, nested: bool
) -> None:
    row = {"input_sha256": native, "value": {"input_sha256": native} if nested else "native value"}
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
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


@pytest.mark.parametrize("kind", ["json", "jsonl", "csv", "text", "fragments", "parquet"])
@settings(max_examples=8, deadline=None)
@given(value=st.integers(1, 8), changed_tail=st.booleans())
def test_preview_pages_verify_even_bytes_beyond_the_page(
    kind: str, value: int, changed_tail: bool
) -> None:
    def encode(first: int, last: int) -> bytes:
        records = [{"value": first}, {"value": 0}, {"value": last}]
        if kind == "json":
            return json.dumps(records).encode()
        if kind == "jsonl":
            return ("\n".join(map(json.dumps, records)) + "\n").encode()
        if kind == "csv":
            return f"value\n{first}\n0\n{last}\n".encode()
        if kind == "parquet":
            output = pa.BufferOutputStream()
            pq.write_table(
                pa.Table.from_pylist(records),
                output,
                compression="none",
                use_dictionary=False,
                write_statistics=False,
            )
            return output.getvalue().to_pybytes()
        # Exercise decoding and verification across more than one buffer.
        return (f"{first}\n0\n" + "x" * 200_000 + f"{last}\n").encode()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "native"
        original = encode(1, value)
        revised = encode(1, value + 1) if changed_tail else encode(2, value)
        assert len(original) == len(revised) and original != revised
        artifact.write_bytes(original)
        source = [PathSource(path=str(artifact), format="text" if kind == "fragments" else kind)]
        arguments = {"text_fragment_chars": 8} if kind == "fragments" else {}
        limits = RequestLimits(max_rows=1)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        read_rows = runtime._read_rows

        def substitute(*args: Any, **kwargs: Any) -> Any:
            artifact.write_bytes(revised)
            try:
                return read_rows(*args, **kwargs)
            finally:
                artifact.write_bytes(original)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime, "_read_rows", substitute)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("preview_artifact", source, arguments, limits=limits)
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            result = runtime.analyze("preview_artifact", source, arguments, limits=limits)
            assert result["inputs"][0]["sha256"] == hashlib.sha256(original).hexdigest()
            assert result["continuation"] is not None
            assert artifact.read_bytes() == original
        finally:
            runtime.close()
