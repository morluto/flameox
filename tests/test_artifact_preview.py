from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RuntimeFailure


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


def test_preview_preserves_native_section_field(tmp_path: Path) -> None:
    artifact = tmp_path / "native.json"
    artifact.write_text(json.dumps({"actual": [{"section": "native", "answer": 42}]}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        row = result["blocks"][1]["rows"][0]
        assert row["section"] == "actual"
        assert row["value"] == {"section": "native", "answer": 42}
    finally:
        runtime.close()


@given(
    high=st.integers(0xD800, 0xDBFF),
    low=st.integers(0xDC00, 0xDFFF),
    split=st.integers(0, 12),
    as_key=st.booleans(),
)
@example(high=0xD800, low=0xDC00, split=1, as_key=False)
@settings(max_examples=15, deadline=None)
def test_streaming_json_preserves_unicode_scalars_across_read_boundaries(
    high: int, low: int, split: int, as_key: bool
) -> None:
    hi, lo = f"\\u{high:04x}", f"\\u{low:04X}"
    scalar = chr(0x10000 + ((high - 0xD800) << 10) + low - 0xDC00)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "native.json"
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for escaped, expected in (
                (hi + lo, scalar),
                ("\\" + hi, hi),
                (hi, None),
                (lo, None),
                (hi + hi, None),
                (hi + "\\u0041", None),
            ):
                prefix = '[{"' if as_key else '[{"value":"'
                text = prefix + escaped + ('":1}]' if as_key else '"}]')
                source.write_text(" " * (65536 - len(prefix) - split) + text)
                if expected is None:
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
                    assert failure.value.code == "DECODE_FAILURE"
                else:
                    result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
                    (row,) = result["blocks"][1]["rows"]
                    if as_key:
                        assert row[expected] == 1
                    else:
                        assert row["value"] == expected
        finally:
            runtime.close()


@pytest.mark.parametrize("format_name", ["json", "jsonl"])
@settings(max_examples=16, deadline=None)
@given(
    coefficient=st.integers(-(2**128), 2**128),
    exponent=st.integers(-450, 450),
)
@example(coefficient=9007199254740993, exponent=0)
@example(coefficient=10000000000000001, exponent=-17)
@example(coefficient=1, exponent=-400)
@example(coefficient=1, exponent=400)
@example(coefficient=1, exponent=10000000)
@example(coefficient=125, exponent=-3)
def test_preview_preserves_finite_json_numbers_across_storage(
    format_name: str, coefficient: int, exponent: int
) -> None:
    native = f"{coefficient}e{exponent}"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / f"native.{format_name}"
        record = '{"value":' + native + "}"
        artifact.write_text("[" + record + "]" if format_name == "json" else record + "\n")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            value = result["blocks"][1]["rows"][0]["value"]
            assert Decimal(str(value)) == Decimal(native)
            saved = runtime.preserve_evidence(result["analysis_id"])
            artifact.unlink()
            replay = runtime.analyze(
                "preview_artifact",
                [EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])],
                {},
            )
            assert replay["blocks"] == result["blocks"]
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("format_name", "native", "expected"),
    [("json", "NaN", None), ("jsonl", "NaN", "NaN"), ("jsonl", '"\\ud800"', None)]
    + [(kind, str(2**53 + 42), str(2**53 + 42)) for kind in ("json", "jsonl")]
    + [
        (kind, native, expected)
        for kind in ("json", "jsonl")
        for native, expected in (
            ("125e-3", 0.125),
            ("9007199254740993e0", "9007199254740993"),
            ("1e999999999999999999999999999", None),
        )
    ],
)
def test_preview_native_values_stay_preservable_or_fail_with_typed_error(
    tmp_path: Path, format_name: str, native: str, expected: str | float | None
) -> None:
    artifact = tmp_path / f"native.{format_name}"
    document = '{"value":' + native + "}"
    artifact.write_text("[" + document + "]" if format_name == "json" else document + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if expected is None:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            assert failure.value.code == "DECODE_FAILURE"
        else:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            assert result["blocks"][1]["rows"][0]["value"] == expected
            reference = runtime.preserve_evidence(result["analysis_id"])
            assert runtime.read_evidence(reference["evidence_id"])
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "data", [b'{"a":1}\r{"b":2}', '{"a":1}\n\u2028\n{"b":2}'.encode(), '{"a":1}'.encode("utf-16")]
)
def test_jsonl_preview_rejects_records_without_valid_framing(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_bytes(data)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()
