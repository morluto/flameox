from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RuntimeFailure


@settings(max_examples=35, deadline=None)
@given(
    key=st.text(alphabet='as.λ"/', max_size=10),
    format_name=st.sampled_from(["json", "jsonl"]),
    container=st.sampled_from(["{}", "[{}]", '{{"section":{}}}', '{{"section":[{}]}}']),
    duplicate=st.booleans(),
)
@example(key="a", format_name="json", container="{}", duplicate=True)
@example(key="λ", format_name="jsonl", container='{{"section":[{}]}}', duplicate=True)
def test_preview_checks_member_identity_within_each_object(
    key: str, format_name: str, container: str, duplicate: bool
) -> None:
    # Use both literal and escaped spellings of the same key.
    first = json.dumps(key, ensure_ascii=False)
    second = json.dumps(key if duplicate else key + "!")
    record = "{" + first + ":1," + second + ":2}"
    with TemporaryDirectory() as directory:
        path = Path(directory) / f"source.{format_name}"
        path.write_text(container.format(record))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            if duplicate:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
                assert failure.value.code == "DECODE_FAILURE"
            else:
                result = runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
                assert result["coverage"]["complete"]
        finally:
            runtime.close()


@pytest.mark.parametrize("nested", [True, False])
def test_preview_releases_member_names_when_a_section_closes(tmp_path: Path, nested: bool) -> None:
    members = ",".join(f'"key{i}":0' for i in range(33_000))
    child = "{" + members + "}"
    sections = (
        '{"parent":{' + members + ',"child":' + child + "}}"
        if nested
        else '{"parent":' + child + ',"sibling":' + child + "}"
    )
    path = tmp_path / "sections.json"
    path.write_text(sections)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if nested:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
            assert failure.value.code == "LIMIT_EXCEEDED"
        else:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
            assert result["coverage"]["complete"]
            assert result["coverage"]["rows_returned"] == 2
    finally:
        runtime.close()


@settings(max_examples=18, deadline=None)
@given(
    section=st.text(alphabet='a.λ"/', max_size=8),
    values=st.lists(
        st.none() | st.integers(-100, 100) | st.text(max_size=8), min_size=1, max_size=6
    ),
    page=st.integers(1, 4),
)
@example(section="actual", values=["native", None, 42], page=1)
def test_preview_preserves_native_section_field(
    section: str, values: list[str | int | None], page: int
) -> None:
    from flameox.runtime_contracts import RequestLimits

    records = [
        {"section": value, "value": i, **({"input_sha256": "native"} if i % 2 else {})}
        for i, value in enumerate(values)
    ]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "native.json"
        artifact.write_text(json.dumps({section: records}))
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        token = None
        try:
            for offset in range(0, len(records), page):
                result = runtime.analyze(
                    "preview_artifact",
                    [PathSource(path=str(artifact))],
                    {},
                    limits=RequestLimits(max_rows=page),
                    continuation=token,
                )
                assert result["blocks"][1]["rows"] == [
                    {"section": section, "value": record, "input_sha256": digest}
                    for record in records[offset : offset + page]
                ]
                token = result["continuation"]
                assert (token is not None) == (offset + page < len(records))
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
    native=st.builds("{}e{}".format, st.integers(-(2**128), 2**128), st.integers(-450, 450)),
    example_projection=st.none(),
)
@example(native="9007199254740993e0", example_projection="9007199254740993")
@example(native="9007199254741034", example_projection="9007199254741034")
@example(native="10000000000000001e-17", example_projection=None)
@example(native="1e-400", example_projection=None)
@example(native="1e400", example_projection=None)
@example(native="1e10000000", example_projection=None)
@example(native="125e-3", example_projection=0.125)
def test_preview_preserves_finite_json_numbers_across_storage(
    format_name: str, native: str, example_projection: str | float | None
) -> None:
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
            if example_projection is not None:
                assert type(value) is type(example_projection)
                assert value == example_projection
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
    ("format_name", "native"),
    [
        ("json", "NaN"),
        ("jsonl", '"\\ud800"'),
        ("json", "1e999999999999999999999999999"),
        ("jsonl", "1e999999999999999999999999999"),
    ],
)
def test_preview_rejects_values_outside_the_native_contract(
    tmp_path: Path, format_name: str, native: str
) -> None:
    artifact = tmp_path / f"native.{format_name}"
    document = '{"value":' + native + "}"
    artifact.write_text("[" + document + "]" if format_name == "json" else document + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


def test_jsonl_preview_preserves_native_nan_as_text(tmp_path: Path) -> None:
    path = tmp_path / "native.jsonl"
    path.write_text('{"value":NaN}\n')
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
        assert result["blocks"][1]["rows"][0]["value"] == "NaN"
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


@settings(max_examples=24, deadline=None)
@given(
    whitespace=st.text(alphabet=" \t\n\r", max_size=64),
    offset=st.integers(0, 6),
    page=st.integers(1, 5),
)
@example(whitespace=" \n" * 32768, offset=1, page=2)
def test_json_array_pages_reconstruct_logical_suffix(
    whitespace: str, offset: int, page: int
) -> None:
    from flameox.runtime_contracts import RequestLimits

    rows = [{"index": i, "text": "雪" * i} for i in range(7)]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "data.json"
        path.write_text(whitespace + json.dumps(rows, ensure_ascii=False))
        runtime = AnalysisRuntime(evidence_directory=path.parent / "store")
        try:
            token = None
            for start in range(offset, len(rows), page):
                result = runtime.analyze(
                    "preview_artifact",
                    [PathSource(path=str(path))],
                    {"offset": offset},
                    limits=RequestLimits(max_rows=page),
                    continuation=token,
                )
                assert [row["index"] for row in result["blocks"][1]["rows"]] == list(
                    range(start, min(start + page, len(rows)))
                )
                token = result["continuation"]
                assert bool(token) == (start + page < len(rows))
        finally:
            runtime.close()
