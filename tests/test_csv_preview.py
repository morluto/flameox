from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure

_cell = st.text(alphabet='abλ\n\r," ', max_size=12)


@settings(max_examples=35, deadline=None)
@given(st.lists(st.tuples(_cell, _cell), min_size=1, max_size=7), st.integers(1, 4), st.booleans())
@example([("", ""), ("a\r\n\r\nb", "")], 1, False)
@example([("one, two", "a\r\nb"), ('"quoted"', "")], 1, True)
def test_csv_logical_records_and_original_cells_survive_pagination(
    cells: list[tuple[str, str]], size: int, reserved: bool
) -> None:
    fields = ["input_sha256" if reserved else "left", "right"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "records.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(cells)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            rows = []
            token = None
            for _ in cells:
                page = runtime.analyze(
                    "preview_artifact",
                    [PathSource(path=str(path))],
                    {},
                    limits=RequestLimits(max_rows=size),
                    continuation=token,
                )
                chunk = page["blocks"][1]["rows"]
                assert 1 <= len(chunk) <= size
                rows.extend(chunk)
                token = page["continuation"]
                if token is None:
                    break
            assert token is None
        finally:
            runtime.close()
    expected = [dict(zip(fields, values, strict=True)) for values in cells]
    assert rows == [
        {"input_sha256": digest, **({"value": record} if reserved else record)}
        for record in expected
    ]


@settings(max_examples=30, deadline=None)
@given(
    _cell,
    st.sampled_from(
        ["duplicate_header", "empty_record", "missing", "extra", "unterminated", "utf8"]
    ),
)
@example("x", "unterminated")
@example("x", "utf8")
@example("x", "empty_record")
def test_csv_rejects_records_that_cannot_be_decoded_without_loss(cell: str, fault: str) -> None:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["a", "a" if fault == "duplicate_header" else "b"])
    width = {"empty_record": 0, "missing": 1, "extra": 3}.get(fault, 2)
    writer.writerow([cell] * width)
    native = stream.getvalue().encode()
    if fault == "unterminated":
        native += b'a,"partial'
    elif fault == "utf8":
        native += b"a,\xff\r\n"
    with TemporaryDirectory() as directory:
        path = Path(directory) / "broken.csv"
        path.write_bytes(native)
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [PathSource(path=str(path))], {})
            assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


def test_preview_rejects_an_oversized_csv_field(tmp_path: Path) -> None:
    artifact = tmp_path / "invalid.csv"
    artifact.write_text("a\n" + "x" * 200_000)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()
