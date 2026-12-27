from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import Element, ElementTree

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.providers.contracts import ProviderFailure
from flameox.providers.xctrace import XctraceProvider


@pytest.mark.golden
def test_xctrace_toc_projects_a_bounded_native_format_example(tmp_path: Path) -> None:
    toc = tmp_path / "toc.xml"
    toc.write_text('<trace><run name="sample"><process pid="42"/></run></trace>')

    result = XctraceProvider.analyze(toc, max_rows=2, provider_version="fixture")

    assert result.rows_observed == 3
    assert result.complete is False
    assert result.blocks[0]["values"] == {"toc_element_count": 3}
    assert result.blocks[1]["rows"] == [
        {"element": "process", "attributes": {"pid": "42"}, "text": None},
        {"element": "run", "attributes": {"name": "sample"}, "text": None},
    ]


@pytest.mark.golden
@given(native=st.integers(0, 32).map(lambda depth: "<trace>" + "<run>" * depth + "<data></trace>"))
@example(native="<trace><run></trace>")
@example(native='<?xml version="1.0" encoding="x-unknown"?><trace/>')
def test_xctrace_rejects_malformed_toc(native: str) -> None:
    with TemporaryDirectory() as directory:
        toc = Path(directory) / "toc.xml"
        toc.write_text(native)
        with pytest.raises(ProviderFailure, match="table-of-contents XML is invalid") as failure:
            XctraceProvider.analyze(toc, max_rows=10, provider_version="fixture")
        assert failure.value.code == "DECODE_FAILURE"


@settings(max_examples=25, deadline=None)
@given(
    key_size=st.sampled_from([3, 199, 200, 201, 240]),
    attribute_count=st.integers(2, 35),
    text_size=st.sampled_from([0, 2_000, 2_001]),
    value_size=st.sampled_from([1, 2_000, 2_001]),
    tag_size=st.sampled_from([3, 500, 501]),
)
@example(key_size=201, attribute_count=2, text_size=0, value_size=1, tag_size=3)
def test_toc_reports_every_omission_and_keeps_native_names(
    key_size: int, attribute_count: int, text_size: int, value_size: int, tag_size: int
) -> None:
    tag = "t" * tag_size
    keys = ["a" * (key_size - 2) + f"{i:02}" for i in range(attribute_count)]
    attrs = {key: str(i % 10) * value_size for i, key in enumerate(keys)}
    element = Element(tag, attrs)
    element.text = "x" * text_size
    with TemporaryDirectory() as directory:
        toc = Path(directory) / "toc.xml"
        ElementTree(element).write(toc, encoding="utf-8")
        result = XctraceProvider.analyze(toc, max_rows=1, provider_version="fixture")
    rows = result.blocks[1]["rows"]
    assert result.rows_observed == 1
    assert result.complete == (
        tag_size <= 500
        and key_size <= 200
        and attribute_count <= 32
        and value_size <= 2_000
        and text_size <= 2_000
    )
    if tag_size > 500:
        assert rows == []
    else:
        assert rows == [
            {
                "element": tag,
                "attributes": {k: v[:2_000] for k, v in list(attrs.items())[:32] if len(k) <= 200},
                "text": (element.text or "")[:2_000] or None,
            }
        ]


@settings(max_examples=10, deadline=None)
@given(
    tail=st.sampled_from(("  ", "after", "  continued metadata  ")),
    close_offset=st.sampled_from((100, 16_383, 16_384, 16_385)),
)
@example(tail="after", close_offset=16_384)
def test_toc_complete_coverage_accounts_for_nested_element_tails(
    tail: str, close_offset: int
) -> None:
    opening = "<trace><description>first<link"
    closing = ">anchor</link>"
    # Align the end of a nested element around ElementTree's 16 KiB read boundary.
    padding = " " * (close_offset - len(opening + closing))
    with TemporaryDirectory() as directory:
        toc = Path(directory) / "toc.xml"
        toc.write_text(f"{opening}{padding}{closing}{tail}</description></trace>")
        result = XctraceProvider.analyze(toc, max_rows=3, provider_version="fixture")
    assert result.rows_observed == 3
    assert [row["text"] for row in result.blocks[1]["rows"]] == ["anchor", "first", None]
    assert result.complete == (not tail.strip())
    assert any(
        "text following nested elements" in message for message in result.limitations
    ) == bool(tail.strip())
