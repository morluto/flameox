from __future__ import annotations

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client

from flameox.mcp.server import FlameoxServer
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RequestLimits, RuntimeFailure


@given(
    content=st.binary(max_size=80),
    width=st.integers(1, 16),
    page_size=st.integers(1, 4),
)
@example(
    content=("日🙂\r\n" + "long" * 2000 + "\nlast").encode() + b"\xff\xfe", width=128, page_size=2
)
@example(content=b"ab\n\ncd\r\nef\r", width=2, page_size=1)
@settings(max_examples=25, deadline=None)
def test_text_fragments_keep_native_positions_across_restart(
    content: bytes, width: int, page_size: int
) -> None:
    digest = hashlib.sha256(content).hexdigest()
    lines = re.findall(r"[^\n]*\n|[^\n]+\Z", content.decode(errors="replace"))
    expected = [
        {
            "input_sha256": digest,
            "line": line_number,
            "fragment": start // width,
            "text": line[start : start + width],
            "line_terminated": start + width >= len(line) and line.endswith("\n"),
        }
        for line_number, line in enumerate(lines, 1)
        for start in range(0, len(line), width)
    ]
    with TemporaryDirectory() as directory:
        store = Path(directory) / "evidence"
        path = Path(directory) / "output.log"
        path.write_bytes(content)
        options = {"text_fragment_chars": width}
        limits = RequestLimits(max_rows=page_size)
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            first = runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(path), format="text")],
                options,
                limits=limits,
            )
            saved = runtime.preserve_evidence(first["analysis_id"])
            assert path.read_bytes() == content
        finally:
            runtime.close()
        path.unlink()
        restarted = AnalysisRuntime(evidence_directory=store)
        try:
            source = EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])
            page = first
            for offset in range(0, max(1, len(expected)), page_size):
                assert page["blocks"][1]["rows"] == expected[offset : offset + page_size]
                more = offset + page_size < len(expected)
                assert page["coverage"]["complete"] is (not more)
                assert (page["continuation"] is not None) is more
                if more:
                    page = restarted.analyze(
                        "preview_artifact",
                        [source],
                        options,
                        limits=limits,
                        continuation=page["continuation"],
                    )
        finally:
            restarted.close()


@pytest.mark.parametrize("change", ["options", "content"])
def test_text_fragment_continuation_binds_options_and_native_identity(
    tmp_path: Path, change: str
) -> None:
    path = tmp_path / "output.log"
    path.write_text("a" * 100)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    sources = [PathSource(path=str(path), format="text")]
    limits = RequestLimits(max_rows=1)
    options = {"text_fragment_chars": 8}
    try:
        first = runtime.analyze("preview_artifact", sources, options, limits=limits)
        if change == "options":
            options = {"text_fragment_chars": 4}
        else:
            path.write_text("b" * 100)
        with pytest.raises(RuntimeFailure):
            runtime.analyze(
                "preview_artifact",
                sources,
                options,
                limits=limits,
                continuation=first["continuation"],
            )
    finally:
        runtime.close()


def test_mcp_exposes_and_executes_optional_text_fragments(tmp_path: Path) -> None:
    path = tmp_path / "output.log"
    path.write_text("x" * 300_000)

    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / "store"), raise_exceptions=True
        ) as client:
            result = await client.call_tool(
                "preview_artifact",
                {
                    "sources": [{"kind": "path", "path": str(path), "format": "text"}],
                    "text_fragment_chars": 128,
                },
            )
            assert result.is_error is False
            assert result.structured_content["coverage"]["complete"] is False
            assert result.structured_content["continuation"] is None
            assert result.structured_content["next_page"]["tool"] == "preview_artifact"

    anyio.run(exercise)


@given(width=st.integers(1, 4096), extra=st.integers(1, 8192))
def test_fragment_preview_never_materializes_the_remaining_line(width: int, extra: int) -> None:
    # #291: checking only the emitted length cannot detect read-then-truncate.
    from io import StringIO

    from flameox.adapters.text_preview import iter_text_fragments

    stream = StringIO("x" * (width + extra))
    row = next(iter_text_fragments(stream, width))
    assert row["text"] == "x" * width
    assert stream.tell() == width
