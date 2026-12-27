from __future__ import annotations

import base64
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure


@pytest.mark.parametrize("kind", ["analysis", "inventory"])
@settings(max_examples=6, deadline=None)
@given(depth=st.integers(1, 2048), position=st.integers(0, 60))
@example(depth=10_000, position=4)
def test_page_readers_reject_damaged_tokens(kind: str, depth: int, position: int) -> None:
    with TemporaryDirectory() as directory:
        _check_tokens(Path(directory), kind, depth, position)


def _check_tokens(tmp_path: Path, kind: str, depth: int, position: int) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    path = tmp_path / "sample.txt"
    sources = [PathSource(path=str(path), format="text")]
    limits = RequestLimits(max_rows=1)

    def page(token: str | None = None) -> str | None:
        result = (
            runtime.query_evidence(limit=1, cursor=token)
            if kind == "inventory"
            else runtime.analyze("preview_artifact", sources, {}, limits=limits, continuation=token)
        )
        if kind == "analysis":
            expected = {"reason": "row_limit", "next_offset": 1} if token is None else None
            assert result["truncation"] == expected
        continuation: str | None = result["continuation"]
        return continuation

    try:
        path.write_text("first\nlast\n")
        if kind == "inventory":
            for options in ({}, {"offset": 1}):
                analysis = runtime.analyze("preview_artifact", sources, options)
                runtime.preserve_evidence(analysis["analysis_id"])
        token = page()
        assert token and page(token) is None
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        repeated = raw.replace(b'"offset":', b'"offset":1,"offset":')
        assert repeated != raw
        for damaged in (
            token[:position] + "!!!!" + token[position:],
            base64.urlsafe_b64encode(
                b'{"payload":' + b"[" * depth + b"0" + b"]" * depth + b"}"
            ).decode(),
            base64.urlsafe_b64encode(repeated).decode(),
        ):
            with pytest.raises(RuntimeFailure) as failure:
                page(damaged)
            assert failure.value.code == "INVALID_INPUT"
        assert page(token) is None
    finally:
        runtime.close()
