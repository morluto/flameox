from __future__ import annotations

import base64
from pathlib import Path

import pytest

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure


@pytest.mark.parametrize("kind", ["analysis", "inventory"])
@pytest.mark.parametrize("damage", ["extra characters", "repeated offset"])
def test_page_readers_reject_damaged_tokens(tmp_path: Path, kind: str, damage: str) -> None:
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
        if damage == "extra characters":
            damaged = token[:4] + "!!!!" + token[4:]
        else:
            raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
            repeated = raw.replace(b'"offset":', b'"offset":1,"offset":')
            assert repeated != raw
            damaged = base64.urlsafe_b64encode(repeated).decode()
        with pytest.raises(RuntimeFailure) as failure:
            page(damaged)
        assert failure.value.code == "INVALID_INPUT"
    finally:
        runtime.close()
