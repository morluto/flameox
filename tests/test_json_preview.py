from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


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
