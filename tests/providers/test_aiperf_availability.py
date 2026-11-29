from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
from flameox.workers.aiperf_contract import AIPERF_WORKER


@pytest.mark.process
@settings(max_examples=8, deadline=None)
@given(data=st.binary(min_size=1, max_size=128))
@example(data=b'{"metadata":{"session_num":1,"request_start_ns":1},"metrics":{}}\n')
def test_aiperf_reports_an_absent_reader_independently_of_export_contents(data: bytes) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        patch.setattr(
            "flameox.providers.aiperf.AIPERF_WORKER",
            replace(AIPERF_WORKER, module="missing_reader_fixture"),
        )
        export = root / "missing-reader.aiperf.jsonl"
        export.write_bytes(data)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            (runtime.scratch / "missing_reader_fixture.py").write_text(
                """import sys


class MissingReader:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'aiperf':
            raise ModuleNotFoundError('Optional reader missing in this worker', name=fullname)
        return None


sys.meta_path.insert(0, MissingReader())
from flameox.workers.aiperf import main
raise SystemExit(main())
    """
            )
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_inference",
                    [PathSource(path=str(export), format="aiperf", producer="aiperf")],
                    {},
                )
            assert failure.value.code == "UNAVAILABLE_CAPABILITY", failure.value.message
            assert "uv sync --extra inference" in failure.value.message
        finally:
            runtime.close()
