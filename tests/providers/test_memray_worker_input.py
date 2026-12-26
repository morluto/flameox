from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


@pytest.mark.process
@pytest.mark.requires_memray
@settings(max_examples=5, deadline=None)
@given(pages=st.integers(2, 16))
def test_memray_workers_require_the_admitted_capture_bytes(pages: int) -> None:
    memray = pytest.importorskip("memray")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.bin"
        captures = []
        for pages_offset in (0, 1):
            native = root / f"native-{pages_offset}.bin"
            destination = memray.FileDestination(native, compress_on_exit=False)
            with memray.Tracker(destination=destination):
                allocations = [bytearray(8_192 + 128 * (pages + pages_offset)) for _ in range(5)]
            assert len(allocations) == 5
            captures.append(native.read_bytes())
        original, revised = captures
        assert original != revised and len(original) == len(revised)
        path.write_bytes(original)

        runtime = AnalysisRuntime(evidence_directory=root / "store")
        analyze = runtime.memray.analyze

        def replace_after_admission(*args: Any, **kwargs: Any) -> Any:
            path.write_bytes(revised)
            try:
                return analyze(*args, **kwargs)
            finally:
                path.write_bytes(original)

        source = PathSource(path=str(path), format="memray")
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.memray, "analyze", replace_after_admission)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("rank_retained_memory", [source], {})
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            assert failure.value.message == "Input changed during copying"

            for content in captures:
                path.write_bytes(content)
                result = runtime.analyze("rank_retained_memory", [source], {})
                with memray.FileReader(path) as reader:
                    retained = sum(record.size for record in reader.get_leaked_allocation_records())
                assert result["blocks"][0]["values"]["retained_end_bytes"] == retained
                assert path.read_bytes() == content
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.requires_memray
@pytest.mark.parametrize("ceiling", ["bytes", "files"])
def test_memray_preflights_input_and_worker_scratch_together(tmp_path: Path, ceiling: str) -> None:
    memray = pytest.importorskip("memray")
    path = tmp_path / "profile.bin"
    with memray.Tracker(path):
        allocation = bytearray(8192)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    sources = [PathSource(path=str(path), format="memray")]
    limit = f"flameox.runtime.MAX_SESSION_SCRATCH_{ceiling.upper()}"
    required = path.stat().st_size if ceiling == "bytes" else 1
    try:
        for headroom in range(4):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(limit, required + headroom)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("rank_retained_memory", sources, {})
                assert failure.value.code == "LIMIT_EXCEEDED"
        result = runtime.analyze("rank_retained_memory", sources, {})
        assert result["blocks"][0]["values"]["retained_end_bytes"] >= len(allocation)
    finally:
        runtime.close()
