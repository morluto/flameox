from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.execution import ExecutionRequest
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


@pytest.mark.process
@pytest.mark.parametrize(
    ("reader", "operation"),
    [("aiperf", "summarize_inference"), ("memray", "rank_retained_memory")],
)
@pytest.mark.parametrize(
    "defect", ["missing", "invalid", "duplicate", "too-long", "io", "permission"]
)
@settings(max_examples=2, deadline=None)
@given(tag=st.integers(1, 1000), data=st.binary(min_size=1, max_size=128))
@example(tag=1, data=b"invalid native bytes")
def test_worker_checks_reader_metadata_before_vendor_import(
    reader: str, operation: str, defect: str, tag: int, data: bytes
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        site = root / "site"
        distribution = site / f"{reader}-1.0.dist-info"
        distribution.mkdir(parents=True)
        versions = {
            "missing": "",
            "invalid": f"Version: invalid-{tag}\n",
            "duplicate": f"Version: {tag}.0\nVersion: {tag}.1\n",
            "too-long": f"Version: {'0.' * 50}{tag}\n",
            "io": "Version: 1.0\n",
            "permission": "Version: 1.0\n",
        }
        (distribution / "METADATA").write_text(
            f"Metadata-Version: 2.3\nName: {reader}\n{versions[defect]}"
        )
        artifact = root / "native"
        artifact.write_bytes(data)
        imported = root / "imported"
        launcher = f"""import errno
import importlib.metadata
import sys
from pathlib import Path

sys.path.insert(0, {str(site)!r})
if {defect in ("io", "permission")!r}:
    # Fail the file read below importlib.metadata, which suppresses PermissionError itself.
    unreadable = Path({str(distribution / "METADATA")!r})
    read_text = Path.read_text
    def read_metadata(self, *args, **kwargs):
        if self == unreadable:
            if {defect == "permission"!r}:
                raise PermissionError(errno.EACCES, 'Test distribution metadata is unreadable')
            raise OSError(errno.EIO, 'Could not read test distribution metadata')
        return read_text(self, *args, **kwargs)
    Path.read_text = read_metadata

class ImportWitness:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == {reader!r}:
            Path({str(imported)!r}).touch()
            raise AssertionError('Vendor import ran before metadata admission')
        return None

sys.meta_path.insert(0, ImportWitness())
from flameox.workers.{reader} import main
raise SystemExit(main())
"""
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        prepare = runtime.workers._execution_request

        def invoke(module: str, *args: Any, **kwargs: Any) -> ExecutionRequest:
            request = prepare(module, *args, **kwargs)
            assert module == f"flameox.workers.{reader}"
            return request.model_copy(
                update={"argv": (request.argv[0], "-c", launcher, *request.argv[3:])}
            )

        try:
            patch.setattr(runtime.workers, "_execution_request", invoke)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(operation, [PathSource(path=str(artifact), format=reader)], {})
            assert not imported.exists()
            assert failure.value.code == (
                "IO_FAILURE" if defect in ("io", "permission") else "UNAVAILABLE_CAPABILITY"
            )
            assert str(root) not in failure.value.message
            assert artifact.read_bytes() == data
        finally:
            runtime.close()
