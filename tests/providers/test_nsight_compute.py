from __future__ import annotations

import errno
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import anyio
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.canonical import canonical_bytes
from flameox.filesystem import BoundedFileSystem
from flameox.pagination import decode_page_token, encode_page_token
from flameox.providers.contracts import ProviderFailure
from flameox.providers.nsight_compute import NsightComputeProvider
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import CaptureTarget, EvidenceSource, PathSource, RuntimeFailure
from flameox.source_files import copy_verified_file
from flameox.workers import nsight_compute as worker
from flameox.workers.nsight_compute_contract import NSIGHT_COMPUTE_WORKER
from flameox.workers.protocol import (
    TYPED_WORKER_RESPONSE,
    WORKER_NATIVE_INPUT,
    WorkerFailed,
    WorkerRequestEnvelope,
    WorkerSucceeded,
    worker_failure_error_code,
)


@pytest.mark.parametrize("stage", ["revalidate", "worker"])
@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        (errno.EIO, "IO_FAILURE"),
        (errno.EACCES, "IO_FAILURE"),
        (errno.ENOENT, "MISSING_OR_CHANGED_INPUT"),
    ],
)
@settings(max_examples=4, deadline=None)
@given(version=st.integers(min_value=1, max_value=100))
def test_admitted_nsight_reader_distinguishes_io_from_change(
    stage: str, fault: int, expected: str, version: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        interface = root / "ncu_report.py"
        interface.write_text(
            "class Report:\n"
            f"    def get_version(self): return {str(version)!r}\n"
            "    def num_ranges(self): return 0\n"
            "def load_report(path): return Report()\n"
        )
        patch.setattr("flameox.providers.nsight_compute.find_report_interface", lambda _: interface)
        reader = NsightComputeProvider.bind_reader()
        request = root / "request.json"
        response = root / "response.json"
        (root / f"{WORKER_NATIVE_INPUT}.ncu-rep").write_bytes(b"report")
        request.write_text(
            WorkerRequestEnvelope(
                request_id="1" * 32,
                operation=NSIGHT_COMPUTE_WORKER.operation,
                implementation=NSIGHT_COMPUTE_WORKER.implementation,
                payload={
                    "interface_path": str(reader.interface_path),
                    "interface_sha256": reader.interface_sha256,
                    "interface_size": reader.interface_size,
                    "max_ranges": 1,
                    "max_actions": 1,
                    "max_metrics": 1,
                    "max_observations": 1,
                },
            ).model_dump_json()
        )
        patch.setattr(
            sys, "argv", ["worker", "--request", str(request), "--response", str(response)]
        )
        patch.setattr(sys, "path", list(sys.path))
        patch.setitem(sys.modules, "ncu_report", ModuleType("fixture"))
        native_open = BoundedFileSystem._open_beneath

        def fail_reader(parent: Path, relative: Path) -> int:
            if parent / relative == interface:
                raise OSError(fault, "fixture reader error", str(interface))
            return native_open(parent, relative)

        first_reply = None
        with pytest.MonkeyPatch.context() as failed_read:
            failed_read.setattr(BoundedFileSystem, "_open_beneath", staticmethod(fail_reader))
            if stage == "revalidate":
                with pytest.raises(ProviderFailure) as failure:
                    NsightComputeProvider.revalidate_reader(reader)
                assert failure.value.code == expected
                assert str(root) not in failure.value.message
            else:
                assert worker.main() == 1
                first_reply = response.read_bytes()
                envelope = TYPED_WORKER_RESPONSE.validate_json(first_reply)
                assert isinstance(envelope, WorkerFailed)
                assert worker_failure_error_code(envelope.failure.kind).value == expected
                assert str(root) not in envelope.failure.message
        assert NsightComputeProvider.revalidate_reader(reader) == reader
        retry = root / "retry-response"
        patch.setattr(sys, "argv", ["worker", "--request", str(request), "--response", str(retry)])
        assert worker.main() == 0
        if first_reply is not None:
            assert response.read_bytes() == first_reply
        result = TYPED_WORKER_RESPONSE.validate_json(retry.read_bytes())
        assert isinstance(result, WorkerSucceeded)
        assert NSIGHT_COMPUTE_WORKER.response.validate_python(result.payload).report_version == str(
            version
        )


def test_capture_rejects_missing_vendor_interface_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "executed"
    executable = tmp_path / "bin" / "ncu"
    executable.parent.mkdir()
    executable.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(executable.parent))
    monkeypatch.setattr(
        "flameox.providers.nsight_compute.find_report_interface", lambda _executable: None
    )

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[sys.executable, "-c", "pass"],
                        cwd=str(tmp_path),
                        provider_id="nsight-compute",
                    ),
                    "inspect_gpu_kernel_metrics",
                )
        finally:
            runtime.close()

        assert failure.value.code == "UNAVAILABLE_CAPABILITY"
        assert failure.value.details["provider_id"] == "nsight-compute"

    anyio.run(exercise)
    assert not marker.exists()


@pytest.mark.process
@pytest.mark.skipif(sys.platform == "win32", reason="Uses a local collector script")
@pytest.mark.parametrize(
    ("reader_changed", "staging_errno"),
    [(False, None), (True, None), (False, errno.ENOSPC), (False, errno.EACCES)],
)
def test_capture_and_continuation_use_the_admitted_vendor_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader_changed: bool, staging_errno: int | None
) -> None:
    from flameox.runtime_contracts import RequestLimits

    def install(root: Path, version: str) -> Path:
        executable = root / "bin" / "ncu"
        executable.parent.mkdir(parents=True)
        executable.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            "Path(sys.argv[sys.argv.index('--export') + 1]).write_bytes(b'observed report')\n"
        )
        executable.chmod(0o755)
        interface = root / "extras" / "python" / "ncu_report.py"
        interface.parent.mkdir(parents=True)
        interface.write_text(
            "class Range:\n"
            "    def num_actions(self): return 0\n"
            "class Report:\n"
            f"    def get_version(self): return {version!r}\n"
            "    def num_ranges(self): return 2\n"
            "    def range_by_idx(self, index): return Range()\n"
            "def load_report(path): return Report()\n"
        )
        return executable.parent

    requested = install(tmp_path / "requested", "admitted")
    ambient = install(tmp_path / "ambient", "other")
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", ())
    monkeypatch.setenv("PATH", str(ambient))
    store = tmp_path / "store"
    limits = RequestLimits(max_rows=1)
    operation = "inspect_gpu_kernel_metrics"
    runtime = AnalysisRuntime(evidence_directory=store)

    def fail_staging(*_args: Any) -> None:
        raise OSError(staging_errno, "Staging failed")

    async def interrupt_analysis(completed: int, _total: int, message: str) -> None:
        if completed != 1 or not message.startswith("captured"):
            return
        if reader_changed:
            interface = requested.parent / "extras" / "python" / "ncu_report.py"
            interface.write_text(interface.read_text().replace("admitted", "replaced"))
        if staging_errno is not None:
            monkeypatch.setattr("flameox.workers.harness.copy_verified_file", fail_staging)

    async def exercise() -> None:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "pass"],
                cwd=str(tmp_path),
                provider_id="nsight-compute",
                environment={"PATH": str(requested)},
            ),
            operation,
            limits=limits,
            preserve=True,
            progress=interrupt_analysis,
        )
        if reader_changed or staging_errno is not None:
            assert result["capture"]["executions"][0]["status"] == "succeeded"
            expected_failure = "MISSING_OR_CHANGED_INPUT" if reader_changed else "IO_FAILURE"
            assert result["analysis_failure"]["code"] == expected_failure
            evidence = result["preserved"]["evidence_id"]
            selection = runtime.repository.select_source(evidence, selector=None)
            assert selection.members[0][1].path.read_bytes() == b"observed report"
            monkeypatch.setattr("flameox.workers.harness.copy_verified_file", copy_verified_file)
            replay = runtime.analyze(
                operation,
                [EvidenceSource(kind="evidence", evidence_id=evidence)],
                {},
                limits=limits,
            )
            assert replay["provider"]["version"] == "other"
            return
        assert result["analysis_failure"] is None
        assert result["provider"]["version"] == "admitted"
        assert result["continuation"]
        handoff = runtime.next_analysis_request(result)
        assert handoff is not None
        sources = [EvidenceSource.model_validate(item) for item in handoff["sources"]]
        page = runtime.analyze(
            operation, sources, {}, limits=limits, continuation=result["continuation"]
        )
        assert page["provider"]["version"] == "admitted"
        assert page["coverage"]["rows_observed"] == 2
        assert page["continuation"] is None
        offline = runtime.analyze(operation, sources, {}, limits=limits)
        assert offline["provider"]["version"] == "other"

    try:
        anyio.run(exercise)
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.skipif(sys.platform == "win32", reason="Uses a local collector script")
def test_capture_uses_the_admitted_reader_when_the_server_has_no_ambient_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.runtime_contracts import RequestLimits

    def install(root: Path, version: str) -> Path:
        executable = root / "bin" / "ncu"
        executable.parent.mkdir(parents=True)
        executable.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            "Path(sys.argv[sys.argv.index('--export') + 1]).write_bytes(b'observed report')\n"
        )
        executable.chmod(0o755)
        interface = root / "extras" / "python" / "ncu_report.py"
        interface.parent.mkdir(parents=True)
        interface.write_text(
            "class Range:\n"
            "    def num_actions(self): return 0\n"
            "class Report:\n"
            f"    def get_version(self): return {version!r}\n"
            "    def num_ranges(self): return 2\n"
            "    def range_by_idx(self, index): return Range()\n"
            "def load_report(path): return Report()\n"
        )
        return executable.parent

    requested = install(tmp_path / "requested", "admitted")
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", ())
    monkeypatch.setenv("PATH", "")
    limits = RequestLimits(max_rows=1)
    operation = "inspect_gpu_kernel_metrics"
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")

    async def exercise() -> None:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "pass"],
                cwd=str(tmp_path),
                provider_id="nsight-compute",
                environment={"PATH": str(requested)},
            ),
            operation,
            limits=limits,
            preserve=True,
        )
        assert result["analysis_failure"] is None
        assert result["provider"]["version"] == "admitted"
        assert result["continuation"]
        handoff = runtime.next_analysis_request(result)
        assert handoff is not None
        sources = [EvidenceSource.model_validate(item) for item in handoff["sources"]]
        page = runtime.analyze(
            operation, sources, {}, limits=limits, continuation=result["continuation"]
        )
        assert page["provider"]["version"] == "admitted"
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, sources, {}, limits=limits)
        assert failure.value.code == "UNAVAILABLE_CAPABILITY"

    try:
        anyio.run(exercise)
    finally:
        runtime.close()


def test_continuation_rejects_a_replaced_reader_while_the_projection_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.runtime_contracts import RequestLimits

    def install(root: Path, version: str) -> tuple[Path, Path]:
        executable = root / "bin" / "ncu"
        executable.parent.mkdir(parents=True)
        executable.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            "Path(sys.argv[sys.argv.index('--export') + 1]).write_bytes(b'observed report')\n"
        )
        executable.chmod(0o755)
        interface = root / "extras" / "python" / "ncu_report.py"
        interface.parent.mkdir(parents=True)
        interface.write_text(
            "class Range:\n"
            "    def num_actions(self): return 0\n"
            "class Report:\n"
            f"    def get_version(self): return {version!r}\n"
            "    def num_ranges(self): return 2\n"
            "    def range_by_idx(self, index): return Range()\n"
            "def load_report(path): return Report()\n"
        )
        return executable.parent, interface

    requested, interface = install(tmp_path / "requested", "admitted")
    ambient, _ = install(tmp_path / "ambient", "other")
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", ())
    monkeypatch.setenv("PATH", str(ambient))
    limits = RequestLimits(max_rows=1)
    operation = "inspect_gpu_kernel_metrics"
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")

    async def exercise() -> None:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "pass"],
                cwd=str(tmp_path),
                provider_id="nsight-compute",
                environment={"PATH": str(requested)},
            ),
            operation,
            limits=limits,
            preserve=True,
        )
        assert result["analysis_failure"] is None
        assert result["provider"]["version"] == "admitted"
        assert result["continuation"]
        interface.write_text(interface.read_text().replace("admitted", "replaced"))
        handoff = runtime.next_analysis_request(result)
        assert handoff is not None
        sources = [EvidenceSource.model_validate(item) for item in handoff["sources"]]
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                operation, sources, {}, limits=limits, continuation=result["continuation"]
            )
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"

    try:
        anyio.run(exercise)
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("revision", ["equivalent", "metadata", "later-row", "legacy"])
@settings(max_examples=3, deadline=None)
@given(tag=st.integers(1, 1_000))
def test_saved_nsight_continuation_requires_the_original_projection(
    revision: str, tag: int
) -> None:
    from flameox.runtime_contracts import RequestLimits

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as discovery:
        root = Path(directory).resolve()
        interface = root / "ncu_report.py"
        interface.write_text(
            "from vendor_sibling import VERSION, NAMES\n"
            "class Range:\n"
            "    def __init__(self, index): self.index = index\n"
            "    def name(self): return NAMES[self.index]\n"
            "    def num_actions(self): return 0\n"
            "class Report:\n"
            "    def get_version(self): return VERSION\n"
            "    def num_ranges(self): return len(NAMES)\n"
            "    def range_by_idx(self, index): return Range(index)\n"
            "def load_report(path): return Report()\n"
        )
        sibling = root / "vendor_sibling.py"
        version = f"v{tag}"
        names = [f"first-{tag}", f"last-{tag}"]
        initial = f"VERSION = {version!r}\nNAMES = {names!r}\n"
        sibling.write_text(initial)
        report = root / "report.ncu-rep"
        report.write_bytes(f"report-{tag}".encode())
        discovery.setattr(
            "flameox.providers.nsight_compute.find_report_interface", lambda _: interface
        )
        operation = "inspect_gpu_kernel_metrics"
        limits = RequestLimits(max_rows=1)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            first = runtime.analyze(operation, [PathSource(path=str(report))], {}, limits=limits)
            assert first["continuation"]
            assert first["blocks"][-1]["rows"][0]["name"] == names[0]
            saved = runtime.preserve_evidence(first["analysis_id"])
            sources = [EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])]
            same_session = runtime.analyze(
                operation, sources, {}, limits=limits, continuation=first["continuation"]
            )
            assert same_session["blocks"][-1]["rows"][0]["name"] == names[1]
        finally:
            runtime.close()

        token = first["continuation"]
        report.unlink()
        if revision == "metadata":
            sibling.write_text(initial.replace(repr(version), repr(version + "-revision")))
        elif revision == "later-row":
            sibling.write_text(initial.replace(repr(names[1]), repr(names[1] + "-revision")))
        elif revision == "equivalent":
            sibling.write_text(initial + "# The projection is unchanged.\n")
        else:
            payload = decode_page_token(token)["payload"]
            payload.pop("projection_digest", None)
            token = encode_page_token(
                {"payload": payload, "checksum": sha256(canonical_bytes(payload)).hexdigest()}
            )

        restarted = AnalysisRuntime(evidence_directory=root / "store")
        try:
            if revision == "equivalent":
                replay = restarted.analyze(
                    operation, sources, {}, limits=limits, continuation=token
                )
                assert replay["blocks"] == same_session["blocks"]
                assert replay["provider"] == same_session["provider"]
                assert replay["continuation"] is None
            else:
                with pytest.raises(RuntimeFailure) as failure:
                    restarted.analyze(operation, sources, {}, limits=limits, continuation=token)
                assert failure.value.code == (
                    "INVALID_INPUT" if revision == "legacy" else "MISSING_OR_CHANGED_INPUT"
                )
                assert "Start a new analysis at the first page." in failure.value.remediation
        finally:
            restarted.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink creation requires platform privileges")
def test_vendor_reader_symlink_loop_has_a_typed_unavailable_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.runtime_contracts import PathSource

    vendor = tmp_path / "vendor"
    interface = vendor / "2026.1" / "extras" / "python" / "ncu_report.py"
    interface.parent.mkdir(parents=True)
    interface.symlink_to(interface.name)
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", (vendor,))
    monkeypatch.setenv("PATH", "")
    artifact = tmp_path / "native.ncu-rep"
    artifact.write_bytes(b"native report")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "inspect_gpu_kernel_metrics",
                [PathSource(path=str(artifact), format="nsight-compute")],
                {},
            )
        assert failure.value.code == "UNAVAILABLE_CAPABILITY"
        assert str(interface) not in str(failure.value)
    finally:
        runtime.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Symlink creation requires platform privileges")
def test_vendor_discovery_ignores_unavailable_newer_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.providers.nsight_compute import find_report_interface

    valid = tmp_path / "2025.1" / "extras" / "python" / "ncu_report.py"
    invalid = tmp_path / "2026.1" / "extras" / "python" / "ncu_report.py"
    valid.parent.mkdir(parents=True)
    invalid.parent.mkdir(parents=True)
    valid.write_text("# official reader")
    invalid.symlink_to(invalid.name)
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", (tmp_path,))
    assert find_report_interface() == valid


@pytest.mark.process
@pytest.mark.parametrize(
    ("ranges", "extra_action"), [(499, False), (500, False), (500, True), (501, False)]
)
def test_report_completeness_tracks_omitted_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranges: int, extra_action: bool
) -> None:
    from flameox.runtime_contracts import PathSource, RequestLimits

    interface = tmp_path / "2026.1" / "extras" / "python" / "ncu_report.py"
    interface.parent.mkdir(parents=True)
    interface.write_text(
        "class Action:\n    def name(self): return 'test'\n    def metric_names(self): return []\n"
        "class Range:\n    def __init__(self, actions): self.actions = actions\n"
        "    def num_actions(self): return self.actions\n"
        "    def action_by_idx(self, index): return Action()\n"
        "class Report:\n    def get_version(self): return 'fixture'\n"
        f"    def num_ranges(self): return {ranges}\n"
        f"    def range_by_idx(self, i): return Range(int({extra_action} and i == {ranges - 1}))\n"
        "def load_report(path): return Report()\n"
    )
    monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", (tmp_path,))
    monkeypatch.setenv("PATH", "")
    artifact = tmp_path / "report.ncu-rep"
    artifact.write_bytes(b"fixture")
    runtime = AnalysisRuntime(
        evidence_directory=tmp_path / "store", limits=RequestLimits(max_rows=1000)
    )
    try:
        result = runtime.analyze(
            "inspect_gpu_kernel_metrics",
            [PathSource(path=str(artifact), format="nsight-compute")],
            {},
            limits=RequestLimits(max_rows=1000),
        )
    finally:
        runtime.close()
    assert result["coverage"]["rows_returned"] == min(500, ranges + extra_action)
    assert result["coverage"]["complete"] is (ranges + extra_action <= 500)


@pytest.mark.process
@pytest.mark.parametrize("extension", [".ncu-rep", ".ncu-repz"])
@settings(max_examples=5, deadline=None)
@given(digit=st.integers(1, 8))
def test_bound_nsight_reader_only_loads_the_admitted_report(extension: str, digit: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / f"native{extension}"
        header = bytes.fromhex("28b52ffd") if extension == ".ncu-repz" else b"NVR\0"
        original, revised = (
            header + f"version-{version}".encode() for version in (digit, digit + 1)
        )
        artifact.write_bytes(original)
        interface = root / "ncu_report.py"
        interface.write_text(
            "from pathlib import Path\n"
            "class Report:\n"
            "    def __init__(self, version): self.version = version\n"
            "    def get_version(self): return self.version\n"
            "    def num_ranges(self): return 0\n"
            "def load_report(path):\n"
            f"    assert Path(path).suffix == {extension!r}\n"
            "    return Report(Path(path).read_bytes()[4:].decode())\n"
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        analyze = runtime.nsight_compute.analyze

        def substitute(*args: Any, **kwargs: Any) -> Any:
            artifact.write_bytes(revised)
            try:
                return analyze(*args, **kwargs)
            finally:
                artifact.write_bytes(original)

        operation = "inspect_gpu_kernel_metrics"
        sources = [PathSource(path=str(artifact), format="nsight-compute")]
        try:
            with pytest.MonkeyPatch.context() as discovery:
                discovery.setattr(
                    "flameox.providers.nsight_compute.find_report_interface",
                    lambda _: interface,
                )
                with pytest.MonkeyPatch.context() as revision:
                    revision.setattr(runtime.nsight_compute, "analyze", substitute)
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze(operation, sources, {})
                    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                for payload in (original, revised):
                    artifact.write_bytes(payload)
                    result = runtime.analyze(operation, sources, {})
                    assert result["provider"]["version"] == payload[4:].decode()
                    assert artifact.read_bytes() == payload
                evidence = runtime.preserve_evidence(result["analysis_id"])["evidence_id"]
                artifact.unlink()
                replay = AnalysisRuntime(evidence_directory=root / "store")
                try:
                    result = replay.analyze(
                        operation, [EvidenceSource(kind="evidence", evidence_id=evidence)], {}
                    )
                    assert result["provider"]["version"] == revised[4:].decode()
                finally:
                    replay.close()
        finally:
            runtime.close()
