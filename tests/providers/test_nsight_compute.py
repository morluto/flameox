from __future__ import annotations

import sys
from pathlib import Path

import anyio
import pytest

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import CaptureTarget, RuntimeFailure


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
