from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    ExperimentCase,
    ExperimentDesign,
    RequestLimits,
    RuntimeFailure,
)


def _workload(*, size: int) -> str:
    return (
        "import os\n"
        "def work():\n"
        "    return sum(range(20))\n"
        "work()\n"
        f"os.write(1, b'o' * {size}); os.write(2, b'e' * {size})"
    )


def _capture_roles(manifest: dict[str, object]) -> set[str]:
    body = manifest["body"]
    assert isinstance(body, dict)
    artifacts = body["artifacts"]
    assert isinstance(artifacts, list)
    return {item["role"] for item in artifacts if isinstance(item, dict)}


@pytest.mark.process
def test_capture_default_diagnostics_bound_noisy_native_capture_and_preservation(
    tmp_path: Path,
) -> None:
    size = 17 * 1024 * 1024
    workload = tmp_path / "workload.py"
    workload.write_text(_workload(size=size), encoding="utf-8")

    async def exercise() -> str:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, str(workload)],
                    cwd=str(tmp_path),
                    provider_id="coverage",
                ),
                "summarize_coverage",
                limits=RequestLimits(max_output_bytes=1024 * 1024),
                preserve=True,
            )
            execution = result["capture"]["executions"][0]
            assert execution["status"] == "succeeded"
            diagnostics = execution["console_diagnostics"]
            assert diagnostics["stdout_observed_bytes"] == size
            assert diagnostics["stderr_observed_bytes"] == size
            assert (
                diagnostics["stdout_retained_bytes"] + diagnostics["stdout_omitted_bytes"] == size
            )
            assert (
                diagnostics["stderr_retained_bytes"] + diagnostics["stderr_omitted_bytes"] == size
            )
            assert diagnostics["stdout_omitted_bytes"] > 0
            assert diagnostics["stderr_omitted_bytes"] > 0
            assert diagnostics["stdout_complete"] is True
            assert diagnostics["stderr_complete"] is True
            assert "output_streams" not in execution
            preserved = result["preserved"]
            assert isinstance(preserved, dict)
            return str(preserved["evidence_id"])
        finally:
            runtime.close()

    evidence_id = anyio.run(exercise)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        manifest = reopened.read_evidence(evidence_id)
        roles = _capture_roles(manifest)
        assert "capture-0001/coverage" in roles
        assert "capture-0001/stdout" not in roles
        assert "capture-0001/stderr" not in roles
        projection = reopened.read_evidence_agent_projection(evidence_id)
        counts = projection["body"]["capture_request"]["executions"][0]["console_diagnostics"]
        assert counts["stdout_observed_bytes"] == size
        assert counts["stdout_omitted_bytes"] == size - counts["stdout_retained_bytes"]
        assert "stdout" not in counts
        assert "stderr" not in counts
    finally:
        reopened.close()


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(stdout_repeats=st.integers(1, 8_500), stderr_repeats=st.integers(1, 8_500))
@example(stdout_repeats=8_000, stderr_repeats=8_000)
def test_bare_evidence_replays_the_sole_analysis_input_despite_retained_console_files(
    stdout_repeats: int, stderr_repeats: int
) -> None:
    stdout, stderr = b"out-" * stdout_repeats, b"err-" * stderr_repeats
    with TemporaryDirectory() as directory:
        root = Path(directory)
        workload = root / "workload.py"
        workload.write_text(
            f"import os; os.write(1, b'out-' * {stdout_repeats}); "
            f"os.write(2, b'err-' * {stderr_repeats})",
            encoding="utf-8",
        )
        runtime = AnalysisRuntime(evidence_directory=root / "evidence")
        try:

            async def capture() -> dict[str, Any]:
                return await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[sys.executable, str(workload)],
                        cwd=str(root),
                        provider_id="coverage",
                        console_output="full",
                    ),
                    "summarize_coverage",
                    limits=RequestLimits(max_output_bytes=1_000_000),
                    preserve=True,
                )

            result = anyio.run(capture)
            execution = result["capture"]["executions"][0]
            assert execution["output_streams"] == {
                "stdout_bytes": len(stdout),
                "stderr_bytes": len(stderr),
                "stdout_complete": True,
                "stderr_complete": True,
                "io_error": False,
            }
            evidence_id = result["preserved"]["evidence_id"]
            runtime.close()
            runtime = AnalysisRuntime(evidence_directory=root / "evidence")
            replay = runtime.analyze(
                "summarize_coverage", [EvidenceSource(kind="evidence", evidence_id=evidence_id)], {}
            )
            assert replay["blocks"] == result["blocks"]

            projection = runtime.read_evidence_agent_projection(evidence_id)
            streams = [
                EvidenceSource.model_validate(artifact["source"])
                for artifact in projection["body"]["artifacts"]
                if artifact["format"] == "text"
            ]
            observed = []
            for stream in streams:
                selected = runtime.analyze("preview_artifact", [stream], {})
                saved = runtime.preserve_evidence(selected["analysis_id"])
                default = EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])
                (row,) = runtime.analyze("preview_artifact", [default], {})["blocks"][1]["rows"]
                observed.append(row["text"].encode())
            assert sorted(observed) == sorted([stdout, stderr])

            both = runtime.analyze("preview_artifact", streams, {})
            saved = runtime.preserve_evidence(both["analysis_id"])
            with pytest.raises(RuntimeFailure) as ambiguous:
                runtime.analyze(
                    "preview_artifact",
                    [EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])],
                    {},
                )
            assert ambiguous.value.code == "INVALID_INPUT"
        finally:
            runtime.close()


@pytest.mark.process
def test_capture_oracle_gets_full_workload_logs_but_keeps_its_own_diagnostics(
    tmp_path: Path,
) -> None:
    oracle_stdout = b"oracle-out-" * 2_000
    oracle_stderr = b"oracle-err-" * 2_000
    oracle = [
        sys.executable,
        "-c",
        (
            "import os, pathlib; "
            "assert pathlib.Path(os.environ['FLAMEOX_CAPTURE_STDOUT']).read_bytes() "
            "== b'workload-out-' * 2000; "
            "assert pathlib.Path(os.environ['FLAMEOX_CAPTURE_STDERR']).read_bytes() "
            "== b'workload-err-' * 2000; "
            "os.write(1, b'oracle-out-' * 2000); os.write(2, b'oracle-err-' * 2000)"
        ),
    ]
    experiment = ExperimentDesign(
        cases=[ExperimentCase(name="baseline"), ExperimentCase(name="candidate")],
        blocks=1,
        seed=3,
        metric="wall_time_ns",
        estimand="median_difference",
        practical_threshold=0,
        semantic_oracle=oracle,
    )

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import os; os.write(1, b'workload-out-' * 2000); "
                        "os.write(2, b'workload-err-' * 2000)",
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                experiment=experiment,
                limits=RequestLimits(max_output_bytes=1_000_000),
                preserve=True,
            )
            execution = result["capture"]["executions"][0]
            assert execution["status"] == "succeeded"
            oracle_result = execution["semantic_oracle"]
            assert oracle_result["status"] == "passed"
            oracle_diagnostics = oracle_result["console_diagnostics"]
            assert oracle_diagnostics["stdout_observed_bytes"] == len(oracle_stdout)
            assert oracle_diagnostics["stderr_observed_bytes"] == len(oracle_stderr)
            assert oracle_diagnostics["stdout_retained_bytes"] + oracle_diagnostics[
                "stdout_omitted_bytes"
            ] == len(oracle_stdout)
            assert oracle_diagnostics["stderr_retained_bytes"] + oracle_diagnostics[
                "stderr_omitted_bytes"
            ] == len(oracle_stderr)
            assert oracle_diagnostics["stdout_omitted_bytes"] > 0
            assert oracle_diagnostics["stderr_omitted_bytes"] > 0
            assert oracle_diagnostics["stdout_complete"] is True
            assert oracle_diagnostics["stderr_complete"] is True
            return result
        finally:
            runtime.close()

    result = anyio.run(exercise)
    execution = result["capture"]["executions"][0]
    assert execution["output_streams"] is not None
    assert execution.get("console_diagnostics") is None
    preserved = result["preserved"]
    assert isinstance(preserved, dict)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        manifest = reopened.read_evidence(str(preserved["evidence_id"]))
        roles = _capture_roles(manifest)
        assert "capture-0001/oracle_stdout" not in roles
        assert "capture-0001/oracle_stderr" not in roles
    finally:
        reopened.close()


@pytest.mark.process
@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("console_output", ["diagnostics", "full"])
@pytest.mark.parametrize(
    ("provider_id", "operation", "analysis_arguments", "missing_role", "exit_code"),
    [
        ("observations", "summarize_failures", {}, "observations", 7),
        *(
            pytest.param(
                "perf",
                "rank_cpu_hotspots",
                {},
                "cpu-profile",
                exit_code,
                marks=pytest.mark.skipif(os.name != "posix", reason="executable collector fixture"),
            )
            for exit_code in (0, 7)
        ),
        (
            "benchmark-samples",
            "analyze_benchmark_scaling",
            {"input_dimension": "size"},
            "benchmark",
            7,
        ),
    ],
)
def test_missing_native_artifact_keeps_capture_diagnostics_for_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    preserve: bool,
    console_output: Literal["diagnostics", "full"],
    provider_id: str,
    operation: str,
    analysis_arguments: dict[str, Any],
    missing_role: str,
    exit_code: int,
) -> None:
    workload = tmp_path / "missing_observations.py"
    workload.write_text(
        "import os, sys; os.write(1, b'failure-output'); "
        f"os.write(2, b'failure-error'); sys.exit({exit_code})",
        encoding="utf-8",
    )

    if provider_id == "perf":
        # #56: perf can open its output before it discovers that sampling failed.
        collector = tmp_path / "perf"
        collector.write_text(
            f"#!{sys.executable}\nimport pathlib,sys,runpy\n"
            "pathlib.Path(sys.argv[sys.argv.index('--output')+1]).touch()\n"
            f"runpy.run_path({str(workload)!r})\n"
        )
        collector.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, str(workload)],
                    cwd=str(tmp_path),
                    provider_id=provider_id,
                    console_output=console_output,
                    analysis_arguments=analysis_arguments,
                ),
                operation,
                limits=RequestLimits(max_output_bytes=64 * 1024),
                preserve=preserve,
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    execution = result["capture"]["executions"][0]
    assert result["operation"] == operation
    assert execution["status"] == "failed"
    assert result["analysis_failure"]["code"] == "EXECUTION_FAILURE"
    assert result["analysis_failure"]["details"]["analysis_source_count"] == 0
    assert execution["returncode"] == exit_code
    assert execution["failure_code"] == (None if exit_code else "CAPTURE_ARTIFACT_MISSING")
    retained = provider_id == "perf" and exit_code != 0
    assert execution["missing_artifact_roles"] == ([] if retained else [missing_role])
    profiles = [item for item in result["inputs"] if item["format"] == "perf-data"]
    assert [item["size_bytes"] for item in profiles] == ([0] if retained else [])
    console = [item for item in result["inputs"] if item["format"] != "perf-data"]
    if console_output == "diagnostics":
        diagnostics = execution["console_diagnostics"]
        assert diagnostics["stdout_observed_bytes"] == len(b"failure-output")
        assert diagnostics["stderr_observed_bytes"] == len(b"failure-error")
        assert diagnostics["stdout"] == "failure-output"
        assert diagnostics["stderr"] == "failure-error"
        assert console == []
    else:
        assert execution["output_streams"]["stdout_bytes"] == len(b"failure-output")
        assert execution["output_streams"]["stderr_bytes"] == len(b"failure-error")
        assert len(console) == 2
        assert {item["format"] for item in console} == {"text"}
    if preserve:
        preserved = result["preserved"]
        assert isinstance(preserved, dict)
        assert preserved["evidence_id"]
        reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            manifest = reopened.read_evidence(str(preserved["evidence_id"]))
            assert manifest["body"]["analysis_request"]["inputs"] == []
            assert manifest["body"]["source_layout"]["analysis_sources"] == []
            with pytest.raises(RuntimeFailure) as missing:
                reopened.analyze(
                    "preview_artifact",
                    [EvidenceSource(kind="evidence", evidence_id=preserved["evidence_id"])],
                    {},
                )
            assert missing.value.code == "INVALID_INPUT"
            stored = manifest["body"]["capture_request"]["executions"][0]
            if console_output == "diagnostics":
                assert stored["console_diagnostics"]["stdout"] == "failure-output"
                assert stored["console_diagnostics"]["stderr"] == "failure-error"
            else:
                payloads = [
                    path.read_bytes()
                    for path in (reopened.repository.root / "artifacts" / "sha256").rglob("payload")
                ]
                assert sorted(payloads) == ([b""] if profiles else []) + [
                    b"failure-error",
                    b"failure-output",
                ]
        finally:
            reopened.close()
    else:
        assert "preserved" not in result


@pytest.mark.process
@pytest.mark.skipif(sys.platform != "linux", reason="Linux perf executable fixture")
@pytest.mark.parametrize("mode", ["diagnostics", "full"])
@pytest.mark.parametrize("failure", ["probe", "capture", "empty", "truncated", "unrelated"])
@settings(max_examples=3, deadline=None)
@given(frequency=st.integers(1, 1000), graph=st.sampled_from(["fp", "dwarf"]))
def test_perf_record_permission_is_specific_to_the_requested_mode(
    mode: Literal["diagnostics", "full"], failure: str, frequency: int, graph: str
) -> None:
    async def exercise(root: Path) -> None:
        profile = b"bad" if failure == "truncated" else b""
        collector = root / "perf"
        collector.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
            "if sys.argv[1] == 'script':\n"
            "    Path(__file__).with_name('decoded').touch()\n"
            "    sys.exit(2)\n"
            f"assert sys.argv[1:6] == ['record','--freq','{frequency}','--call-graph','{graph}']\n"
            "args = sys.argv[sys.argv.index('--')+1:]\n"
            "probe = args[1:] == ['-I','-S','-c','pass']\n"
            "Path('checked' if probe else 'measured').touch()\n"
            f"if probe and {failure != 'probe'}: sys.exit(0)\n"
            f"if {failure in ('empty', 'truncated')}:\n"
            f"    Path(sys.argv[sys.argv.index('--output')+1]).write_bytes({profile!r})\n"
            "print('private detail', file=sys.stderr)\n"
            f"if {failure == 'unrelated'}: print('permission denied on file',file=sys.stderr)\n"
            "else: print('No permission to enable cycles:u event.',file=sys.stderr)\n"
            "sys.exit(1)\n"
        )
        collector.chmod(0o755)
        target = CaptureTarget(
            argv=[sys.executable, "-V"],
            cwd=str(root),
            provider_id="perf",
            capture_arguments={"frequency": frequency, "call_graph": graph},
            environment={"PATH": str(root)},
            console_output=mode,
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            if failure == "probe":
                with pytest.raises(RuntimeFailure, match="perf_event_paranoid") as error:
                    await runtime.capture_and_analyze(target, "rank_cpu_hotspots")
                assert error.value.code == "UNAVAILABLE_CAPABILITY"
                assert "private detail" not in str(error.value)
            else:
                result = await runtime.capture_and_analyze(
                    target, "rank_cpu_hotspots", preserve=True
                )
                expected = None if failure == "unrelated" else "PERF_EVENT_ACCESS_DENIED"
                assert result["analysis_failure"]["details"].get("collector_diagnostic") == expected
                saved = runtime.read_evidence_agent_projection(result["preserved"]["evidence_id"])
                assert "private detail" not in str(saved)
                recorded = saved["body"]["analysis_request"]["failure"]
                assert recorded.get("collector_diagnostic") == expected
                if failure in ("empty", "truncated"):
                    assert (root / "decoded").exists() == (failure == "truncated")
                    profiles = [
                        item for item in saved["body"]["artifacts"] if item["format"] == "perf-data"
                    ]
                    assert [item["size_bytes"] for item in profiles] == [len(profile)]
                    assert recorded["code"] == (
                        "DECODE_FAILURE" if failure == "truncated" else "EXECUTION_FAILURE"
                    )
            assert (root / "checked").exists()
            assert (root / "measured").exists() == (failure != "probe")
        finally:
            runtime.close()

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", directory + os.pathsep + os.environ["PATH"])
        anyio.run(exercise, Path(directory))
