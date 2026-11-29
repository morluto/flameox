from __future__ import annotations

import errno
import hashlib
import os
import signal
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import psutil
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.execution import ExecutionOutcome, ExecutionRequest, SubprocessBroker
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    ExperimentCase,
    ExperimentDesign,
    RequestLimits,
    RuntimeFailure,
    WorkloadBudget,
)


class ExitedBeforeCollectionBroker(SubprocessBroker):
    """Exercise the valid schedule where a short producer exits before collection."""

    async def run(
        self,
        request: ExecutionRequest,
        *,
        on_started: Callable[[int], Awaitable[None]] | None = None,
        on_cleanup: Callable[[bool], Awaitable[None]] | None = None,
    ) -> ExecutionOutcome:
        async def wait_for_exit(pid: int) -> None:
            if on_started is not None:
                await on_started(pid)
            with anyio.fail_after(5):
                while psutil.pid_exists(pid):
                    try:
                        if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                            break
                    except psutil.NoSuchProcess:
                        break
                    await anyio.sleep(0.01)
            await anyio.sleep(0)

        return await super().run(request, on_started=wait_for_exit, on_cleanup=on_cleanup)


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a script with a stale interpreter path")
@pytest.mark.parametrize("failed_launch", ["single", "scheduled", "oracle"])
@pytest.mark.anyio
async def test_launch_failure_preserves_completed_work_and_unreported_exit(
    tmp_path: Path, failed_launch: str
) -> None:
    stale = tmp_path / "report"
    stale.write_text(f"#!{tmp_path}/removed-venv/bin/python\n")
    stale.chmod(0o755)
    good = [sys.executable, "-c", "print('measured')"]
    target = CaptureTarget(
        cwd=str(tmp_path),
        provider_id="direct",
        argv=[str(stale)] if failed_launch == "single" else good,
    )
    experiment = None
    if failed_launch != "single":
        experiment = ExperimentDesign(
            cases=[
                ExperimentCase(name="baseline"),
                ExperimentCase(
                    name="candidate", argv=[str(stale)] if failed_launch == "scheduled" else None
                ),
            ],
            blocks=1,
            seed=0,
            metric="wall_time_ns",
            estimand="mean_difference",
            practical_threshold=0,
            semantic_oracle=[str(stale)] if failed_launch == "oracle" else None,
        )
    store = tmp_path / "evidence"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        result = await runtime.capture_and_analyze(
            target, "preview_artifact", experiment=experiment, preserve=True
        )
        evidence_id = result["preserved"]["evidence_id"]
    finally:
        runtime.close()

    reopened = AnalysisRuntime(evidence_directory=store)
    try:
        body = reopened.read_evidence(evidence_id)["body"]
        executions = body["capture_request"]["executions"]
        if failed_launch == "scheduled":
            healthy, failure = executions
            assert (healthy["case"], healthy["status"], healthy["returncode"]) == (
                "baseline",
                "succeeded",
                0,
            )
            assert failure["case"] == "candidate"
            failures = [failure]
        elif failed_launch == "oracle":
            assert len(executions) == 2
            assert all(
                x["returncode"] == 0 and x["failure_code"] == "SEMANTIC_ORACLE_FAILED"
                for x in executions
            )
            failures = [x["semantic_oracle"] for x in executions]
        else:
            failures = executions

        assert failures
        for failure in failures:
            assert failure["status"] == "failed"
            assert failure["failure_code"] == "EXECUTION_FAILURE"
            assert failure["returncode"] is None
            assert failure["limit"] is None
            if failed_launch == "oracle":
                console = failure["console_diagnostics"]
                assert console["stdout_observed_bytes"] == console["stderr_observed_bytes"] == 0
            else:
                console = failure["output_streams"]
                assert console["stdout_bytes"] == console["stderr_bytes"] == 0
            assert not console["stdout_complete"] and not console["stderr_complete"]
        measured_outputs = [
            a for a in body["artifacts"] if a["role"].endswith("/stdout") and a["size_bytes"]
        ]
        assert len(measured_outputs) == {"single": 0, "scheduled": 1, "oracle": 2}[failed_launch]
        for artifact in measured_outputs:
            assert artifact["sha256"] == hashlib.sha256(b"measured\n").hexdigest()
    finally:
        reopened.close()


@pytest.mark.process
@pytest.mark.anyio
@pytest.mark.parametrize("scenario", ["single", "scheduled", "oracle"])
async def test_capture_preserves_failed_console_setup_without_launching_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    directory = {
        "single": "console-0001",
        "scheduled": "console-0002",
        "oracle": "oracle-console-0002",
    }[scenario]
    original_open = os.open

    def open_stream(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
        if (
            isinstance(path, Path)
            and path.parent.name == directory
            and path.name == "stderr"
            and flags & os.O_CREAT
        ):
            raise OSError(errno.ENOSPC, "fixture storage exhausted")
        return original_open(path, flags, mode, **kwargs)

    monkeypatch.setattr("flameox.console_output.os.open", open_stream)
    workload_marker = tmp_path / "workload"
    oracle_marker = tmp_path / "oracle"

    def marked_command(marker: Path) -> list[str]:
        return [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "with_marker = Path(sys.argv[1]); "
            "with_marker.write_bytes(with_marker.read_bytes() + b'x' "
            "if with_marker.exists() else b'x'); print('measured')",
            str(marker),
        ]

    experiment = (
        None
        if scenario == "single"
        else ExperimentDesign(
            cases=[ExperimentCase(name="baseline"), ExperimentCase(name="candidate")],
            blocks=1,
            seed=0,
            metric="wall_time_ns",
            estimand="mean_difference",
            practical_threshold=0,
            semantic_oracle=marked_command(oracle_marker) if scenario == "oracle" else None,
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=marked_command(workload_marker),
                cwd=str(tmp_path),
                provider_id="direct",
                console_output="full",
            ),
            "preview_artifact",
            experiment=experiment,
            preserve=True,
        )
        body = runtime.read_evidence(result["preserved"]["evidence_id"])["body"]
    finally:
        runtime.close()

    executions = body["capture_request"]["executions"]
    if scenario == "oracle":
        assert [execution["returncode"] for execution in executions] == [0, 0]
        failed = executions[-1]["semantic_oracle"]
        assert oracle_marker.read_bytes() == b"x"
    else:
        failed = executions[-1]
    assert failed["status"] == "failed"
    assert failed["failure_code"] == "EXECUTION_FAILURE"
    assert failed["returncode"] is None
    assert failed.get("output_streams") is None
    if scenario == "single":
        assert not workload_marker.exists()
    else:
        assert executions[0]["status"] == "succeeded"
        assert workload_marker.read_bytes() == (b"xx" if scenario == "oracle" else b"x")
    measured = [a for a in body["artifacts"] if a["role"].endswith("/stdout")]
    assert len(measured) == {"single": 0, "scheduled": 1, "oracle": 2}[scenario]
    assert all(a["sha256"] == hashlib.sha256(b"measured\n").hexdigest() for a in measured)


@pytest.mark.process
@pytest.mark.anyio
async def test_capture_retains_a_zero_elapsed_timeout_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hold only the elapsed-time observations steady. The real asyncio deadline still fires.
    monkeypatch.setattr("flameox.execution.time.monotonic_ns", lambda: 42)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "import time; time.sleep(5)"],
                cwd=str(tmp_path),
                provider_id="direct",
                budget=WorkloadBudget(timeout_seconds=0.05),
            ),
            "preview_artifact",
            preserve=True,
        )
        saved = runtime.read_evidence(result["preserved"]["evidence_id"])
        (execution,) = saved["body"]["capture_request"]["executions"]
        assert execution["wall_time_ns"] == 0
        assert execution["limit"]["kind"] == "timeout"
        assert execution["limit"]["observed"] == 0
        assert execution["limit"]["observation_available"] is True
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("noisy_oracle", [False, True])
@settings(max_examples=5, deadline=None)
@given(stdout_bytes=st.integers(513, 1024), stderr_bytes=st.integers(512, 1024))
def test_zero_exit_output_limit_is_preserved_as_failed_capture(
    noisy_oracle: bool, stdout_bytes: int, stderr_bytes: int
) -> None:
    async def exercise(tmp_path: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        runtime.broker = ExitedBeforeCollectionBroker()
        noisy = f"import os; os.write(1, b'x' * {stdout_bytes}); os.write(2, b'y' * {stderr_bytes})"
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "print('ok')" if noisy_oracle else noisy,
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                    console_output="full",
                ),
                "preview_artifact",
                limits=RequestLimits(max_output_bytes=1024),
                preserve=True,
                experiment=ExperimentDesign(
                    cases=[ExperimentCase(name="baseline"), ExperimentCase(name="candidate")],
                    blocks=1,
                    seed=7,
                    metric="wall_time_ns",
                    estimand="median_difference",
                    practical_threshold=1.0000000000000001e18 if noisy_oracle else 2**53 + 1,
                    semantic_oracle=[sys.executable, "-c", noisy],
                ),
            )
            for execution in result["capture"]["executions"]:
                assert execution["returncode"] == 0
                assert execution["status"] == "failed"
                if noisy_oracle:
                    assert execution["failure_code"] == "SEMANTIC_ORACLE_FAILED"
                    oracle = execution["semantic_oracle"]
                    assert oracle["returncode"] == 0
                    assert oracle["failure_code"] == "LIMIT_EXCEEDED"
                    assert oracle["status"] == "failed"
                else:
                    assert execution["failure_code"] == "LIMIT_EXCEEDED"
                    assert execution["semantic_oracle"] is None
                failed = execution["semantic_oracle"] if noisy_oracle else execution
                assert failed["limit"]["observed"] == stdout_bytes + stderr_bytes
                assert failed["limit"]["observation_available"]
                streams = failed["output_streams"]
                assert streams["stdout_bytes"] + streams["stderr_bytes"] == 1024
            evidence_id = result["preserved"]["evidence_id"]
        finally:
            runtime.close()
        reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            manifest = reopened.read_evidence(evidence_id)
            from pydantic import ValidationError

            from flameox.evidence_models import CaptureRequest

            request = manifest["body"]["capture_request"]
            assert request["experiment"]["practical_threshold"] == (
                1.0000000000000001e18 if noisy_oracle else str(2**53 + 1)
            )
            stored = request["executions"]
            assert stored == result["capture"]["executions"]
            projected = reopened.read_evidence_agent_projection(evidence_id)["body"][
                "capture_request"
            ]["executions"]
            raw, safe = stored[0], projected[0]
            failed = raw["semantic_oracle"] if noisy_oracle else raw
            safe_failed = safe["semantic_oracle"] if noisy_oracle else safe
            assert safe_failed["limit"] == failed["limit"]
            for observed, available in ((0, False), (None, True)):
                changed = failed | {
                    "limit": failed["limit"]
                    | {"observed": observed, "observation_available": available}
                }
                changed_execution = raw | {"semantic_oracle": changed} if noisy_oracle else changed
                with pytest.raises(ValidationError):
                    CaptureRequest.model_validate(
                        request | {"executions": [changed_execution, *stored[1:]]}
                    )

            assert CaptureRequest.model_validate(request | {"executions": stored[::-1]})
            for mutation in (
                {"experiment": None},
                {"mode": "single"},
                {"executions": [stored[0] | {"wall_time_ns": None}, *stored[1:]]},
                {"executions": stored[:-1]},
                {"executions": [*stored, stored[0]]},
                {"executions": [stored[0], stored[0]]},
                {"executions": [stored[0], stored[1] | {"block": 2}]},
            ):
                with pytest.raises(ValidationError):
                    CaptureRequest.model_validate(request | mutation)
            if noisy_oracle:
                path = next((tmp_path / "evidence" / "evidence").rglob("manifest.json"))
                stored_bytes = path.read_bytes()
                original = b'"practical_threshold":1000000000000000100'
                assert original in stored_bytes
                path.write_bytes(stored_bytes.replace(original, original[:-1] + b"1"))
                with pytest.raises(RuntimeFailure) as failure:
                    reopened.read_evidence(evidence_id)
                assert failure.value.code == "REPOSITORY_CORRUPTION"
        finally:
            reopened.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="POSIX signal return codes")
@settings(deadline=None)
@given(signal_name=st.sampled_from(("SIGTERM", "SIGUSR1", "SIGUSR2")))
def test_capture_preserves_observed_signal_returncodes(signal_name: str) -> None:
    interrupt = [sys.executable, "-c", f"import signal; signal.raise_signal(signal.{signal_name})"]
    expected_returncode = -int(getattr(signal, signal_name))

    async def exercise(root: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=root / "evidence")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "pass"], cwd=str(root), provider_id="direct"
                ),
                "preview_artifact",
                preserve=True,
                experiment=ExperimentDesign(
                    cases=[
                        ExperimentCase(name="interrupted", argv=interrupt),
                        ExperimentCase(name="completed"),
                    ],
                    blocks=1,
                    seed=1,
                    metric="wall_time_ns",
                    estimand="mean_difference",
                    practical_threshold=0,
                    semantic_oracle=interrupt,
                ),
            )
        finally:
            runtime.close()
        executions = result["capture"]["executions"]
        records = {entry["case"]: entry for entry in executions}
        assert records["interrupted"]["returncode"] == expected_returncode
        assert records["interrupted"]["workload_returncode"] == expected_returncode
        assert records["interrupted"]["semantic_oracle"] is None
        assert records["completed"]["workload_returncode"] == 0
        assert records["completed"]["semantic_oracle"]["returncode"] == expected_returncode
        assert result["capture"]["outcome"]["failed_count"] == 2
        reopened = AnalysisRuntime(evidence_directory=root / "evidence")
        try:
            manifest = reopened.read_evidence(result["preserved"]["evidence_id"])
            assert manifest["body"]["capture_request"]["executions"] == executions
        finally:
            reopened.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


def test_only_consistent_terminal_verdicts_can_be_published() -> None:
    from itertools import product

    from pydantic import ValidationError

    from flameox.evidence_models import CaptureExecution, OracleOutcome

    for exit_code, code, alleged in product(
        (None, 0, 1), (None, "LIMIT_EXCEEDED"), ("passed", "failed")
    ):
        valid = (alleged == "passed") == (exit_code == 0 and code is None)
        payload: dict[str, Any] = dict(
            argv=["oracle"], returncode=exit_code, status=alleged, failure_code=code
        )
        if valid:
            assert OracleOutcome.model_validate(payload).status == alleged
        else:
            with pytest.raises(ValidationError):
                OracleOutcome.model_validate(payload)

    for exit_code, code, missing, rejected, oracle, alleged in product(
        (None, 0, 1),
        (
            None,
            "LIMIT_EXCEEDED",
            "CAPTURE_ARTIFACT_MISSING",
            "CAPTURE_ARTIFACT_REJECTED",
            "SEMANTIC_ORACLE_FAILED",
        ),
        (False, True),
        (False, True),
        (None, "passed", "failed"),
        ("pending", "succeeded", "failed"),
    ):
        process_ok = exit_code == 0 and code != "LIMIT_EXCEEDED"
        eligible = process_ok and not missing and not rejected
        success = eligible and oracle != "failed"
        expected_code = (
            "LIMIT_EXCEEDED"
            if code == "LIMIT_EXCEEDED"
            else "CAPTURE_ARTIFACT_MISSING"
            if process_ok and missing
            else "CAPTURE_ARTIFACT_REJECTED"
            if rejected
            else "SEMANTIC_ORACLE_FAILED"
            if oracle == "failed"
            else None
        )
        payload = dict(
            case="base",
            block=1,
            argv=["native"],
            capture_argv=["native"],
            cwd="/tmp",
            returncode=exit_code,
            workload_returncode=exit_code,
            returncode_scope="workload",
            status=alleged,
            failure_code=code,
            wall_time_ns=0,
            containment="broker",
            limit=None,
            collector_executable_sha256="0" * 64,
            workload_executable_sha256="1" * 64,
            missing_artifact_roles=["profile"] if missing else [],
            artifact_rejections=[{"role": "other", "code": "INVALID_INPUT", "message": "bad input"}]
            if rejected
            else [],
            semantic_oracle=dict(
                argv=["oracle"],
                status=oracle,
                returncode=int(oracle == "failed"),
                failure_code=None,
            )
            if oracle
            else None,
        )
        if (
            (oracle is None or eligible)
            and expected_code == code
            and alleged == ("succeeded" if success else "failed")
        ):
            assert CaptureExecution.model_validate(payload).status == alleged
        else:
            with pytest.raises(ValidationError):
                CaptureExecution.model_validate(payload)
