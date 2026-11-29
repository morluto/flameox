from __future__ import annotations

import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import psutil
import pytest

from flameox.execution import ExecutionOutcome, ExecutionRequest, SubprocessBroker
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    ExperimentCase,
    ExperimentDesign,
    RequestLimits,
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
@pytest.mark.parametrize("noisy_oracle", [False, True])
def test_zero_exit_output_limit_is_preserved_as_failed_capture(
    tmp_path: Path, noisy_oracle: bool
) -> None:
    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        runtime.broker = ExitedBeforeCollectionBroker()
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "print('ok')" if noisy_oracle else "import os; os.write(1, b'x' * 2048)",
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
                    semantic_oracle=[sys.executable, "-c", "import os; os.write(1, b'x' * 2048)"],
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
            assert CaptureRequest.model_validate(request | {"executions": stored[::-1]})
            for mutation in (
                {"experiment": None},
                {"mode": "single"},
                {"executions": stored[:-1]},
                {"executions": [*stored, stored[0]]},
                {"executions": [stored[0], stored[0]]},
                {"executions": [stored[0], stored[1] | {"block": 2}]},
            ):
                with pytest.raises(ValidationError):
                    CaptureRequest.model_validate(request | mutation)
        finally:
            reopened.close()

    anyio.run(exercise)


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
