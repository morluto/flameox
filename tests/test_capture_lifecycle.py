from __future__ import annotations

import asyncio
import hashlib
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    ExperimentCase,
    ExperimentDesign,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from tests.support.processes import process_is_alive, wait_for_pid_file


@pytest.mark.integration
@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(fail_at=st.integers(1, 4))
@example(fail_at=1)
@example(fail_at=4)
def test_progress_failure_cannot_discard_completed_capture(cancelled: bool, fail_at: int) -> None:
    async def exercise(tmp_path: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        calls = 0

        async def fail_progress(current: int, total: int, message: str) -> None:
            nonlocal calls
            calls += 1
            if calls == fail_at:
                if cancelled:
                    raise asyncio.CancelledError()
                raise RuntimeError("private progress diagnostic")

        async def run() -> None:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "print(1)"],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                experiment=ExperimentDesign(
                    cases=[ExperimentCase(name="before"), ExperimentCase(name="after")],
                    blocks=1,
                    seed=7,
                    metric="wall_time_ns",
                    estimand="mean_difference",
                    practical_threshold=0,
                ),
                progress=fail_progress,
                preserve=True,
            )
            manifest = runtime.read_evidence(result["preserved"]["evidence_id"])
            assert "private progress" not in str(manifest)
            assert [e["status"] for e in manifest["body"]["capture_request"]["executions"]] == [
                "succeeded"
            ] * 2

        try:
            if cancelled:
                with pytest.raises(asyncio.CancelledError):
                    await run()
                assert not list(runtime.scratch.glob("capture-*"))
                assert runtime.query_evidence()["evidence"] == []
            else:
                await run()
            assert calls == fail_at
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.parametrize("fail_close", [False, True])
@settings(max_examples=5, deadline=None)
@given(row_limit=st.integers(1, 8))
def test_capture_cancelled_before_admission_keeps_cancellation_during_shutdown(
    fail_close: bool, row_limit: int
) -> None:
    async def exercise(root: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        marker = root / "started"
        target = CaptureTarget(
            argv=[
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            ],
            cwd=str(root),
            provider_id="direct",
        )
        loop = asyncio.get_running_loop()
        shutdown_result: asyncio.Future[None] = loop.create_future()

        def interrupt_cleanup(_directory: TemporaryDirectory[str]) -> None:
            raise OSError("shutdown cleanup interrupted")

        def shutdown() -> None:
            try:
                with pytest.MonkeyPatch.context() as patch:
                    if fail_close:
                        patch.setattr(TemporaryDirectory, "cleanup", interrupt_cleanup)
                    runtime.close()
            except BaseException as failure:
                shutdown_result.set_exception(failure)
            else:
                shutdown_result.set_result(None)

        try:
            with anyio.CancelScope() as caller:
                caller.cancel()
                loop.call_soon(shutdown)
                await runtime.capture_and_analyze(
                    target, "preview_artifact", limits=RequestLimits(max_rows=row_limit)
                )
                pytest.fail("Cancelled capture unexpectedly returned a result.")
            assert caller.cancelled_caught
            if fail_close:
                with pytest.raises(OSError, match="shutdown cleanup interrupted"):
                    await shutdown_result
            else:
                await shutdown_result
            assert not marker.exists()
        finally:
            await asyncio.gather(shutdown_result, return_exceptions=True)
            runtime.close()
        assert not runtime.scratch.exists()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.process
@pytest.mark.serial
def test_cancelled_capture_settles_child_and_removes_scratch(tmp_path: Path) -> None:
    pid_path = tmp_path / "child.pid"

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        task = asyncio.create_task(
            runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import os, pathlib, time; "
                        "pathlib.Path('child.pid').write_text(str(os.getpid())); time.sleep(30)",
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
            )
        )
        try:
            with anyio.fail_after(5):
                pid = await wait_for_pid_file(pid_path)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not process_is_alive(pid)
            assert not list(runtime.scratch.glob("capture-*"))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=8, deadline=None)
@given(max_output_bytes=st.integers(32 * 1024**2 + 1, 64 * 1024**2))
@example(max_output_bytes=32 * 1024**2 + 1)
def test_unfulfillable_reservation_preserves_prior_native_capture(max_output_bytes: int) -> None:
    async def exercise(root: Path) -> None:
        limits = RequestLimits(max_output_bytes=max_output_bytes)
        runtime = AnalysisRuntime(evidence_directory=root / "store", limits=limits)
        target = CaptureTarget(
            argv=[sys.executable, "-c", "print('prior capture')"],
            cwd=str(root),
            provider_id="direct",
            console_output="full",
        )
        try:
            prior = await runtime.capture_and_analyze(target, "preview_artifact")
            experiment = ExperimentDesign(
                cases=[ExperimentCase(name="a"), ExperimentCase(name="b")],
                blocks=8,
                seed=0,
                metric="wall_time_ns",
                estimand="mean_difference",
                practical_threshold=0,
                semantic_oracle=target.argv,
            )
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(target, "preview_artifact", experiment=experiment)
            assert failure.value.code == "LIMIT_EXCEEDED"
            saved = runtime.preserve_evidence(prior["analysis_id"])
            artifacts = runtime.read_evidence(saved["evidence_id"])["body"]["artifacts"]
            assert hashlib.sha256(b"prior capture\n").hexdigest() in {
                item["sha256"] for item in artifacts
            }
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(cancellations=st.integers(1, 4))
@example(cancellations=2)
def test_live_capture_keeps_capacity_reserved_until_unwind(cancellations: int) -> None:
    async def exercise(root: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        started = asyncio.Event()
        request_started = threading.Event()
        release_request = threading.Event()
        target = CaptureTarget(
            argv=[sys.executable, "-c", "print(1)"], cwd=str(root), provider_id="direct"
        )
        limits = RequestLimits(max_output_bytes=1024)

        async def hold_capture(_current: int, _total: int, _message: str) -> None:
            started.set()
            await anyio.sleep_forever()

        def hold_request() -> None:
            request_started.set()
            if not release_request.wait(5):
                raise TimeoutError("The competing request was not released.")

        first = asyncio.create_task(
            runtime.capture_and_analyze(
                target, "preview_artifact", limits=limits, progress=hold_capture
            )
        )
        competing = None
        try:
            with anyio.fail_after(5):
                await started.wait()
            with pytest.raises(RuntimeFailure) as busy:
                runtime.close()
            assert busy.value.code == "SESSION_BUSY"
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(target, "preview_artifact", limits=limits)
            assert failure.value.code == "LIMIT_EXCEEDED"

            competing = asyncio.create_task(runtime.run_in_request(hold_request))
            assert await anyio.to_thread.run_sync(request_started.wait, 5)
            for _ in range(cancellations):
                first.cancel()
                await anyio.wait_all_tasks_blocked()
            assert not first.done()

            release_request.set()
            await competing
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not list(runtime.scratch.glob("capture-*"))
            result = await runtime.capture_and_analyze(target, "preview_artifact", limits=limits)
            assert result["capture"]["outcome"]["status"] == "succeeded"
        finally:
            release_request.set()
            if not first.done():
                first.cancel()
            requests = [first] if competing is None else [first, competing]
            await asyncio.gather(*requests, return_exceptions=True)
        runtime.close()
        assert not runtime.scratch.exists()

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_BYTES", 1024)
        anyio.run(exercise, Path(directory))


@pytest.mark.integration
@pytest.mark.parametrize(
    "ceiling,capacity",
    [("MAX_SESSION_SCRATCH_BYTES", 2048), ("MAX_SESSION_SCRATCH_FILES", 2)],
)
def test_evidence_materialization_cannot_consume_live_capture_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ceiling: str, capacity: int
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "data.txt").write_text("x" * 2048)
    publisher = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        analysis = publisher.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
        preserved = publisher.preserve_evidence(analysis["analysis_id"])
        projection = publisher.read_evidence_agent_projection(preserved["evidence_id"])
        source = EvidenceSource.model_validate(projection["analysis_sources"][0])
    finally:
        publisher.close()
    monkeypatch.setattr(f"flameox.runtime.{ceiling}", capacity)

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        started = asyncio.Event()
        release = asyncio.Event()

        async def hold(current: int, total: int, message: str) -> None:
            started.set()
            await release.wait()

        capture = asyncio.create_task(
            runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "print(1)"],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                limits=RequestLimits(max_output_bytes=1024),
                progress=hold,
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            prior = runtime.analyze(
                "preview_artifact", [PathSource(path=str(bundle / "data.txt"))], {}
            )
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [source], {})
            assert failure.value.code == "LIMIT_EXCEEDED"
            assert not [path for path in runtime.scratch.rglob("*") if path.is_file()]
            assert runtime.preserve_evidence(prior["analysis_id"])["artifact_count"] == 1
        finally:
            capture.cancel()
            await asyncio.gather(capture, return_exceptions=True)
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(label=st.text(alphabet="abc ", min_size=1, max_size=5))
@example(label="one")
def test_capture_records_and_executes_the_request_as_admitted(label: str) -> None:
    async def exercise(root: Path) -> None:
        command = [
            sys.executable,
            "-c",
            "import os, sys; print(sys.argv[1], os.environ['LABEL'])",
            label,
        ]
        target = CaptureTarget(
            argv=command, cwd=str(root), environment={"LABEL": label}, provider_id="direct"
        )
        oracle = [sys.executable, "-c", "pass"]
        design = ExperimentDesign(
            cases=[
                ExperimentCase(name="inherit"),
                ExperimentCase(name="override", argv=[*command[:-1], "override"]),
            ],
            blocks=1,
            seed=1,
            metric="wall_time_ns",
            estimand="mean_difference",
            practical_threshold=0,
            semantic_oracle=oracle,
        )
        admitted_target = target.model_dump(mode="json")
        admitted_design = design.model_dump(mode="json")

        async def edit_request(current: int, total: int, message: str) -> None:
            if current == 0:
                target.argv[-1] = "changed"
                target.environment["LABEL"] = "changed"
                assert design.cases[1].argv is not None and design.semantic_oracle is not None
                design.cases[1].argv[-1] = "changed"
                design.semantic_oracle[-1] = "raise SystemExit(4)"

        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = await runtime.capture_and_analyze(
                target,
                "preview_artifact",
                experiment=design,
                preserve=True,
                progress=edit_request,
            )
            evidence_id = result["preserved"]["evidence_id"]
            target.argv.clear()
            with pytest.raises(ValidationError) as invalid:
                await runtime.capture_and_analyze(target, "preview_artifact", experiment=design)
            assert invalid.value.errors()[0]["loc"] == ("argv",)
        finally:
            runtime.close()
        reopened = AnalysisRuntime(evidence_directory=root / "store")
        try:
            request = reopened.read_evidence(evidence_id)["body"]["capture_request"]
            assert request["target"]["argv"] == admitted_target["argv"]
            assert request["target"]["environment"] == admitted_target["environment"]
            assert request["experiment"] == admitted_design
            for execution in request["executions"]:
                expected = (
                    command if execution["case"] == "inherit" else [*command[:-1], "override"]
                )
                assert execution["argv"] == expected
                assert execution["semantic_oracle"]["argv"] == oracle
                assert execution["semantic_oracle"]["status"] == "passed"
            assert {row["text"] for row in result["blocks"][1]["rows"]} == {
                f"{label} {label}",
                f"override {label}",
            }
        finally:
            reopened.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))
