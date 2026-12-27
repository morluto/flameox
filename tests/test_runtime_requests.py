from __future__ import annotations

import asyncio
import errno
import os
import shutil
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import psutil
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.command_binding import ExecutableResolver
from flameox.executable_models import ResolvedExecutable
from flameox.execution import ExecutionRequest
from flameox.providers.environment import SetupFailure
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import CaptureTarget, PathSource, RuntimeFailure
from tests.support.processes import wait_for_pid_file


@pytest.mark.anyio
@settings(max_examples=5, deadline=None)
@given(retry_outages=st.none() | st.integers(0, 3))
@example(retry_outages=None)
@example(retry_outages=1)
async def test_closing_runtime_cannot_start_new_requests(retry_outages: int | None) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        artifact = root / "sample.txt"
        artifact.write_text("one\ntwo\n")
        source = PathSource(path=str(artifact))
        analysis = runtime.analyze("preview_artifact", [source], {})
        destination = str(root / "rescue")
        rescued = runtime.rescue_evidence(analysis["analysis_id"], destination)
        remove = shutil.rmtree
        stat = os.stat

        def interrupt_removal(path: Any, *args: Any, **kwargs: Any) -> None:
            if isinstance(path, (str, Path)) and Path(path) == runtime.scratch:
                raise OSError(errno.EIO, "interrupted cleanup")
            remove(path, *args, **kwargs)

        def unavailable(path: Any, /, *args: Any, **kwargs: Any) -> os.stat_result:
            if isinstance(path, (str, Path)) and Path(path) == runtime.scratch:
                raise OSError(errno.EIO, "scratch lookup is unavailable")
            return stat(path, *args, **kwargs)

        try:
            if retry_outages is None:
                runtime.close()
            else:
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(shutil, "rmtree", interrupt_removal)
                    with pytest.raises(OSError, match="interrupted cleanup"):
                        runtime.close()
                assert runtime.scratch.is_dir()
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(os, "stat", unavailable)
                    for _ in range(retry_outages):
                        with pytest.raises(OSError):
                            runtime.close()
                assert runtime.scratch.is_dir()

            marker = root / "called"
            with pytest.raises(RuntimeFailure) as callback:
                await runtime.run_in_request(marker.touch)
            assert callback.value.code == "SESSION_CLOSED"
            with pytest.raises(RuntimeFailure) as preparation:
                await runtime.dependencies.prepare(["xctrace"])
            assert preparation.value.code == "SESSION_CLOSED"
            with pytest.raises(RuntimeFailure) as capture:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[
                            sys.executable,
                            "-c",
                            "from pathlib import Path; Path('called').touch()",
                        ],
                        cwd=str(root),
                        provider_id="direct",
                    ),
                    "preview_artifact",
                )
            assert capture.value.code == "SESSION_CLOSED"
            assert not marker.exists()
            operations: tuple[Callable[[], object], ...] = (
                lambda: runtime.analyze("preview_artifact", [source], {}),
                lambda: runtime.rescue_evidence(analysis["analysis_id"], destination),
                lambda: runtime.next_analysis_request(analysis),
                lambda: runtime.read_evidence(rescued["evidence_id"]),
                runtime.query_evidence,
            )
            for operation in operations:
                with pytest.raises(RuntimeFailure) as failure:
                    operation()
                assert failure.value.code == "SESSION_CLOSED"
            runtime.close()
            runtime.close()
            assert not runtime.scratch.exists()
        finally:
            remove(runtime.scratch, ignore_errors=True)


@settings(max_examples=6, deadline=None)
@given(
    failure=st.sampled_from([errno.EACCES, errno.EPERM, errno.EIO]),
    outages=st.integers(1, 3),
)
@example(failure=errno.EACCES, outages=1)
def test_unreadable_final_scratch_lookup_keeps_the_session_closing(
    failure: int, outages: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        artifact = root / "sample.txt"
        artifact.write_text("one\n")
        source = PathSource(path=str(artifact))
        analysis = runtime.analyze("preview_artifact", [source], {})
        lstat = os.lstat
        remaining = outages

        def unreadable(path: Any, /, *args: Any, **kwargs: Any) -> os.stat_result:
            nonlocal remaining
            # Fail only the post-removal probe, after cleanup has already deleted scratch.
            if (
                remaining
                and isinstance(path, (str, Path))
                and Path(path) == runtime.scratch
                and not os.path.exists(path)
            ):
                remaining -= 1
                raise OSError(failure, "scratch lookup is unreadable")
            return lstat(path, *args, **kwargs)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "lstat", unreadable)
                for _ in range(outages):
                    with pytest.raises(OSError, match="scratch lookup is unreadable"):
                        runtime.close()
                    with pytest.raises(RuntimeFailure) as refused:
                        runtime.analyze("preview_artifact", [source], {})
                    assert refused.value.code == "SESSION_CLOSED"
                    with pytest.raises(RuntimeFailure) as resumed:
                        runtime.next_analysis_request(analysis)
                    assert resumed.value.code == "SESSION_CLOSED"
                assert remaining == 0
                runtime.close()
            runtime.close()
            assert not runtime.scratch.exists()
            with pytest.raises(RuntimeFailure) as closed:
                runtime.query_evidence()
            assert closed.value.code == "SESSION_CLOSED"
        finally:
            shutil.rmtree(runtime.scratch, ignore_errors=True)


@pytest.mark.anyio
@given(outcomes=st.lists(st.sampled_from(["cancel", "finish", "fail"]), min_size=1, max_size=5))
@example(outcomes=["cancel", "fail", "finish"])
@settings(max_examples=12, deadline=None)
async def test_preparations_hold_scratch_until_the_last_request_settles(
    outcomes: list[str],
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        binding = ExecutableResolver().require_host_tool(sys.executable)
        entered = [anyio.Event() for _ in outcomes]
        release = [anyio.Event() for _ in outcomes]
        starts = iter(range(len(outcomes)))

        async def probe(_timeout: int) -> tuple[ResolvedExecutable, list[str]]:
            index = next(starts)
            entered[index].set()
            await release[index].wait()
            if outcomes[index] == "fail":
                raise SetupFailure("version probe failed")
            return binding, []

        patch.setattr(runtime.dependencies, "_prepare_py_spy", probe)
        tasks = []
        try:
            for ready in entered:
                tasks.append(asyncio.create_task(runtime.dependencies.prepare(["py-spy"])))
                with anyio.fail_after(5):
                    await ready.wait()
            for task, gate, outcome in zip(tasks, release, outcomes, strict=True):
                with pytest.raises(RuntimeFailure) as busy:
                    runtime.close()
                assert busy.value.code == "SESSION_BUSY"
                assert await runtime.run_in_request(runtime.scratch.is_dir)
                if outcome == "cancel":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    gate.set()
                    if outcome == "fail":
                        with pytest.raises(SetupFailure, match="version probe failed"):
                            await task
                    else:
                        await task
        finally:
            for gate in release:
                gate.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            runtime.close()
        assert not runtime.scratch.exists()


@pytest.mark.integration
@pytest.mark.anyio
async def test_provider_publication_waits_for_active_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    replacement = tmp_path / "replacement-py-spy"
    replacement.write_text(f"#!{sys.executable}\nprint('py-spy 0.4.2')\n")
    replacement.chmod(0o755)
    resolver = ExecutableResolver()
    first = resolver.require_host_tool(sys.executable)
    second = resolver.require_host_tool(str(replacement))
    replacement_ready = anyio.Event()
    bindings = iter((first, second))

    async def prepare(_timeout: int) -> tuple[ResolvedExecutable, list[str]]:
        binding = next(bindings)
        if binding is second:
            replacement_ready.set()
        return binding, []

    monkeypatch.setattr(runtime.dependencies, "_prepare_py_spy", prepare)
    started = threading.Event()
    release = threading.Event()

    def admission() -> str | None:
        executable = runtime.dependencies.py_spy_executable()
        started.set()
        if not release.wait(3):
            raise TimeoutError("Admission was not released")
        runtime.dependencies.verify_capture_binding("py-spy", first)
        return executable

    tasks: list[asyncio.Task[Any]] = []
    try:
        await runtime.dependencies.prepare(["py-spy"])
        active = asyncio.create_task(runtime.run_in_request(admission))
        tasks.append(active)
        assert await anyio.to_thread.run_sync(started.wait, 3)
        with pytest.raises(RuntimeFailure) as busy:
            runtime.close()
        assert busy.value.code == "SESSION_BUSY"
        publication = asyncio.create_task(runtime.dependencies.prepare(["py-spy"]))
        tasks.append(publication)
        await replacement_ready.wait()
        try:
            assert not publication.done()
        finally:
            release.set()
        assert await active == str(first.invocation_path)
        await publication
        assert runtime.dependencies.py_spy_executable() == str(second.invocation_path)
    finally:
        release.set()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(*tasks, return_exceptions=True)
        runtime.close()


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.anyio
@pytest.mark.parametrize("cancellation", ["task", "scope"])
@pytest.mark.parametrize("request_kind", ["analysis", "capture_finalization"])
@settings(max_examples=3, deadline=None)
@given(withdrawn=st.lists(st.booleans(), min_size=1, max_size=5))
@example(withdrawn=[False])
@example(withdrawn=[True, False, True, False])
async def test_request_cancellation_joins_worker_before_releasing_state(
    cancellation: str, request_kind: str, withdrawn: list[bool]
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        await _cancel_with_waiters(Path(directory), patch, cancellation, request_kind, withdrawn)


async def _cancel_with_waiters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancellation: str,
    request_kind: str,
    withdrawn: list[bool],
) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    settled = threading.Event()
    scopes: list[anyio.CancelScope] = []
    pid_path = tmp_path / "child.pid"
    execution = ExecutionRequest(
        argv=(
            sys.executable,
            "-c",
            "import os,pathlib,time; "
            "pathlib.Path('child.pid').write_text(str(os.getpid())); time.sleep(30)",
        ),
        executable_binding=ExecutableResolver().require_host_tool(sys.executable),
        cwd=tmp_path,
        allowed_working_roots=(tmp_path,),
        timeout_seconds=None,
        max_output_bytes=1024,
    )

    def operation(*_args: Any, **_kwargs: Any) -> None:
        try:
            runtime.broker.run_sync(execution)
        finally:
            settled.set()
        raise AssertionError("Expected cancellation before analysis completed")

    if request_kind == "capture_finalization":
        monkeypatch.setattr(runtime, "_provider_analysis", operation)

    async def request() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            if request_kind == "analysis":
                await runtime.run_in_request(operation)
            else:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[sys.executable, "-c", "print('captured')"],
                        cwd=str(tmp_path),
                        provider_id="direct",
                    ),
                    "preview_artifact",
                )

    admitted: list[int] = []

    async def follow(index: int) -> bool:
        def read_state() -> bool:
            admitted.append(index)
            return settled.is_set()

        return await runtime.run_in_request(read_state)

    following: list[asyncio.Task[bool]] = []
    active = asyncio.create_task(request())
    try:
        with anyio.fail_after(10):
            pid = await wait_for_pid_file(pid_path)
            following = [asyncio.create_task(follow(i)) for i in range(len(withdrawn))]
            await asyncio.sleep(0)
            assert not admitted
            for task, cancel in zip(following, withdrawn, strict=True):
                if cancel:
                    task.cancel()
            if cancellation == "task":
                active.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await active
            else:
                scopes[0].cancel()
                await active
            assert settled.is_set()
            results = await asyncio.gather(*following, return_exceptions=True)
            for result, cancel in zip(results, withdrawn, strict=True):
                if cancel:
                    assert isinstance(result, asyncio.CancelledError)
                else:
                    assert result is True
            assert sorted(admitted) == [i for i, cancel in enumerate(withdrawn) if not cancel]
            assert not psutil.pid_exists(pid)
            assert not list(runtime.scratch.glob("capture-*"))
    finally:
        for task in following:
            task.cancel()
        active.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(active, *following, return_exceptions=True)
        runtime.close()


@pytest.mark.anyio
@pytest.mark.parametrize("cancellation", ["task", "scope"])
@settings(max_examples=5, deadline=None)
@given(contents=st.text(alphabet="abcXYZ012", min_size=1, max_size=24))
async def test_cancelled_provider_verification_keeps_session_until_the_thread_settles(
    cancellation: str, contents: str
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "evidence")
        executable = root / "py-spy"
        executable.write_text(f"#!{sys.executable}\nprint({contents!r})\n")
        executable.chmod(0o755)
        binding = ExecutableResolver().require_host_tool(str(executable))
        previous = ExecutableResolver().require_host_tool(sys.executable)
        preparations = iter((previous, binding))
        started = threading.Event()
        released = threading.Event()
        settled = threading.Event()
        observed_scratch: list[bool] = []
        scopes: list[anyio.CancelScope] = []
        bind = runtime.dependencies._bind

        async def prepared(_timeout: int) -> tuple[ResolvedExecutable, list[str]]:
            return next(preparations), []

        def verify(candidate: str) -> ResolvedExecutable:
            started.set()
            try:
                if not released.wait(5):
                    raise TimeoutError("The verification fixture was not released.")
                observed_scratch.append(runtime.scratch.is_dir())
                return bind(candidate)
            finally:
                settled.set()

        async def prepare() -> None:
            with anyio.CancelScope() as scope:
                scopes.append(scope)
                await runtime.dependencies.prepare(["py-spy"])

        patch.setattr(runtime.dependencies, "_prepare_py_spy", prepared)
        await runtime.dependencies.prepare(["py-spy"])
        patch.setattr(runtime.dependencies, "_bind", verify)
        task = asyncio.create_task(prepare())
        try:
            assert await anyio.to_thread.run_sync(started.wait, 5)
            if cancellation == "task":
                task.cancel()
            else:
                scopes[0].cancel()
            await asyncio.sleep(0)
            with pytest.raises(RuntimeFailure) as busy:
                runtime.close()
            assert busy.value.code == "SESSION_BUSY"
            assert runtime.scratch.is_dir()
        finally:
            released.set()
            await asyncio.gather(task, return_exceptions=True)
            try:
                if started.is_set():
                    assert await anyio.to_thread.run_sync(settled.wait, 5)
                patch.setattr(runtime.dependencies, "_bind", bind)
                if runtime.scratch.is_dir():
                    assert runtime.dependencies.py_spy_executable() == str(previous.invocation_path)
            finally:
                runtime.close()
        if cancellation == "task":
            assert task.cancelled()
        assert observed_scratch == [True]
        assert not runtime.scratch.exists()
