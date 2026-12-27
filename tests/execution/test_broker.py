from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import anyio
import psutil
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.command_binding import ExecutableResolver
from flameox.execution import (
    ExecutionRequest,
    ProcessCancelledError,
    ProcessDiscoverySource,
    ProcessExecutionError,
    ProcessObservation,
    ProcessSnapshotPhase,
    ResourcePolicy,
    SubprocessBroker,
)
from flameox.process_models import (
    ExitedProcessTermination,
    ProcessCancellationCause,
    SignalledProcessTermination,
    UnreportedProcessTermination,
)
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.scratch_usage import TreeScanFailure, bounded_tree_size
from tests.support.processes import process_is_alive, wait_for_pid_file

pytestmark = [pytest.mark.integration, pytest.mark.process, pytest.mark.serial]

_PYTHON_BINDING = ExecutableResolver().require_host_tool(sys.executable)


def request(tmp_path: Path, *arguments: str, **overrides: object) -> ExecutionRequest:
    values: dict[str, object] = {
        "argv": (sys.executable, *arguments),
        "executable_binding": _PYTHON_BINDING,
        "cwd": tmp_path,
        "allowed_working_roots": (tmp_path,),
        "environment_allowlist": ("PATH",),
        "timeout_seconds": 5,
        "max_output_bytes": 1_000,
    }
    values.update(overrides)
    return ExecutionRequest.model_validate(values)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Uses native dangling symlinks")
@pytest.mark.parametrize("terminal", ["owner", "destination"])
@pytest.mark.parametrize("obstruction", ["symlink", "file"])
@settings(max_examples=3, deadline=None)
@given(payload=st.binary(max_size=24))
async def test_failed_console_admission_settles_without_launch_and_allows_a_new_request(
    terminal: str, obstruction: str, payload: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        owner, missing = root / "owner", root / "missing"
        destination = owner / "console"
        selected = owner if terminal == "owner" else destination
        if terminal == "destination":
            owner.mkdir()
        if obstruction == "symlink":
            selected.symlink_to(missing, target_is_directory=True)
        else:
            selected.write_bytes(payload)
        launched = root / "launched"
        program = "from pathlib import Path; Path('launched').touch(); print('captured')"
        execution = request(root, "-c", program, output_directory=destination, output_root=owner)
        broker = SubprocessBroker()
        with pytest.raises(ProcessExecutionError) as failed:
            await broker.run(execution)
        assert failed.value.code is ErrorCode.EXECUTION_FAILURE
        assert failed.value.process.cancellation_cause is ProcessCancellationCause.IO_FAILURE
        assert failed.value.process.cleanup_complete is True
        assert failed.value.output_sink is None
        assert not launched.exists()
        if obstruction == "symlink":
            assert selected.readlink() == missing
            assert not missing.exists()
        else:
            assert selected.read_bytes() == payload

        selected.unlink()
        with pytest.raises(ProcessExecutionError):
            await broker.run(execution)
        assert not launched.exists()
        retry = request(root, "-c", program, output_directory=destination, output_root=owner)
        outcome = await broker.run(retry)
        assert outcome.stdout == b"captured\n"
        assert launched.exists()


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Uses native directory symlinks")
@pytest.mark.parametrize("replacement_within_owner", [False, True])
@settings(max_examples=3, deadline=None)
@given(tag=st.integers(1, 1_000))
async def test_console_acquisition_rechecks_the_admitted_output_location(
    replacement_within_owner: bool, tag: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        owner = root / "owner"
        admitted = owner / f"admitted-{tag}"
        admitted.mkdir(parents=True)
        replacement = (owner if replacement_within_owner else root) / f"revised-{tag}"
        replacement.mkdir()
        alias = owner / "current"
        alias.symlink_to(admitted, target_is_directory=True)
        launched = root / "launched"
        execution = request(
            root,
            "-c",
            "from pathlib import Path; Path('launched').touch(); print('bound output')",
            output_directory=alias / "console",
            output_root=owner,
        )
        alias.unlink()
        alias.symlink_to(replacement, target_is_directory=True)
        broker = SubprocessBroker()
        with pytest.raises(ProcessExecutionError) as failure:
            await broker.run(execution)
        assert failure.value.code is ErrorCode.EXECUTION_FAILURE
        assert failure.value.process.cancellation_cause is ProcessCancellationCause.IO_FAILURE
        assert failure.value.output_sink is None
        assert not launched.exists()
        assert list(admitted.iterdir()) == list(replacement.iterdir()) == []

        alias.unlink()
        alias.symlink_to(admitted, target_is_directory=True)
        retry = await broker.run(execution)
        assert launched.exists()
        assert retry.stdout == b"bound output\n"
        assert (admitted / "console" / "stdout").read_bytes() == b"bound output\n"
        assert not list(replacement.iterdir())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failure_stage", ["stderr-conflict", "descriptor-wrap", "replaced-stdout", "identity-read"]
)
@settings(max_examples=4, deadline=None)
@given(existing=st.binary(min_size=1, max_size=32))
async def test_failed_console_acquisition_leaves_room_for_retry(
    failure_stage: str, existing: bytes
) -> None:
    if failure_stage == "replaced-stdout" and os.name != "posix":
        pytest.skip("Replacing an open file requires POSIX semantics")
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        output = root / "console"
        output.mkdir()
        stdout = output / "stdout"
        stderr = output / "stderr"
        launched = root / "launched"
        execution = request(
            root,
            "-c",
            "from pathlib import Path; Path('launched').touch(); print('fresh output')",
            output_directory=output,
            output_root=root,
        )
        if failure_stage == "stderr-conflict":
            stderr.write_bytes(existing)
        wrap_descriptor = os.fdopen
        describe_descriptor = os.fstat
        failed_descriptors: list[int] = []

        def refuse_identity(descriptor: int) -> os.stat_result:
            identity = describe_descriptor(descriptor)
            if not failed_descriptors and any(
                os.path.samestat(identity, path.stat()) for path in output.rglob("stdout")
            ):
                failed_descriptors.append(descriptor)
                raise OSError(errno.EIO, "fixture cannot establish stdout identity")
            return identity

        def refuse_stderr(descriptor: int, *args: Any, **kwargs: Any) -> Any:
            if stderr.exists() and os.path.samestat(os.fstat(descriptor), stderr.stat()):
                failed_descriptors.append(descriptor)
                if failure_stage == "replaced-stdout":
                    stdout.rename(output / "retired-stdout")
                    stdout.write_bytes(existing)
                raise OSError(errno.EIO, "fixture cannot wrap stderr")
            return wrap_descriptor(descriptor, *args, **kwargs)

        broker = SubprocessBroker()
        with pytest.MonkeyPatch.context() as patch:
            if failure_stage == "identity-read":
                patch.setattr(os, "fstat", refuse_identity)
            elif failure_stage != "stderr-conflict":
                patch.setattr(os, "fdopen", refuse_stderr)
            with pytest.raises(ProcessExecutionError) as failure:
                await broker.run(execution)

        try:
            assert failure.value.code is ErrorCode.EXECUTION_FAILURE
            assert failure.value.process.cancellation_cause is ProcessCancellationCause.IO_FAILURE
            assert failure.value.output_sink is None
            assert not launched.exists()
            if failure_stage == "replaced-stdout":
                assert stdout.read_bytes() == existing
                stdout.unlink()
            else:
                assert not stdout.exists()
            if failure_stage == "stderr-conflict":
                assert stderr.read_bytes() == existing
                stderr.unlink()
            else:
                assert not stderr.exists()
                (descriptor,) = failed_descriptors
                with pytest.raises(OSError) as closed:
                    os.fstat(descriptor)
                assert closed.value.errno == errno.EBADF
            remaining = ["retired-stdout"] if failure_stage == "replaced-stdout" else []
            assert sorted(path.name for path in output.iterdir()) == remaining
        finally:
            for descriptor in failed_descriptors:
                with suppress(OSError):
                    os.close(descriptor)

        retry = await broker.run(execution)
        assert launched.exists()
        assert retry.stdout == b"fresh output\n"
        assert retry.output_sink is not None and retry.output_sink.stdout_complete
        assert (output / "stdout").read_bytes() == b"fresh output\n"


@pytest.mark.anyio
async def test_sync_worker_bridge_cancellation_settles_child_and_retains_receipt(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "bridge.pid"
    receipts: list[ProcessCancelledError] = []
    execution = request(
        tmp_path,
        "-c",
        "import os, pathlib, time; print('before cancellation', flush=True); "
        "pathlib.Path('bridge.pid').write_text(str(os.getpid())); time.sleep(30)",
        timeout_seconds=3,
    )

    def execute() -> None:
        try:
            SubprocessBroker().run_sync(execution)
        except ProcessCancelledError as error:
            receipts.append(error)
            raise

    with anyio.fail_after(6), anyio.CancelScope() as scope:

        async def cancel_started_child() -> None:
            await wait_for_pid_file(pid_path)
            scope.cancel()

        async with anyio.create_task_group() as group:
            group.start_soon(cancel_started_child)
            await anyio.to_thread.run_sync(execute)

    assert len(receipts) == 1
    assert receipts[0].stdout == b"before cancellation\n"
    assert receipts[0].process.cleanup_complete
    assert receipts[0].process.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
    assert not process_is_alive(int(pid_path.read_text()))


@pytest.mark.anyio
async def test_cancellation_preserves_raw_output_without_waiting_for_inherited_pipes(
    tmp_path: Path,
) -> None:
    child_pid_path = tmp_path / "child.pid"
    code = (
        "import pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "sys.stdout.buffer.write(b'\\xffbefore cancel'); sys.stdout.flush(); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(60)"
    )
    task = asyncio.create_task(
        SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                code,
                str(child_pid_path),
                timeout_seconds=None,
            )
        )
    )
    child_pid: int | None = None
    try:
        child_pid = await wait_for_pid_file(child_pid_path)
        task.cancel()
        with pytest.raises(ProcessCancelledError) as cancelled:
            await asyncio.wait_for(task, timeout=2)
        assert cancelled.value.stdout == b"\xffbefore cancel"
        assert cancelled.value.process.cleanup_complete is True
        assert not process_is_alive(child_pid)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if child_pid is not None and process_is_alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


@settings(max_examples=20, deadline=None)
@given(st.lists(st.text(alphabet="abc{} 09-_'\"\\\t\n雪🌵", max_size=12), max_size=8))
@example(["{}", "{input}", "{{}}", "", "λ\n{}"])
def test_broker_preserves_literal_argument_vectors(arguments: list[str]) -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        marker = root / "should-not-exist"
        vector = [*arguments, f"$(touch {marker})"]
        outcome = SubprocessBroker().run_sync(
            request(
                root,
                "-c",
                "import json, sys; print(json.dumps(sys.argv[1:]))",
                *vector,
                max_output_bytes=4096,
            )
        )
        assert json.loads(outcome.stdout) == vector
        assert not marker.exists()
        assert outcome.process.termination == ExitedProcessTermination(exit_code=0)


@pytest.mark.anyio
@pytest.mark.parametrize("fd", [1, 2])
async def test_root_exit_is_observable_before_draining_a_paused_pipe(fd: int) -> None:
    # The writer fits in the OS pipe but exceeds twice the reader limit.
    # Signal readiness on the other pipe and keep the root alive until we wait.
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        f"import os; os.write({fd}, b'x' * 4096); os.write({3 - fd}, b'!'); os.read(0, 1)",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=512,
    )
    try:
        assert process.stdin and process.stdout and process.stderr
        data, ready = (
            (process.stdout, process.stderr) if fd == 1 else (process.stderr, process.stdout)
        )
        async with asyncio.timeout(5):
            assert await ready.readexactly(1) == b"!"
            asyncio.get_running_loop().call_soon(process.stdin.close)
            await SubprocessBroker._wait_root_exit(process)
            assert process.returncode == 0
            assert await data.read() == b"x" * 4096
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.communicate()


@pytest.mark.anyio
async def test_broker_passes_bounded_stdin_to_jsonc_style_helpers(tmp_path: Path) -> None:
    outcome = await SubprocessBroker().run(
        request(
            tmp_path,
            "-c",
            "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())",
            stdin_bytes=b'{"operation":"modify"}',
        )
    )

    assert outcome.stdout == b'{"operation":"modify"}'
    assert outcome.process.termination == ExitedProcessTermination(exit_code=0)


@pytest.mark.anyio
async def test_broker_bounds_stdin_transfer_when_child_does_not_read(tmp_path: Path) -> None:
    with anyio.fail_after(5), pytest.raises(ProcessExecutionError) as error:
        await SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                "import time; time.sleep(30)",
                stdin_bytes=b"x" * 10_000_000,
                timeout_seconds=0.1,
            )
        )

    assert error.value.code is ErrorCode.EXECUTION_TIMEOUT
    assert error.value.process.cleanup_complete is True


class _CleanupProbe(SubprocessBroker):
    def __init__(self, cancel_at_exit: anyio.CancelScope | None = None) -> None:
        super().__init__()
        self.cancel_at_exit = cancel_at_exit
        self.events: list[str] = []

    async def on_cleanup(self, complete: bool) -> None:
        assert complete
        self.events.append("reported")

    async def _terminate(
        self,
        process: asyncio.subprocess.Process,
        request: ExecutionRequest,
        tracked_descendants: dict[int, float | None],
        *,
        root_identity: psutil.Process | None,
        finish_sampling: Callable[[], Awaitable[None]],
    ) -> bool:
        self.events.append("start")
        if self.cancel_at_exit is not None:
            # The root has exited and its observer is joining this task.
            assert process.returncode is not None
            self.cancel_at_exit.cancel()
        complete = await super()._terminate(
            process,
            request,
            tracked_descendants,
            root_identity=root_identity,
            finish_sampling=finish_sampling,
        )
        self.events.append("settled")
        return complete


@pytest.mark.anyio
async def test_output_limit_settles_cleanup_and_interrupts_a_slow_resource_observer(
    tmp_path: Path,
) -> None:
    broker = _CleanupProbe()
    with anyio.fail_after(5), pytest.raises(ProcessExecutionError) as error:
        await broker.run(
            request(
                tmp_path,
                "-c",
                "import sys,time; time.sleep(0.1); "
                "sys.stdout.write('x' * 100_000); sys.stdout.flush(); time.sleep(30)",
                max_output_bytes=1_000,
                timeout_seconds=None,
                resource_policy=ResourcePolicy(
                    filesystem_path=tmp_path,
                    minimum_free_bytes=0,
                    sampling_interval_ms=10_000,
                ),
            ),
            on_cleanup=broker.on_cleanup,
        )

    assert error.value.code is ErrorCode.LIMIT_EXCEEDED
    assert error.value.process.cleanup_complete is True
    assert broker.events == ["start", "settled", "reported"]
    assert isinstance(error.value.details["process"], dict)
    assert error.value.details["process"]["cancellation_cause"] == "output_limit"
    assert any(item.snapshot_phase == "running" for item in error.value.process_observations)
    assert error.value.stdout == b"x" * 1_000
    assert error.value.stderr == b""


@pytest.mark.anyio
@settings(max_examples=5, deadline=None)
@given(exit_code=st.integers(0, 127))
async def test_cancellation_joins_cleanup_already_started_by_root_exit(exit_code: int) -> None:
    with TemporaryDirectory() as directory:
        workload = request(Path(directory).resolve(), "-c", f"raise SystemExit({exit_code})")
        with anyio.fail_after(5), anyio.CancelScope() as scope:
            broker = _CleanupProbe(scope)
            with pytest.raises(ProcessCancelledError) as cancelled:
                await broker.run(workload, on_cleanup=broker.on_cleanup)
        receipt = cancelled.value.process
        assert receipt.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
        assert receipt.termination == ExitedProcessTermination(exit_code=exit_code)
        assert receipt.cleanup_complete
        assert broker.events == ["start", "settled", "reported"]


def test_run_cleans_up_descendants_after_parent_exits(tmp_path: Path) -> None:
    pid_path = tmp_path / "observed-parent-exit.pid"
    code = (
        "import pathlib, subprocess, sys; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))"
    )

    outcome = SubprocessBroker().run_sync(request(tmp_path, "-c", code, str(pid_path)))

    assert outcome.process.termination == ExitedProcessTermination(exit_code=0)
    assert pid_path.is_file()
    child_pid = int(pid_path.read_text())
    assert not process_is_alive(child_pid)


@pytest.mark.anyio
async def test_no_deadline_cancellation_keeps_cleanup_contract(tmp_path: Path) -> None:
    pid_path = tmp_path / "observed.pid"
    with anyio.fail_after(5), anyio.CancelScope() as scope:

        async def cancel_started_child() -> None:
            await wait_for_pid_file(pid_path)
            scope.cancel()

        async with anyio.create_task_group() as group:
            group.start_soon(cancel_started_child)
            with pytest.raises(ProcessCancelledError) as cancelled:
                await SubprocessBroker().run(
                    request(
                        tmp_path,
                        "-c",
                        "import os, pathlib, time; "
                        "pathlib.Path('observed.pid').write_text(str(os.getpid())); "
                        "time.sleep(60)",
                        timeout_seconds=None,
                    )
                )
    assert cancelled.value.process.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
    assert cancelled.value.process.cleanup_complete is True
    assert not process_is_alive(int(pid_path.read_text()))


@pytest.mark.anyio
@pytest.mark.skipif(
    os.name != "posix", reason="POSIX asyncio connects subprocess pipes on the loop"
)
@pytest.mark.parametrize("before_launch", [True, False], ids=["before-launch", "during-startup"])
async def test_scope_cancellation_across_transport_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_launch: bool
) -> None:
    root_pid = tmp_path / "root.pid"
    child_pid = tmp_path / "child.pid"
    program = (
        "import os, pathlib, subprocess, sys, time; "
        "pathlib.Path('root.pid').write_text(str(os.getpid())); "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "pathlib.Path('child.pid').write_text(str(child.pid)); time.sleep(30)"
    )
    loop = asyncio.get_running_loop()
    connect_pipe = loop.connect_read_pipe
    receipt: ProcessCancelledError | None = None
    try:
        with anyio.fail_after(8), anyio.CancelScope() as scope:

            async def cancel_at_pipe_handoff[P: asyncio.BaseProtocol](
                factory: Callable[[], P], pipe: object
            ) -> tuple[asyncio.ReadTransport, P]:
                # The OS child is running while the broker still awaits its Process handle.
                await wait_for_pid_file(child_pid)
                scope.cancel()
                return await connect_pipe(factory, pipe)

            monkeypatch.setattr(loop, "connect_read_pipe", cancel_at_pipe_handoff)
            if before_launch:
                scope.cancel()
            try:
                await SubprocessBroker().run(request(tmp_path, "-c", program, timeout_seconds=None))
            except ProcessCancelledError as error:
                receipt = error
        assert receipt is not None, "broker cancellation must report the process outcome"
        result = receipt.process
        assert result.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
        assert result.cleanup_complete is True
        if before_launch:
            assert result.termination.kind == "unreported"
            assert not root_pid.exists() and not child_pid.exists()
        else:
            assert result.termination.kind == "signalled"
            assert not process_is_alive(int(root_pid.read_text()))
            assert not process_is_alive(int(child_pid.read_text()))
    finally:
        for path in (root_pid, child_pid):
            if path.exists() and process_is_alive(pid := int(path.read_text())):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.anyio
async def test_child_environment_filters_inherited_values_and_preserves_native_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FX_TEST_MARKER", "must not reach child")
    search_path = os.pathsep.join((f"{tmp_path}{os.sep}bin\udcff", "/usr/bin"))
    outcome = await SubprocessBroker().run(
        request(
            tmp_path,
            "-c",
            "import json,os; print(json.dumps([os.getenv('FX_TEST_MARKER'), os.environ['PATH']]))",
            environment_overrides={"PATH": search_path},
        )
    )
    assert json.loads(outcome.stdout) == [None, search_path]


@pytest.mark.anyio
@pytest.mark.parametrize("overrides", [{"PYTHONPATH": "unsafe"}, {"PATH": "ok\x00bad"}])
async def test_broker_rejects_invalid_overrides(tmp_path: Path, overrides: dict[str, str]) -> None:
    with pytest.raises(DomainError) as error:
        await SubprocessBroker().run(
            request(tmp_path, "-c", "pass", environment_overrides=overrides)
        )
    assert error.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.anyio
async def test_timeout_and_output_budget_terminate_process(tmp_path: Path) -> None:
    with pytest.raises(DomainError) as timeout_error:
        await SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                "import time; time.sleep(10)",
                timeout_seconds=0.05,
            )
        )
    with pytest.raises(ProcessExecutionError) as output_error:
        await SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                "import os; os.write(1, b'a' * 64); os.write(2, b'b' * 64)",
                max_output_bytes=100,
            )
        )

    assert timeout_error.value.code is ErrorCode.EXECUTION_TIMEOUT
    assert output_error.value.code is ErrorCode.LIMIT_EXCEEDED
    assert len(output_error.value.stdout or b"") + len(output_error.value.stderr or b"") == 100
    assert output_error.value.diagnostic_output is None


@pytest.mark.anyio
@pytest.mark.parametrize("child_rss", ["readable", "permission_denied", "process_exited"])
@settings(max_examples=4, deadline=None)
@given(output_bytes=st.integers(1, 8192))
async def test_resource_policy_records_descendant_rss_disk_floor_and_root_growth(
    child_rss: str, output_bytes: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        tmp_path = Path(directory).resolve()
        output = tmp_path / "output"
        output.mkdir()
        root_pid: int | None = None
        sampled = tmp_path / "sampled"
        reads = 0
        memory_info = psutil.Process.memory_info

        async def started(pid: int) -> None:
            nonlocal root_pid
            root_pid = pid

        def read_rss(process: psutil.Process) -> Any:
            nonlocal reads
            if process.pid != root_pid:
                reads += 1
                if reads >= 2:
                    sampled.touch()
                if child_rss == "permission_denied":
                    raise psutil.AccessDenied(process.pid)
                if child_rss == "process_exited":
                    raise psutil.NoSuchProcess(process.pid)
            return memory_info(process)

        patch.setattr(psutil.Process, "memory_info", read_rss)
        child = (
            "from pathlib import Path; import time; value = bytearray(4000000)\n"
            "while not Path('sampled').exists(): time.sleep(0.01)"
        )
        code = (
            "import pathlib, subprocess, sys; "
            f"pathlib.Path(sys.argv[1]).write_bytes(b'x' * {output_bytes}); "
            "subprocess.run([sys.executable, '-c', sys.argv[2]], check=True)"
        )
        outcome = await SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                code,
                str(output / "build.bin"),
                child,
                resource_policy=ResourcePolicy(
                    filesystem_path=tmp_path,
                    writable_roots=(output,),
                    minimum_free_bytes=0,
                    sampling_interval_ms=25,
                ),
            ),
            on_started=started,
        )

        resources = outcome.process.resources
        assert resources is not None
        assert resources.minimum_free_bytes is not None
        assert resources.peak_rss_bytes is not None
        assert resources.peak_rss_bytes > 0
        assert ("peak_rss_bytes" in resources.unavailable_metrics) == (
            child_rss == "permission_denied"
        )
        assert resources.peak_rss_backend == "psutil_recursive_polling"
        assert resources.writable_root_growth_bytes[str(output)] == output_bytes
        assert resources.policy_termination is None
        assert outcome.process.peak_rss_bytes == resources.peak_rss_bytes
        assert any(item.snapshot_phase == "post_root_exit" for item in outcome.process_observations)


@pytest.mark.anyio
@pytest.mark.parametrize("deny_enumeration", [False, True])
@settings(max_examples=5, deadline=None)
@given(budget=st.integers(2_000_000, 32_000_000))
async def test_memory_budget_uses_readable_rss_when_enumeration_fails(
    deny_enumeration: bool, budget: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        if deny_enumeration:

            def denied(process: psutil.Process, *, recursive: bool) -> list[psutil.Process]:
                raise psutil.AccessDenied(process.pid)

            patch.setattr(psutil.Process, "children", denied)

        program = f"""
import time
value = bytearray({budget + 4_000_000})
for index in range(0, len(value), 4096):
    value[index] = 1
time.sleep(10)
"""
        with pytest.raises(ProcessExecutionError) as error:
            await SubprocessBroker().run(
                request(
                    root,
                    "-c",
                    program,
                    resource_policy=ResourcePolicy(
                        filesystem_path=root,
                        minimum_free_bytes=0,
                        maximum_rss_bytes=budget,
                        sampling_interval_ms=25,
                    ),
                )
            )

    assert error.value.code is ErrorCode.LIMIT_EXCEEDED
    process = error.value.process
    assert process.cancellation_cause is ProcessCancellationCause.MEMORY_LIMIT_EXCEEDED
    resources = process.resources
    assert resources is not None
    assert resources.policy_termination is ProcessCancellationCause.MEMORY_LIMIT_EXCEEDED
    assert resources.peak_rss_bytes is not None
    assert process.peak_rss_bytes == resources.peak_rss_bytes > budget
    assert ("peak_rss_bytes" in resources.unavailable_metrics) == deny_enumeration


@pytest.mark.anyio
@pytest.mark.parametrize("by_file_count", [False, True], ids=["byte-limit", "file-limit"])
@pytest.mark.parametrize("keep_alive", [True, False])
@settings(max_examples=5, deadline=None)
@given(file_limit=st.integers(1, 5), byte_limit=st.integers(32, 4096), excess=st.integers(1, 128))
async def test_writable_policy_reports_the_limit_it_observed(
    by_file_count: bool, keep_alive: bool, file_limit: int, byte_limit: int, excess: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        output = root / "bounded-output"
        output.mkdir()
        code = """
from pathlib import Path
import sys, time
output = Path(sys.argv[1])
for index, length in enumerate(sys.argv[3:]):
    ready = output.parent / 'pending'
    ready.write_bytes(bytes(int(length)))
    ready.replace(output / str(index))
if sys.argv[2] == 'stay':
    time.sleep(30)
"""
        extra_bytes = byte_limit + excess
        file_sizes = (
            [0] * (file_limit + 1) if by_file_count else [0] * (file_limit - 1) + [extra_bytes]
        )
        with pytest.raises(ProcessExecutionError) as error:
            await SubprocessBroker().run(
                request(
                    root,
                    "-c",
                    code,
                    str(output),
                    "stay" if keep_alive else "exit",
                    *map(str, file_sizes),
                    resource_policy=ResourcePolicy(
                        filesystem_path=root,
                        writable_roots=(output,),
                        minimum_free_bytes=0,
                        max_observed_files=file_limit,
                        maximum_writable_growth_bytes=byte_limit,
                        sampling_interval_ms=25,
                    ),
                )
            )

    process = error.value.process
    assert process.cleanup_complete
    assert error.value.code is ErrorCode.LIMIT_EXCEEDED
    cause = (
        ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED
        if by_file_count
        else ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED
    )
    assert process.cancellation_cause is cause
    resources = process.resources
    assert resources is not None
    assert resources.policy_termination is cause
    if by_file_count:
        assert resources.observed_file_limit == file_limit
        assert resources.triggering_writable_growth_bytes is None
    else:
        assert resources.triggering_writable_growth_bytes == extra_bytes


@pytest.mark.anyio
@pytest.mark.parametrize("file_ceiling", [False, True], ids=["read-failure", "file-limit"])
@pytest.mark.parametrize("enforce_growth", [False, True], ids=["collect-only", "enforce"])
@settings(max_examples=4, deadline=None)
@given(file_limit=st.integers(1, 8))
async def test_writable_baseline_controls_process_admission(
    file_ceiling: bool, enforce_growth: bool, file_limit: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        base = Path(directory).resolve()
        root = base / "writable"
        root.mkdir()
        console = base / "console"
        scandir = os.scandir
        identity = root.stat()
        processes: list[int] = []

        def denied(path: Any = ".") -> Any:
            matches = (
                os.path.samestat(os.fstat(path), identity)
                if isinstance(path, int)
                else Path(os.fsdecode(path)) == root
            )
            if matches:
                raise PermissionError("test directory unavailable")
            return scandir(path)

        async def started(pid: int) -> None:
            processes.append(pid)

        if file_ceiling:
            for index in range(file_limit + 1):
                (root / str(index)).touch()
        else:
            patch.setattr(os, "scandir", denied)
        work = request(
            base,
            "-c",
            "print('started')",
            output_directory=console,
            output_root=base,
            resource_policy=ResourcePolicy(
                filesystem_path=base,
                writable_roots=(root,),
                max_observed_files=file_limit,
                maximum_writable_growth_bytes=1024 if enforce_growth else None,
                minimum_free_bytes=0,
            ),
        )
        broker = SubprocessBroker()
        if not enforce_growth:
            outcome = await broker.run(work, on_started=started)
            assert len(processes) == 1
            assert outcome.stdout == b"started\n"
            assert outcome.process.resources is not None
            assert f"writable_root_growth:{root}" in outcome.process.resources.unavailable_metrics
            return

        with pytest.raises(ProcessExecutionError) as failure:
            await broker.run(work, on_started=started)

        assert not processes
        assert not console.exists()
        error = failure.value
        assert error.process_observations == ()
        assert error.console is None
        assert isinstance(error.process.termination, UnreportedProcessTermination)
        assert error.process.cleanup_complete is True
        cause = (
            ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED
            if file_ceiling
            else ProcessCancellationCause.WRITABLE_SCAN_UNAVAILABLE
        )
        assert error.code is (
            ErrorCode.LIMIT_EXCEEDED if file_ceiling else ErrorCode.EXECUTION_FAILURE
        )
        assert error.process.cancellation_cause is cause
        resources = error.process.resources
        assert resources is not None
        assert resources.policy_termination is cause
        assert resources.observed_file_limit == (file_limit if file_ceiling else None)
        assert resources.writable_root_growth_bytes == {}
        assert f"writable_root_growth:{root}" in resources.unavailable_metrics


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["baseline", "live-growth", "final-staging"])
@settings(max_examples=3, deadline=None)
@given(size=st.integers(1, 32))
async def test_broker_storage_samples_allow_other_loop_work(stage: str, size: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        staging = root / "staging"
        writable = staging / "writable"
        writable.mkdir(parents=True)
        (writable / "existing").write_bytes(b"a" * size)
        selected = staging if stage == "final-staging" else writable
        target_sample = 1 if stage == "baseline" else 2
        loop = asyncio.get_running_loop()
        sample_started = asyncio.Event()
        other_request_ran = threading.Event()
        progress: list[bool] = []
        scans = 0

        def sample(
            path: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
        ) -> int | TreeScanFailure:
            nonlocal scans
            if path == selected:
                scans += 1
                if scans == target_sample:
                    loop.call_soon_threadsafe(sample_started.set)
                    progress.append(other_request_ran.wait(1.0))
            return bounded_tree_size(path, max_files=max_files, exclude=exclude)

        async def unrelated_request() -> None:
            await sample_started.wait()
            other_request_ran.set()
            (root / "continue").touch()

        patch.setattr("flameox.execution.bounded_tree_size", sample)
        job = request(
            root,
            "-c",
            "import time; from pathlib import Path\n"
            "while not Path('continue').exists(): time.sleep(.005)"
            if stage == "live-growth"
            else "pass",
            resource_policy=ResourcePolicy(
                filesystem_path=root,
                staging_root=staging,
                writable_roots=(writable,),
                maximum_writable_growth_bytes=1024,
                minimum_free_bytes=0,
            ),
        )
        with anyio.fail_after(4):
            outcome, _ = await asyncio.gather(SubprocessBroker().run(job), unrelated_request())
        assert isinstance(outcome.process.termination, ExitedProcessTermination)
        assert outcome.process.termination.exit_code == 0
        assert progress == [True]


@pytest.mark.anyio
@pytest.mark.parametrize("interrupt", ["scope", "task", "deadline"])
@pytest.mark.parametrize("unreadable", [False, True])
async def test_interrupted_baseline_is_joined_before_a_receipt(
    tmp_path: Path, interrupt: str, unreadable: bool
) -> None:
    root = tmp_path.resolve()
    writable = root / "writable"
    writable.mkdir()
    sink = root / "console"
    marker = root / "spawned"
    loop = asyncio.get_running_loop()
    sample_started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    scope = anyio.CancelScope()
    receipts: list[ProcessCancelledError | ProcessExecutionError] = []
    runner: asyncio.Task[None] | None = None
    launches: list[tuple[object, ...]] = []
    create_process = asyncio.create_subprocess_exec

    async def observe_launch(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        launches.append(args)
        return await create_process(*args, **kwargs)

    def sample(
        path: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
    ) -> int | TreeScanFailure:
        if path == writable:
            loop.call_soon_threadsafe(sample_started.set)
            if not release.wait(3):
                raise TimeoutError("test could not cancel the pending sample")
        size = bounded_tree_size(path, max_files=max_files, exclude=exclude)
        if path == writable:
            finished.set()
            if unreadable:
                return TreeScanFailure.UNAVAILABLE
        return size

    job = request(
        root,
        "-c",
        "from pathlib import Path; Path('spawned').touch()",
        timeout_seconds=0.5 if interrupt == "deadline" else None,
        output_directory=sink,
        output_root=root,
        resource_policy=ResourcePolicy(
            filesystem_path=root,
            writable_roots=(writable,),
            maximum_writable_growth_bytes=1024,
            minimum_free_bytes=0,
        ),
    )

    async def execute() -> None:
        nonlocal runner
        runner = asyncio.current_task()
        expected = ProcessExecutionError if interrupt == "deadline" else ProcessCancelledError
        with scope, pytest.raises(expected) as stopped:
            await SubprocessBroker().run(job)
        assert isinstance(stopped.value, (ProcessCancelledError, ProcessExecutionError))
        receipts.append(stopped.value)

    with pytest.MonkeyPatch.context() as patch, anyio.fail_after(7):
        patch.setattr("flameox.execution.bounded_tree_size", sample)
        patch.setattr(asyncio, "create_subprocess_exec", observe_launch)
        async with anyio.create_task_group() as group:
            group.start_soon(execute)
            try:
                await sample_started.wait()
                assert runner is not None
                if interrupt == "scope":
                    scope.cancel()
                elif interrupt == "task":
                    runner.cancel()
                    await anyio.wait_all_tasks_blocked()
                    runner.cancel()
                else:
                    with anyio.fail_after(2):
                        while not runner.cancelling():
                            await anyio.sleep(0.01)
                await anyio.wait_all_tasks_blocked()
                assert not finished.is_set()
                assert not receipts
                assert not sink.exists()
            finally:
                release.set()

    assert finished.is_set()
    assert len(receipts) == 1
    receipt = receipts[0]
    if interrupt == "deadline":
        assert isinstance(receipt, ProcessExecutionError)
        assert receipt.code is ErrorCode.EXECUTION_TIMEOUT
        assert receipt.process.cancellation_cause is ProcessCancellationCause.TIMEOUT
    else:
        assert receipt.process.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
    assert receipt.process.cleanup_complete
    assert isinstance(receipt.process.termination, UnreportedProcessTermination)
    assert not launches
    assert not sink.exists()
    assert not marker.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("file_ceiling", [False, True], ids=["bytes", "files"])
@settings(max_examples=4, deadline=None)
@given(limit=st.integers(1, 8))
async def test_writable_poll_rechecks_persistent_output_after_exit(
    file_ceiling: bool, limit: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        output = root / "output"
        output.mkdir()
        release = root / "release"
        child_readied = asyncio.Event()
        child_exited = threading.Event()
        child: asyncio.subprocess.Process | None = None
        create_process = asyncio.create_subprocess_exec
        scans = 0

        async def observe_process(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            nonlocal child
            child = await create_process(*args, **kwargs)
            child_readied.set()
            return child

        async def acknowledge_exit() -> None:
            await child_readied.wait()
            assert child is not None
            await child.wait()
            child_exited.set()

        def sample(
            path: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
        ) -> int | TreeScanFailure:
            nonlocal scans
            measured = bounded_tree_size(path, max_files=max_files, exclude=exclude)
            if path == output:
                scans += 1
                if scans == 2:
                    release.touch()
                    if not child_exited.wait(5):
                        raise TimeoutError("test child did not exit during the sample")
            return measured

        patch.setattr(asyncio, "create_subprocess_exec", observe_process)
        patch.setattr("flameox.execution.bounded_tree_size", sample)
        job = request(
            root,
            "-c",
            """
import sys
import time
from pathlib import Path

while not Path('release').exists():
    time.sleep(.005)
for index, size in enumerate(sys.argv[1:]):
    (Path('output') / str(index)).write_bytes(b'x' * int(size))
""",
            *map(str, [0] * (limit + 1) if file_ceiling else [limit + 1]),
            resource_policy=ResourcePolicy(
                filesystem_path=root,
                writable_roots=(output,),
                max_observed_files=limit,
                maximum_writable_growth_bytes=limit,
                minimum_free_bytes=0,
            ),
        )

        async def expect_failure() -> None:
            with pytest.raises(ProcessExecutionError) as error:
                await SubprocessBroker().run(job)
            failure = error.value
            assert failure.code is ErrorCode.LIMIT_EXCEEDED
            assert failure.process.termination == ExitedProcessTermination(exit_code=0)
            assert failure.process.cleanup_complete
            resources = failure.process.resources
            assert resources is not None
            if file_ceiling:
                assert resources.policy_termination is (
                    ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED
                )
                assert resources.observed_file_limit == limit
            else:
                assert (
                    resources.policy_termination is ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED
                )
                assert resources.triggering_writable_growth_bytes == limit + 1

        with anyio.fail_after(7):
            await asyncio.gather(expect_failure(), acknowledge_exit())


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires observable POSIX signal handling")
async def test_cancel_signals_the_child_and_joins_pending_storage_sample(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    writable = root / "writable"
    writable.mkdir()
    loop = asyncio.get_running_loop()
    sample_started = asyncio.Event()
    release_sample = threading.Event()
    scans = 0
    receipts: list[ProcessCancelledError] = []
    scope = anyio.CancelScope()

    def sample(
        path: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
    ) -> int | TreeScanFailure:
        nonlocal scans
        if path == writable:
            scans += 1
            if scans == 2:
                loop.call_soon_threadsafe(sample_started.set)
                if not release_sample.wait(8):
                    raise TimeoutError("test did not release the writable sample")
        return bounded_tree_size(path, max_files=max_files, exclude=exclude)

    job = request(
        root,
        "-c",
        """
import os
import signal
import time
from pathlib import Path

def terminate(*_):
    Path('signalled').write_text(str(os.getpid()))
    raise SystemExit(0)

signal.signal(signal.SIGTERM, terminate)
Path('ready').write_text(str(os.getpid()))
time.sleep(30)
""",
        timeout_seconds=None,
        resource_policy=ResourcePolicy(
            filesystem_path=root,
            writable_roots=(writable,),
            maximum_writable_growth_bytes=1024,
            minimum_free_bytes=0,
        ),
    )

    async def execute() -> None:
        with scope, pytest.raises(ProcessCancelledError) as cancelled:
            await SubprocessBroker().run(job)
        receipts.append(cancelled.value)

    with pytest.MonkeyPatch.context() as patch, anyio.fail_after(6):
        patch.setattr("flameox.execution.bounded_tree_size", sample)
        async with anyio.create_task_group() as group:
            group.start_soon(execute)
            try:
                await sample_started.wait()
                pid = await wait_for_pid_file(root / "ready")
                scope.cancel()
                assert await wait_for_pid_file(root / "signalled") == pid
                assert not receipts
            finally:
                release_sample.set()

    assert len(receipts) == 1
    assert receipts[0].process.cleanup_complete
    assert receipts[0].process.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
    assert not process_is_alive(pid)


@pytest.mark.anyio
async def test_resource_policy_terminates_scope_with_structured_storage_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def disk_usage(_path: object) -> SimpleNamespace:
        free = 1 if (tmp_path / "printed").exists() else 100
        return SimpleNamespace(total=100, used=100 - free, free=free)

    def denied(process: psutil.Process) -> Any:
        raise psutil.AccessDenied(process.pid)

    monkeypatch.setattr(psutil.Process, "memory_info", denied)
    monkeypatch.setattr(
        "flameox.execution.shutil.disk_usage",
        disk_usage,
    )
    with pytest.raises(DomainError) as exceeded:
        await SubprocessBroker().run(
            request(
                tmp_path,
                "-c",
                "from pathlib import Path; import time; print('partial', flush=True); "
                "Path('printed').touch(); time.sleep(10)",
                resource_policy=ResourcePolicy(
                    filesystem_path=tmp_path,
                    minimum_free_bytes=2,
                    sampling_interval_ms=25,
                ),
            )
        )

    assert exceeded.value.code is ErrorCode.LIMIT_EXCEEDED
    process = exceeded.value.details["process"]
    assert isinstance(process, dict)
    assert process["cancellation_cause"] == "storage_reserve_exceeded"
    assert process["cleanup_complete"] is True
    assert process["stdout"] == "partial\n"
    assert process["resources"]["policy_termination"] == "storage_reserve_exceeded"
    assert process["resources"]["peak_rss_bytes"] is None
    assert process["resources"]["peak_rss_backend"] is None
    assert "peak_rss_bytes" in process["resources"]["unavailable_metrics"]


@pytest.mark.anyio
async def test_writable_growth_observation_tolerates_disappearing_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    temporary = output / "temporary"
    temporary.write_bytes(b"x")
    original_stat = os.stat
    directory = output.stat()
    observations = 0

    def stat(
        path: Any, *, dir_fd: int | None = None, follow_symlinks: bool = True
    ) -> os.stat_result:
        nonlocal observations
        if not isinstance(path, int):
            name = Path(os.fsdecode(path))
            targets_temporary = (
                name == temporary
                if dir_fd is None
                else name == Path(temporary.name) and os.path.samestat(os.fstat(dir_fd), directory)
            )
            if targets_temporary:
                observations += 1
                if observations == 4:
                    temporary.unlink()
        return original_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", stat)
    result = await SubprocessBroker().run(
        request(
            tmp_path,
            "-c",
            "import time; time.sleep(.3)",
            resource_policy=ResourcePolicy(
                filesystem_path=tmp_path,
                writable_roots=(output,),
                minimum_free_bytes=0,
                maximum_writable_growth_bytes=100,
                sampling_interval_ms=25,
            ),
        )
    )
    assert observations == 4
    assert isinstance(result.process.termination, ExitedProcessTermination)
    assert result.process.termination.exit_code == 0
    assert not temporary.exists()


@pytest.mark.parametrize("layout", ["nested", "disjoint", "same"])
def test_budget_counts_only_owned_regular_files(tmp_path: Path, layout: str) -> None:
    staging = tmp_path / "stage"
    staging.mkdir()
    output = {"nested": staging / "output", "disjoint": tmp_path / "output", "same": staging}[
        layout
    ]
    output.mkdir(exist_ok=True)
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"x" * 200)
    code = (
        "from pathlib import Path; import sys; stage, output, unrelated = map(Path, sys.argv[1:]); "
        "(stage / 'work').write_bytes(b's' * 41); (output / 'log').write_bytes(b'o' * 27); "
        "(output / 'link').symlink_to(unrelated)"
    )
    expected = 68 if layout == "same" else 27
    receipt = SubprocessBroker().run_sync(
        request(
            tmp_path,
            "-c",
            code,
            str(staging),
            str(output),
            str(unrelated),
            resource_policy=ResourcePolicy(
                filesystem_path=tmp_path,
                writable_roots=(output,),
                staging_root=staging,
                minimum_free_bytes=0,
                maximum_writable_growth_bytes=expected,
                sampling_interval_ms=25,
            ),
        )
    )
    summary = receipt.process.resources
    assert summary is not None
    assert summary.writable_root_growth_bytes == {str(output): expected}
    assert summary.staging_growth_bytes == (0 if layout == "same" else 41)


_REPARENTED_GROUP_PROGRAM = """
import os, signal, sys, time
from pathlib import Path

exec(sys.argv[1])
Path('ready').touch()
while not Path('launch').exists():
    time.sleep(.005)

parent = os.fork()
if parent == 0:
    previous_parent = os.getpid()
    child = os.fork()
    if child == 0:
        with open(os.devnull, 'wb') as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        while os.getppid() == previous_parent:
            time.sleep(.005)
        Path('reparented.pid').write_text(str(os.getpid()))
        exec(sys.argv[2])
        time.sleep(20)
        os._exit(0)
    os._exit(0)
os.waitpid(parent, 0)
if len(sys.argv) > 3:
    exec(sys.argv[3])
time.sleep(20)
"""


def _settle_group_fixture(pid_path: Path) -> None:
    if pid_path.exists() and process_is_alive(child := int(pid_path.read_text())):
        with suppress(psutil.NoSuchProcess):
            process = psutil.Process(child)
            if _REPARENTED_GROUP_PROGRAM in process.cmdline():
                process.kill()


async def _release_group_fixture(root: Path) -> None:
    while not (root / "ready").exists():
        await anyio.sleep(0.005)
    # The initial broker sample runs before the process opens this gate.
    await anyio.sleep(0.1)
    (root / "launch").touch()
    await wait_for_pid_file(root / "reparented.pid")


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX process groups and reparenting")
@settings(max_examples=4, deadline=None)
@given(exit_code=st.integers(0, 15))
async def test_cancellation_settles_a_reparented_group_member(exit_code: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        pid_path = root / "reparented.pid"
        execution = request(
            root,
            "-c",
            _REPARENTED_GROUP_PROGRAM,
            f"signal.signal(signal.SIGTERM, lambda *_: sys.exit({exit_code}))",
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
            timeout_seconds=None,
            resource_policy=ResourcePolicy(
                filesystem_path=root, minimum_free_bytes=0, sampling_interval_ms=10_000
            ),
        )
        try:
            with anyio.fail_after(8), anyio.CancelScope() as scope:

                async def request_cancellation() -> None:
                    await _release_group_fixture(root)
                    scope.cancel()

                async with anyio.create_task_group() as group:
                    group.start_soon(request_cancellation)
                    with pytest.raises(ProcessCancelledError) as cancelled:
                        await SubprocessBroker().run(execution)
            child = int(pid_path.read_text())
            assert cancelled.value.process.termination == ExitedProcessTermination(
                exit_code=exit_code
            )
            assert cancelled.value.process.cleanup_complete
            assert not process_is_alive(child)
        finally:
            _settle_group_fixture(pid_path)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX group signals")
@pytest.mark.parametrize("by_file_count", [False, True], ids=["bytes", "files"])
@pytest.mark.parametrize("cancel_final", [False, True], ids=["enforce", "cancel-final"])
@settings(max_examples=4, deadline=None)
@given(limit=st.integers(1, 8))
async def test_writable_ceiling_applies_to_output_written_during_group_cleanup(
    by_file_count: bool, cancel_final: bool, limit: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        writable = root / "output"
        writable.mkdir()
        staging = root / "stage"
        staging.mkdir()
        loop = asyncio.get_running_loop()
        live_sample_started = asyncio.Event()
        final_sample_started = asyncio.Event()
        release_final = threading.Event()
        scope = anyio.CancelScope()
        samples = 0
        staging_samples = 0
        group_id: int | None = None
        killpg = os.killpg
        sizes = [0] * (limit + 1) if by_file_count else [limit + 1]
        write_late_output = f"""
while not Path('settling').exists():
    time.sleep(.005)
for index, size in enumerate({sizes!r}):
    (Path('output') / str(index)).write_bytes(b'x' * size)
Path('written').touch()
"""
        exit_root = """
while not Path('reparented.pid').exists():
    time.sleep(.005)
print('finished root', flush=True)
sys.exit(7)
"""

        def sample(
            path: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
        ) -> int | TreeScanFailure:
            nonlocal samples, staging_samples
            if path == writable:
                samples += 1
                if samples == 2:
                    loop.call_soon_threadsafe(live_sample_started.set)
            if cancel_final and path == staging:
                staging_samples += 1
                if staging_samples == 2:
                    loop.call_soon_threadsafe(final_sample_started.set)
                    if not release_final.wait(4):
                        raise TimeoutError("test final sample was not released")
            return bounded_tree_size(path, max_files=max_files, exclude=exclude)

        def defer_group_signal(pid: int, sig: int) -> None:
            if pid == group_id:
                if sig == signal.SIGKILL and not (root / "written").exists():
                    return
                if sig == 0:
                    if (root / "written").exists():
                        killpg(pid, signal.SIGKILL)
                    else:
                        (root / "settling").touch()
            killpg(pid, sig)

        async def observe_root(pid: int) -> None:
            nonlocal group_id
            group_id = pid

        async def release_group_fixture() -> None:
            await live_sample_started.wait()
            (root / "launch").touch()

        async def interrupt_final_sample() -> None:
            await final_sample_started.wait()
            try:
                scope.cancel()
                await anyio.wait_all_tasks_blocked()
            finally:
                release_final.set()

        patch.setattr("flameox.execution.bounded_tree_size", sample)
        patch.setattr(os, "killpg", defer_group_signal)
        work = request(
            root,
            "-c",
            _REPARENTED_GROUP_PROGRAM,
            "",
            write_late_output,
            exit_root,
            output_directory=root / "console",
            output_root=root,
            resource_policy=ResourcePolicy(
                filesystem_path=root,
                staging_root=staging,
                writable_roots=(writable,),
                minimum_free_bytes=0,
                max_observed_files=limit,
                maximum_writable_growth_bytes=limit,
                sampling_interval_ms=10_000,
            ),
        )
        try:
            failure: ProcessExecutionError | ProcessCancelledError | None = None
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(release_group_fixture)
                tasks.start_soon(interrupt_final_sample)
                with scope:
                    try:
                        await SubprocessBroker().run(work, on_started=observe_root)
                    except (ProcessExecutionError, ProcessCancelledError) as rejected:
                        failure = rejected
                    finally:
                        tasks.cancel_scope.cancel()
            assert (root / "written").exists()
            assert not process_is_alive(int((root / "reparented.pid").read_text()))
            assert failure is not None
            if cancel_final:
                assert isinstance(failure, ProcessCancelledError)
                assert (
                    failure.process.cancellation_cause is ProcessCancellationCause.CALLER_CANCELLED
                )
            else:
                assert isinstance(failure, ProcessExecutionError)
                assert failure.code is ErrorCode.LIMIT_EXCEEDED
            assert failure.process.cleanup_complete
            assert failure.process.termination == ExitedProcessTermination(exit_code=7)
            assert failure.stdout == b"finished root\n"
            assert failure.output_sink is not None
            assert failure.output_sink.stdout_complete and failure.output_sink.stderr_complete
            assert failure.process.resources is not None
            if by_file_count:
                assert failure.process.resources.observed_file_limit == limit
                assert failure.process.resources.policy_termination is (
                    ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED
                )
            else:
                assert failure.process.resources.triggering_writable_growth_bytes == limit + 1
                assert failure.process.resources.policy_termination is (
                    ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED
                )
        finally:
            _settle_group_fixture(root / "reparented.pid")


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX group signals")
@pytest.mark.parametrize(
    "settlement", ["delayed", "visible", "hidden", "unreadable", "unreadable-then-settled"]
)
async def test_group_cleanup_preserves_receipt_while_signal_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settlement: str
) -> None:
    pid_path = tmp_path / "reparented.pid"
    exit_after_reparent = """
while not Path('reparented.pid').exists():
    time.sleep(.005)
print('captured output', flush=True)
sys.exit(7)
"""
    execution = request(
        tmp_path,
        "-c",
        _REPARENTED_GROUP_PROGRAM,
        "",
        "",
        exit_after_reparent,
        resource_policy=ResourcePolicy(
            filesystem_path=tmp_path, minimum_free_bytes=0, sampling_interval_ms=10_000
        ),
    )
    group_id: int | None = None
    probes = 0
    eventually_settles = settlement in {"delayed", "unreadable-then-settled"}
    killpg = os.killpg
    getpgid = os.getpgid
    pids = psutil.pids

    def visible_pids() -> list[int]:
        visible = pids()
        if settlement == "hidden" and pid_path.exists():
            owner = pid_path.read_text().strip()
            if owner:
                return [pid for pid in visible if pid != int(owner)]
        return visible

    def group_id_of(pid: int) -> int:
        enumeration_unavailable = settlement.startswith("unreadable") and (
            not eventually_settles or probes < 3
        )
        if enumeration_unavailable and pid_path.exists():
            owner = pid_path.read_text().strip()
            if owner and pid == int(owner):
                raise PermissionError("test cannot inspect the reparented member")
        return getpgid(pid)

    async def observe_root(pid: int) -> None:
        nonlocal group_id
        group_id = pid

    def defer_group_signal(pid: int, sig: int) -> None:
        nonlocal probes
        if pid == group_id:
            if sig == signal.SIGKILL:
                return
            if sig == 0:
                probes += 1
                if eventually_settles and probes == 3:
                    killpg(pid, signal.SIGKILL)
        killpg(pid, sig)

    monkeypatch.setattr(os, "killpg", defer_group_signal)
    monkeypatch.setattr(os, "getpgid", group_id_of)
    monkeypatch.setattr(psutil, "pids", visible_pids)
    try:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(_release_group_fixture, tmp_path)
            if eventually_settles:
                outcome = await SubprocessBroker().run(execution, on_started=observe_root)
                assert outcome.process.cleanup_complete is True
                assert outcome.process.termination == ExitedProcessTermination(exit_code=7)
                assert outcome.stdout == b"captured output\n"
                assert not process_is_alive(int(pid_path.read_text()))
            else:
                with pytest.raises(ProcessExecutionError) as failure:
                    outcome = await SubprocessBroker().run(execution, on_started=observe_root)
                    assert not outcome.process.cleanup_complete
                error = failure.value
                assert error.code is ErrorCode.EXECUTION_FAILURE
                assert error.process.cleanup_complete is False
                assert error.process.termination == ExitedProcessTermination(exit_code=7)
                assert error.stdout == b"captured output\n"
                assert process_is_alive(int(pid_path.read_text()))
            assert probes >= 3
    finally:
        _settle_group_fixture(pid_path)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX process groups and reparenting")
@pytest.mark.parametrize("within_budget", [False, True], ids=["over-budget", "within-budget"])
@settings(max_examples=4, deadline=None)
@example(mebibytes=112)
@given(mebibytes=st.integers(112, 144))
def test_memory_budget_counts_reparented_group_members(mebibytes: int, within_budget: bool) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        (root / "launch").touch()
        pid_path = root / "reparented.pid"
        budget = (240 if within_budget else 80) * 1024**2
        allocate = f"""
retained = bytearray({mebibytes} * 1024**2)
for index in range(0, len(retained), 4096):
    retained[index] = 1
Path('allocated').touch()
"""
        exit_after_sample = """
while not Path('allocated').exists():
    time.sleep(.005)
time.sleep(.15)
sys.exit(0)
"""
        execution = request(
            root,
            "-c",
            _REPARENTED_GROUP_PROGRAM,
            "",
            allocate,
            exit_after_sample,
            timeout_seconds=4,
            resource_policy=ResourcePolicy(
                filesystem_path=root,
                minimum_free_bytes=0,
                sampling_interval_ms=25,
                maximum_rss_bytes=budget,
            ),
        )
        try:
            if within_budget:
                process = SubprocessBroker().run_sync(execution).process
                assert process.termination == ExitedProcessTermination(exit_code=0)
            else:
                with pytest.raises(ProcessExecutionError) as stopped:
                    SubprocessBroker().run_sync(execution)
                assert stopped.value.code is ErrorCode.LIMIT_EXCEEDED
                process = stopped.value.process
                assert process.cancellation_cause is ProcessCancellationCause.MEMORY_LIMIT_EXCEEDED
            assert process.resources is not None
            peak = process.resources.peak_rss_bytes
            assert peak is not None
            if within_budget:
                assert mebibytes * 1024**2 <= peak <= budget
            else:
                assert peak > budget
            assert process.cleanup_complete
            assert not process_is_alive(int(pid_path.read_text()))
        finally:
            _settle_group_fixture(pid_path)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires separate process groups")
@pytest.mark.parametrize("identity", ["matching", "reused", "unknown", "denied", "group-denied"])
async def test_rss_and_cleanup_reacquire_only_verified_retained_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: str
) -> None:
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as candidate:
        try:
            born = psutil.Process(candidate.pid).create_time()
            retained_birth = {
                "matching": born,
                "reused": born - 1,
                "unknown": None,
                "denied": born,
                "group-denied": None,
            }[identity]
            retained = ProcessObservation(
                pid=candidate.pid,
                create_time=retained_birth,
                discovery_source=ProcessDiscoverySource.ANCESTRY,
                snapshot_phase=ProcessSnapshotPhase.RUNNING,
            )
            broker = SubprocessBroker()
            snapshot = broker._snapshot_processes
            memory_info = psutil.Process.memory_info
            create_time = psutil.Process.create_time
            getpgid = os.getpgid
            event_loop = threading.get_ident()
            root_reads = 0
            retained_lookups = 0
            release = tmp_path / "sampled"
            resident = 256 * 1024**2

            def record_prior_member(*args: Any, **kwargs: Any) -> tuple[ProcessObservation, ...]:
                observations = snapshot(*args, **kwargs)
                if args[1] is ProcessSnapshotPhase.RUNNING and identity != "group-denied":
                    return (*observations, retained)
                return observations

            def read_rss(process: psutil.Process) -> Any:
                nonlocal root_reads
                if process.pid == candidate.pid:
                    return SimpleNamespace(rss=resident)
                if threading.get_ident() != event_loop:
                    root_reads += 1
                    if root_reads >= 4:
                        release.touch()
                return memory_info(process)

            def read_birth(process: psutil.Process) -> float:
                nonlocal retained_lookups
                if process.pid == candidate.pid:
                    if threading.get_ident() != event_loop:
                        retained_lookups += 1
                    if identity == "denied":
                        raise psutil.AccessDenied(process.pid)
                return create_time(process)

            def read_group(pid: int) -> int:
                if pid == candidate.pid and identity == "group-denied":
                    raise PermissionError("Process group access denied")
                return getpgid(pid)

            monkeypatch.setattr(broker, "_snapshot_processes", record_prior_member)
            monkeypatch.setattr(os, "getpgid", read_group)
            monkeypatch.setattr(psutil.Process, "memory_info", read_rss)
            monkeypatch.setattr(psutil.Process, "create_time", read_birth)
            try:
                outcome = await broker.run(
                    request(
                        tmp_path,
                        "-c",
                        "import time; from pathlib import Path\n"
                        "while not Path('sampled').exists(): time.sleep(.01)",
                        resource_policy=ResourcePolicy(
                            filesystem_path=tmp_path, minimum_free_bytes=0, sampling_interval_ms=25
                        ),
                    )
                )
            except ProcessExecutionError as failure:
                assert identity == "denied"
                assert failure.code is ErrorCode.EXECUTION_FAILURE
                process = failure.process
                observations = failure.process_observations
            else:
                assert identity != "denied"
                process = outcome.process
                observations = outcome.process_observations
            finally:
                monkeypatch.undo()
            resources = process.resources
            assert resources is not None
            assert resources.peak_rss_bytes is not None
            assert (resources.peak_rss_bytes >= resident) == (identity == "matching")
            assert ("peak_rss_bytes" in resources.unavailable_metrics) == (
                identity in {"denied", "group-denied"}
            )
            _check_retained_observation(observations, retained, identity)
            if identity == "reused":
                assert 1 <= retained_lookups <= 2
            elif identity == "unknown":
                assert retained_lookups == 0
            assert process_is_alive(candidate.pid) == (identity != "matching")
            assert process.cleanup_complete == (identity != "denied")
        finally:
            if candidate.poll() is None:
                candidate.kill()


def _check_retained_observation(
    observations: tuple[ProcessObservation, ...], retained: ProcessObservation, identity: str
) -> None:
    if identity not in {"unknown", "denied", "reused"}:
        return
    (receipt,) = [
        item
        for item in observations
        if item.pid == retained.pid
        and item.discovery_source == ProcessDiscoverySource.PREVIOUSLY_OBSERVED
    ]
    assert receipt.alive_before_cleanup is None
    assert receipt.rss_bytes is None
    assert receipt.name is None
    assert receipt.create_time == retained.create_time
    assert receipt.failures == ("pid_reused" if identity == "reused" else "identity_unavailable",)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX group signals")
@pytest.mark.parametrize("root_signal", ["available", "denied", "identity-changed"])
@settings(max_examples=3, deadline=None)
@given(output_size=st.integers(1_200, 3_000))
async def test_signal_denial_keeps_the_primary_execution_receipt(
    root_signal: str, output_size: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        child: psutil.Process | None = None
        original_killpg, original_kill = os.killpg, os.kill
        create_time = psutil.Process.create_time
        group_signal_attempted = False

        async def started(pid: int) -> None:
            nonlocal child
            child = psutil.Process(pid)

        def signal_group(pid: int, signum: int) -> None:
            nonlocal group_signal_attempted
            if child is not None and pid == child.pid and signum:
                group_signal_attempted = True
                raise PermissionError(errno.EPERM, "test group signal refused")
            original_killpg(pid, signum)

        def signal_process(pid: int, signum: int) -> None:
            if child is not None and pid == child.pid and signum:
                if root_signal == "denied":
                    raise PermissionError(errno.EPERM, "test root signal refused")
                if root_signal == "identity-changed" and signum == signal.SIGKILL:
                    # The actual fixture is still alive. Keep asyncio's transport
                    # from killing it while the synthetic identity is active.
                    raise PermissionError(errno.EPERM, "test transport force signal refused")
            original_kill(pid, signum)

        def read_birth(process: psutil.Process) -> float:
            born = create_time(process)
            if (
                root_signal == "identity-changed"
                and group_signal_attempted
                and child is not None
                and process.pid == child.pid
            ):
                return born + 10
            return born

        patch.setattr(psutil.Process, "create_time", read_birth)
        patch.setattr(os, "killpg", signal_group)
        patch.setattr(os, "kill", signal_process)
        try:
            with pytest.raises(ProcessExecutionError) as failed:
                await SubprocessBroker().run(
                    request(
                        root,
                        "-c",
                        f"import sys, time; print('x' * {output_size}, flush=True); time.sleep(5)",
                        graceful_shutdown_seconds=0.15,
                    ),
                    on_started=started,
                )
            receipt = failed.value
            assert receipt.code is ErrorCode.LIMIT_EXCEEDED
            assert receipt.process.cancellation_cause is ProcessCancellationCause.OUTPUT_LIMIT
            assert receipt.process.observed_output_bytes == output_size + 1
            assert receipt.process.cleanup_complete == (root_signal == "available")
            if root_signal != "available":
                assert isinstance(receipt.process.termination, UnreportedProcessTermination)
            else:
                assert isinstance(receipt.process.termination, SignalledProcessTermination)
        finally:
            patch.undo()
            if child is not None:
                with suppress(psutil.NoSuchProcess):
                    child.kill()
                with anyio.fail_after(2):
                    while process_is_alive(child.pid):
                        await anyio.sleep(0.01)


@pytest.mark.anyio
@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin can return EPERM for zombie groups")
async def test_output_limit_retains_exit_when_group_is_already_zombie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    get_watcher = getattr(asyncio, "get_child_watcher", None)
    if get_watcher is None:
        pytest.skip("The test controls reaping through the Python 3.12 or 3.13 child watcher.")
    watcher = get_watcher()
    register = watcher.add_child_handler
    handlers: list[tuple[int, Callable[..., object], tuple[object, ...]]] = []

    def defer_reaping(pid: int, callback: Callable[..., object], *args: object) -> None:
        handlers.append((pid, callback, args))

    async def observe_unreaped_exit(pid: int) -> None:
        try:
            with anyio.fail_after(2):
                while psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                    await anyio.sleep(0.005)
        finally:
            for handle_pid, callback, args in handlers:
                loop.call_later(0.5, register, handle_pid, callback, *args)

    monkeypatch.setattr(watcher, "add_child_handler", defer_reaping)
    with pytest.raises(ProcessExecutionError) as constrained:
        await SubprocessBroker().run(
            request(tmp_path, "-c", "print('x' * 2000); raise SystemExit(7)"),
            on_started=observe_unreaped_exit,
        )

    error = constrained.value
    assert error.code is ErrorCode.LIMIT_EXCEEDED
    assert error.process.cancellation_cause is ProcessCancellationCause.OUTPUT_LIMIT
    assert error.process.termination == ExitedProcessTermination(exit_code=7)
    assert error.process.cleanup_complete


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="Requires an escaping POSIX descendant")
@pytest.mark.parametrize("identity_denied", [False, True], ids=["observed", "identity-denied"])
@pytest.mark.parametrize("exit_code", [0, 125])
async def test_cleanup_requires_identity_of_a_descendant_observed_by_an_in_flight_sample(
    identity_denied: bool, exit_code: int
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory).resolve()
        child_pid_path = tmp_path / "sample-candidate.pid"
        resume_sample = threading.Event()
        owner_thread = threading.get_ident()
        group_id: int | None = None
        memory_info = psutil.Process.memory_info
        create_time = psutil.Process.create_time
        killpg = os.killpg
        program = f"""
import os, sys, time
from pathlib import Path
while not Path("start-fork").exists():
    time.sleep(.005)
if os.fork() == 0:
    Path('sample-candidate.pid').write_text(str(os.getpid()))
    while not Path('leave-group').exists():
        time.sleep(.005)
    os.setsid()
    with open(os.devnull, 'wb') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    Path('has-left-group').touch()
    time.sleep(20)
    os._exit(0)
while not Path('has-left-group').exists():
    time.sleep(.005)
sys.exit({exit_code})
"""

        async def observe_root(pid: int) -> None:
            nonlocal group_id
            group_id = pid

        def pending_rss(process: psutil.Process) -> Any:
            # Fork after the launch snapshot. Hold the very first sample that sees the child.
            if process.pid == group_id:
                (tmp_path / "start-fork").touch()
            elif process.ppid() == group_id:
                (tmp_path / "leave-group").touch()
                assert resume_sample.wait(3)
            return memory_info(process)

        def resume_on_group_cleanup(pid: int, signum: int) -> None:
            if pid == group_id and signum == signal.SIGKILL:
                resume_sample.set()
            killpg(pid, signum)

        def observe_identity(process: psutil.Process) -> float:
            if (
                identity_denied
                and threading.get_ident() == owner_thread
                and resume_sample.is_set()
                and child_pid_path.exists()
                and process.pid == int(child_pid_path.read_text())
            ):
                raise psutil.AccessDenied(process.pid)
            return create_time(process)

        try:
            with pytest.MonkeyPatch.context() as probes:
                probes.setattr(psutil.Process, "create_time", observe_identity)
                probes.setattr(psutil.Process, "memory_info", pending_rss)
                probes.setattr(os, "killpg", resume_on_group_cleanup)
                failure_code = None
                try:
                    outcome = await SubprocessBroker().run(
                        request(
                            tmp_path,
                            "-c",
                            program,
                            resource_policy=ResourcePolicy(
                                filesystem_path=tmp_path,
                                minimum_free_bytes=0,
                                sampling_interval_ms=25,
                            ),
                        ),
                        on_started=observe_root,
                    )
                    receipt = outcome.process
                except ProcessExecutionError as failure:
                    receipt = failure.process
                    failure_code = failure.code
            assert failure_code is (ErrorCode.EXECUTION_FAILURE if identity_denied else None)
            assert receipt.cleanup_complete is not identity_denied
            assert receipt.termination == ExitedProcessTermination(exit_code=exit_code)
            assert process_is_alive(int(child_pid_path.read_text())) is identity_denied
        finally:
            resume_sample.set()
            if child_pid_path.exists() and (pid := child_pid_path.read_text().strip()):
                with suppress(psutil.NoSuchProcess):
                    child = psutil.Process(int(pid))
                    if program in child.cmdline():
                        child.kill()


@pytest.mark.parametrize("phase", [ProcessSnapshotPhase.RUNNING, ProcessSnapshotPhase.PRE_CLEANUP])
@pytest.mark.parametrize("reason", ["expired", "unavailable", "partial"])
def test_snapshot_reports_missing_process_evidence(
    phase: ProcessSnapshotPhase, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = SubprocessBroker()
    pid = os.getpid()
    deadline = 0.0 if reason == "expired" else None
    if reason == "unavailable":

        def unavailable(pid: int) -> None:
            raise psutil.NoSuchProcess(pid)

        monkeypatch.setattr(psutil, "Process", unavailable)
    elif reason == "partial":

        def denied(process: psutil.Process, recursive: bool = False) -> None:
            raise psutil.AccessDenied(process.pid)

        monkeypatch.setattr(psutil.Process, "children", denied)

    (row,) = broker._snapshot_processes(pid, phase, True, None, None, deadline=deadline)
    assert row.pid == pid
    assert row.snapshot_phase == phase
    if reason == "partial":
        assert row.create_time == psutil.Process(pid).create_time()
        assert "descendant_enumeration_truncated" in row.failures
    else:
        assert row.alive_before_cleanup is None
        assert row.create_time is None
        assert row.rss_bytes is None
        assert row.failures == (
            "process_unavailable" if reason == "unavailable" else "observation_budget_exceeded",
        )


@pytest.mark.parametrize(
    "phase", [ProcessSnapshotPhase.POST_ROOT_EXIT, ProcessSnapshotPhase.POST_CLEANUP]
)
@pytest.mark.parametrize("outcome", ["same", "gone", "denied"])
def test_followup_identity_must_survive_the_sample(
    monkeypatch: pytest.MonkeyPatch, phase: ProcessSnapshotPhase, outcome: str
) -> None:
    owner = psutil.Process()
    born = owner.create_time()
    sampled: psutil.Process | None = None
    original = psutil.Process.is_running

    def read_name(process: psutil.Process) -> str:
        nonlocal sampled
        sampled = process
        return "observed"

    def check_identity(process: psutil.Process) -> bool:
        if process is not sampled:
            return original(process)
        if outcome == "denied":
            raise psutil.AccessDenied(process.pid)
        return outcome == "same"

    monkeypatch.setattr(psutil.Process, "name", read_name)
    monkeypatch.setattr(psutil.Process, "is_running", check_identity)
    (receipt,) = SubprocessBroker()._snapshot_known_processes(
        ((owner.pid, born, ProcessDiscoverySource.ROOT),), phase, False, None, None
    )
    assert sampled is not None
    assert (receipt.pid, receipt.create_time, receipt.snapshot_phase) == (owner.pid, born, phase)
    if outcome == "same":
        assert receipt.name == "observed"
        assert receipt.rss_bytes is not None
    else:
        assert receipt.name is None
        assert receipt.rss_bytes is None
        assert receipt.alive_before_cleanup is None
        assert receipt.failures == ("identity_unavailable",)
