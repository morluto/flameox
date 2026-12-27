from __future__ import annotations

import asyncio
import os
import shutil
import signal
import stat
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from concurrent.futures import CancelledError as FutureCancelledError
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import anyio
import psutil
from pydantic import Field, PrivateAttr, field_validator, model_validator

from flameox.command_binding import ExecutableResolver
from flameox.console_output import (
    AsyncOutputSink,
    ConsoleReceipt,
    ConsoleRetention,
    DiagnosticStreams,
    OutputBudget,
    OutputLimitExceeded,
    OutputSinkFailure,
    finish_console,
    read_bounded,
)
from flameox.console_output import (
    DiagnosticOutput as DiagnosticOutput,
)
from flameox.console_output import (
    OutputSink as OutputSink,
)
from flameox.environment_policy import (
    is_dangerous_environment_name,
    is_safe_control_override,
    is_valid_filesystem_environment_entry,
)
from flameox.executable_models import ResolvedExecutable
from flameox.filesystem import resolve_directory
from flameox.models import ContractModel
from flameox.paths import resolve_allowing_missing
from flameox.process_models import (
    ProcessCancellationCause,
    ProcessResult,
    ResourcePolicyCancellationCause,
    RuntimeResourceSummary,
    process_termination_from_returncode,
)
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.scratch_usage import TreeScanFailure, bounded_tree_size

INSTALLER_ENVIRONMENT_ALLOWLIST = (
    "PATH",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "UV_INDEX_URL",
    "UV_EXTRA_INDEX_URL",
    "UV_INDEX",
    "UV_NATIVE_TLS",
    "UV_OFFLINE",
    "UV_CACHE_DIR",
    "UV_PYTHON_DOWNLOADS",
    "UV_NO_CONFIG",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
)


_PROCESS_SETTLE_SECONDS = 0.25


class ProcessContainment(StrEnum):
    BROKER = "broker"
    PROCESS = "process"
    PROCESS_GROUP = "process_group"


class ProcessDiscoverySource(StrEnum):
    ROOT = "root"
    ANCESTRY = "ancestry"
    PREVIOUSLY_OBSERVED = "previously_observed"
    CONTAINMENT = "containment"


class ProcessSnapshotPhase(StrEnum):
    RUNNING = "running"
    PRE_CLEANUP = "pre_cleanup"
    POST_CLEANUP = "post_cleanup"
    POST_ROOT_EXIT = "post_root_exit"


class ResourcePolicy(ContractModel):
    filesystem_path: Path
    staging_root: Path | None = None
    writable_roots: tuple[Path, ...] = ()
    minimum_free_bytes: int = Field(ge=0)
    maximum_rss_bytes: int | None = Field(default=None, gt=0)
    sampling_interval_ms: int = Field(default=250, ge=25, le=10_000)
    max_observed_files: int = Field(default=10_000, ge=1, le=1_000_000)
    maximum_writable_growth_bytes: int | None = Field(default=None, gt=0)


@dataclass(frozen=True, slots=True)
class _OutputPaths:
    root: Path
    directory: Path


@dataclass(frozen=True, slots=True)
class _OutputRejection:
    reason: str


class ExecutionRequest(ContractModel):
    argv: tuple[str, ...]
    executable_binding: ResolvedExecutable
    cwd: Path
    stdin_bytes: bytes | None = None
    environment_allowlist: tuple[str, ...] = ("PATH",)
    environment_overrides: dict[str, str] = Field(default_factory=dict)
    allowed_working_roots: tuple[Path, ...]
    timeout_seconds: float | None = Field(default=300, gt=0, le=86_400)
    graceful_shutdown_seconds: float = Field(default=5, ge=0, le=60)
    max_output_bytes: int = Field(default=16_777_216, gt=0)
    diagnostic_bytes: int | None = Field(
        default=None,
        ge=0,
        exclude=True,
        description="Internal bounded per-stream diagnostic prefix size.",
    )
    output_directory: Path | None = Field(
        default=None,
        exclude=True,
        description="Internal request-owned directory for exact stdout/stderr prefixes.",
    )
    output_root: Path | None = Field(
        default=None,
        exclude=True,
        description="Internal owner root containing output_directory.",
    )
    resource_policy: ResourcePolicy | None = None
    _output_paths: _OutputPaths | _OutputRejection | None = PrivateAttr(default=None)

    @field_validator("argv")
    @classmethod
    def validate_argv(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("argv must include an executable")
        if not value[0]:
            raise ValueError("argv[0] must identify an executable")
        if any("\x00" in item for item in value):
            raise ValueError("argv entries cannot contain NUL")
        return value

    @model_validator(mode="after")
    def validate_executable_binding(self) -> ExecutionRequest:
        binding = self.executable_binding
        if self.argv[0] not in {
            binding.requested_token,
            str(binding.invocation_path),
            str(binding.canonical_target),
        }:
            raise ValueError("argv[0] must identify the bound executable")
        return self

    @model_validator(mode="after")
    def validate_output_directory(self) -> ExecutionRequest:
        if self.diagnostic_bytes is not None and self.output_directory is not None:
            raise ValueError("diagnostic_bytes cannot be combined with output_directory")
        if self.output_directory is not None:
            try:
                self._output_paths = self._resolve_output_paths()
            except OSError as error:
                self._output_paths = _OutputRejection(str(error))
        return self

    def _resolve_output_paths(self) -> _OutputPaths:
        directory = self.output_directory
        root = self.output_root
        if directory is None or not directory.is_absolute() or "\x00" in str(directory):
            raise ValueError("output_directory must be an absolute path without NUL")
        if root is None or not root.is_absolute() or "\x00" in str(root):
            raise ValueError(
                "output_root must be an absolute path without NUL with output_directory"
            )
        for name, path in (("output_root", root), ("output_directory", directory)):
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(mode):
                raise OSError(f"{name} cannot be a symlink")
            if not stat.S_ISDIR(mode):
                raise OSError(f"{name} must be a directory")
        try:
            paths = _OutputPaths(
                resolve_allowing_missing(root), resolve_allowing_missing(directory)
            )
        except (OSError, RuntimeError) as error:
            raise OSError("Could not resolve the request-owned output paths") from error
        if not paths.directory.is_relative_to(paths.root):
            raise OSError("output_directory must be beneath output_root")
        return paths

    def _output_sink_directory(self) -> Path:
        if isinstance(self._output_paths, _OutputRejection):
            raise OSError(self._output_paths.reason)
        current = self._resolve_output_paths()
        if current != self._output_paths:
            raise ValueError("The output location changed after admission")
        return current.directory


class _ExecutionConsole:
    __slots__ = ()
    console: ConsoleReceipt

    @property
    def output_sink(self) -> OutputSink | None:
        return self.console if isinstance(self.console, OutputSink) else None

    @property
    def diagnostic_output(self) -> DiagnosticOutput | None:
        return self.console if isinstance(self.console, DiagnosticOutput) else None


@dataclass(frozen=True, slots=True)
class ExecutionOutcome(_ExecutionConsole):
    """Settled execution; stdout/stderr are previews when output_sink is present."""

    process: ProcessResult
    stdout: bytes
    stderr: bytes
    resolved_executable: Path
    containment: ProcessContainment
    executable_binding: ResolvedExecutable
    process_observations: tuple[ProcessObservation, ...] = ()
    console: ConsoleReceipt = None


class ProcessObservation(ContractModel):
    """Privacy-bounded process evidence captured around broker cleanup."""

    pid: int = Field(gt=0)
    create_time: float | None = None
    parent_pid: int | None = None
    parent_create_time: float | None = None
    discovery_source: ProcessDiscoverySource
    name: str | None = None
    status: str | None = None
    rss_bytes: int | None = None
    cpu_user_seconds: float | None = None
    cpu_system_seconds: float | None = None
    thread_count: int | None = None
    fd_count: int | None = None
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    snapshot_phase: ProcessSnapshotPhase
    alive_before_cleanup: bool | None = None
    cleanup_action: str | None = None
    cleanup_outcome: str | None = None
    failures: tuple[str, ...] = ()


class ProcessExecutionError(_ExecutionConsole, DomainError):
    """A process failure with typed internal state and a public wire projection."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        process: ProcessResult,
        containment: ProcessContainment,
        process_observations: tuple[ProcessObservation, ...],
        stdout: bytes | None = None,
        stderr: bytes | None = None,
        console: ConsoleReceipt = None,
        retryable: bool = False,
    ) -> None:
        self.process = process
        self.containment = containment
        self.process_observations = process_observations
        self.stdout = stdout
        self.stderr = stderr
        self.console = console
        super().__init__(
            code,
            message,
            details={
                "process": process.model_dump(mode="json"),
                "process_observations": [
                    item.model_dump(mode="json") for item in process_observations
                ],
                **(
                    {"output_sink": console.as_details()} if isinstance(console, OutputSink) else {}
                ),
                **(
                    {"diagnostic_output": console.as_details()}
                    if isinstance(console, DiagnosticOutput)
                    else {}
                ),
            },
            retryable=retryable,
        )


class ProcessCancelledError(_ExecutionConsole, asyncio.CancelledError):
    """Cancellation carrying bounded evidence collected before process cleanup."""

    def __init__(
        self,
        *,
        process: ProcessResult,
        process_observations: tuple[ProcessObservation, ...],
        stdout: bytes,
        stderr: bytes,
        console: ConsoleReceipt = None,
    ) -> None:
        super().__init__("process execution cancelled")
        self.process = process
        self.process_observations = process_observations
        self.stdout = stdout
        self.stderr = stderr
        self.console = console


_RESOURCE_FAILURE_MESSAGES = {
    ProcessCancellationCause.WRITABLE_SCAN_UNAVAILABLE: "Could not measure the writable roots.",
    ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED: "Writable root exceeded its file limit.",
    ProcessCancellationCause.STORAGE_RESERVE_EXCEEDED: "Free space fell below the storage reserve.",
    ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED: "Runtime writable-byte policy was exceeded.",
    ProcessCancellationCause.MEMORY_LIMIT_EXCEEDED: "Process tree exceeded the memory budget.",
}
_WRITABLE_SCAN_FAILURE_CAUSES: dict[TreeScanFailure, ResourcePolicyCancellationCause] = {
    TreeScanFailure.FILE_LIMIT: ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED,
    TreeScanFailure.UNAVAILABLE: ProcessCancellationCause.WRITABLE_SCAN_UNAVAILABLE,
}


class _ResourcePolicyExceeded(Exception):
    def __init__(
        self,
        summary: RuntimeResourceSummary,
        cause: ResourcePolicyCancellationCause,
    ) -> None:
        self.summary = summary
        self.cause = cause

    @property
    def code(self) -> ErrorCode:
        if self.cause is ProcessCancellationCause.WRITABLE_SCAN_UNAVAILABLE:
            return ErrorCode.EXECUTION_FAILURE
        return ErrorCode.LIMIT_EXCEEDED


async def _wait_for_owned_task[Result](pending: asyncio.Task[Result]) -> Result:
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Join a filesystem read before the caller can release its paths.
        with anyio.CancelScope(shield=True):
            while not pending.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait((pending,))
            if not pending.cancelled():
                pending.exception()
        raise


@dataclass(frozen=True, slots=True)
class _ResourceBaseline:
    policy: ResourcePolicy
    writable: dict[Path, int | TreeScanFailure]
    staging: int | TreeScanFailure | None
    enforced: dict[Path, int]

    @classmethod
    async def measure(cls, policy: ResourcePolicy) -> _ResourceBaseline:
        pending = asyncio.create_task(asyncio.to_thread(cls._measure, policy))
        return await _wait_for_owned_task(pending)

    @classmethod
    def _measure(cls, policy: ResourcePolicy) -> _ResourceBaseline:
        writable = {
            root: bounded_tree_size(root, max_files=policy.max_observed_files)
            for root in dict.fromkeys(policy.writable_roots)
        }
        enforced: dict[Path, int] = {}
        if policy.maximum_writable_growth_bytes is not None:
            for root, size in writable.items():
                if any(parent in writable for parent in root.parents):
                    continue
                if isinstance(size, TreeScanFailure):
                    cause = _WRITABLE_SCAN_FAILURE_CAUSES[size]
                    unavailable = {
                        "minimum_free_bytes",
                        "peak_rss_bytes",
                        "writable_root_growth_bytes",
                        *(f"writable_root_growth:{path}" for path in writable),
                    }
                    if policy.staging_root is not None:
                        unavailable.add("staging_growth_bytes")
                    summary = RuntimeResourceSummary(
                        sampling_interval_ms=policy.sampling_interval_ms,
                        policy_termination=cause,
                        observed_file_limit=(
                            policy.max_observed_files
                            if size is TreeScanFailure.FILE_LIMIT
                            else None
                        ),
                        unavailable_metrics=tuple(sorted(unavailable)),
                    )
                    raise _ResourcePolicyExceeded(summary, cause)
                enforced[root] = size
        staging = (
            bounded_tree_size(
                policy.staging_root,
                max_files=policy.max_observed_files,
                exclude=policy.writable_roots,
            )
            if policy.staging_root is not None
            else None
        )
        return cls(policy, writable, staging, enforced)


@dataclass(slots=True)
class _ResourceReadings:
    minimum_free: int | None = None
    peak_rss: int | None = None
    unavailable: set[str] = field(default_factory=set)

    def sample_free_space(self, path: Path) -> int | None:
        try:
            free = shutil.disk_usage(path).free
        except OSError:
            self.unavailable.add("minimum_free_bytes")
            return None
        self.minimum_free = free if self.minimum_free is None else min(self.minimum_free, free)
        return free


@dataclass(frozen=True, slots=True)
class _ProcessMembership:
    members: dict[int, psutil.Process]
    expired: set[int]
    access_denied: bool


class _GroupSignal(StrEnum):
    ABSENT = "absent"
    DELIVERED = "delivered"
    DENIED = "denied"


class _GroupState(StrEnum):
    MEMBER_UNSETTLED = "member_unsettled"
    SETTLED = "settled"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class _RssSample:
    size_bytes: int | None
    access_denied: bool
    identities: dict[int, float]
    expired: set[int]


class _ProcessCleanupIncomplete(Exception):
    """The root exited before cleanup of its descendants could be confirmed."""


class SubprocessBroker:
    _MAX_OBSERVED_PROCESSES = 10_000

    def run_sync(
        self,
        request: ExecutionRequest,
        *,
        on_started: Callable[[int], Awaitable[None]] | None = None,
        on_cleanup: Callable[[bool], Awaitable[None]] | None = None,
    ) -> ExecutionOutcome:
        """Run through the async broker while preserving synchronous adapter APIs."""

        try:
            anyio.from_thread.check_cancelled()
        except RuntimeError:
            # Ordinary synchronous callers have no owning AnyIO request scope.
            pass
        else:
            return self._run_from_anyio_worker(request, on_started, on_cleanup)

        async def execute() -> ExecutionOutcome:
            return await self.run(request, on_started=on_started, on_cleanup=on_cleanup)

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(execute())

        result: list[ExecutionOutcome] = []
        failure: list[BaseException] = []

        def run_in_thread() -> None:
            try:
                result.append(asyncio.run(execute()))
            except BaseException as exc:
                failure.append(exc)

        thread = threading.Thread(target=run_in_thread, name="flameox-subprocess", daemon=True)
        thread.start()
        thread.join()
        if failure:
            raise failure[0]
        if not result:
            raise RuntimeError("subprocess broker did not return an outcome")
        return result[0]

    def _run_from_anyio_worker(
        self,
        request: ExecutionRequest,
        on_started: Callable[[int], Awaitable[None]] | None,
        on_cleanup: Callable[[bool], Awaitable[None]] | None,
    ) -> ExecutionOutcome:
        async def execute() -> ExecutionOutcome | ProcessCancelledError:
            try:
                return await self.run(request, on_started=on_started, on_cleanup=on_cleanup)
            except ProcessCancelledError as error:
                # AnyIO translates asyncio cancellation into a concurrent-futures
                # exception across this boundary. Return the settled receipt so its
                # native output and cleanup evidence survive that translation.
                return error

        try:
            result = anyio.from_thread.run(execute)
        except FutureCancelledError:
            # Cancellation before the broker starts has no process receipt.
            raise asyncio.CancelledError from None
        if isinstance(result, ProcessCancelledError):
            raise result
        return result

    async def run(  # noqa: C901
        self,
        request: ExecutionRequest,
        *,
        on_started: Callable[[int], Awaitable[None]] | None = None,
        on_cleanup: Callable[[bool], Awaitable[None]] | None = None,
    ) -> ExecutionOutcome:
        cwd = self._resolve_cwd(request.cwd, request.allowed_working_roots)
        environment = self._build_environment(request)
        binding = self._bound_executable(request)
        executable = binding.invocation_path
        argv = (str(executable), *request.argv[1:])
        started = time.monotonic_ns()
        deadline = (
            None
            if request.timeout_seconds is None
            else asyncio.get_running_loop().time() + request.timeout_seconds
        )
        process_observations: list[ProcessObservation] = []
        baseline: _ResourceBaseline | None = None
        retention: ConsoleRetention = None
        start_new_session = os.name == "posix"
        acquisition_timeout = asyncio.timeout_at(deadline)
        try:
            async with acquisition_timeout:
                if request.resource_policy is not None:
                    await anyio.lowlevel.checkpoint_if_cancelled()
                    baseline = await _ResourceBaseline.measure(request.resource_policy)
                    await anyio.lowlevel.checkpoint_if_cancelled()
                if request.output_directory is not None:
                    try:
                        retention = AsyncOutputSink(request._output_sink_directory())
                    except (OSError, ValueError) as error:
                        raise ProcessExecutionError(
                            ErrorCode.EXECUTION_FAILURE,
                            "Could not open the request-owned output sink.",
                            process=ProcessResult(
                                wall_time_ns=time.monotonic_ns() - started,
                                cancellation_cause=ProcessCancellationCause.IO_FAILURE,
                                cleanup_complete=True,
                            ),
                            containment=ProcessContainment.BROKER,
                            process_observations=(),
                        ) from error
                elif request.diagnostic_bytes is not None:
                    retention = DiagnosticStreams(request.diagnostic_bytes)
                await anyio.lowlevel.checkpoint_if_cancelled()
                # Acquire the handle before request-scope cancellation can unwind.
                # asyncio's transport startup cleanup is not level-cancellation safe.
                # The broker deadline still bounds this acquisition.
                with anyio.CancelScope(shield=True):
                    process = await asyncio.create_subprocess_exec(
                        *argv,
                        cwd=cwd,
                        env=environment,
                        stdin=(
                            asyncio.subprocess.PIPE
                            if request.stdin_bytes is not None
                            else asyncio.subprocess.DEVNULL
                        ),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        start_new_session=start_new_session,
                    )
        except _ResourcePolicyExceeded as error:
            raise ProcessExecutionError(
                error.code,
                _RESOURCE_FAILURE_MESSAGES[error.cause],
                process=ProcessResult(
                    wall_time_ns=time.monotonic_ns() - started,
                    cancellation_cause=error.cause,
                    cleanup_complete=True,
                    resources=error.summary,
                ),
                containment=ProcessContainment.BROKER,
                process_observations=(),
            ) from error
        except BaseException as exc:
            if retention is not None:
                retention.mark_incomplete()
            console = await finish_console(retention)
            if not isinstance(exc, (asyncio.CancelledError, OSError)):
                raise
            if on_cleanup is not None:
                with anyio.CancelScope(shield=True):
                    await on_cleanup(True)
            if isinstance(exc, asyncio.CancelledError):
                cause = ProcessCancellationCause.CALLER_CANCELLED
            elif acquisition_timeout.expired():
                cause = ProcessCancellationCause.TIMEOUT
            else:
                cause = ProcessCancellationCause.PROCESS_ERROR
            # Acquisition returned no child handle or wait status.
            startup_result = ProcessResult(
                wall_time_ns=time.monotonic_ns() - started,
                cancellation_cause=cause,
                cleanup_complete=True,
            )
            if isinstance(exc, asyncio.CancelledError):
                raise ProcessCancelledError(
                    process=startup_result,
                    process_observations=(),
                    stdout=b"",
                    stderr=b"",
                    console=console,
                ) from None
            timed_out = cause is ProcessCancellationCause.TIMEOUT
            raise ProcessExecutionError(
                ErrorCode.EXECUTION_TIMEOUT if timed_out else ErrorCode.EXECUTION_FAILURE,
                f"Process exceeded {request.timeout_seconds} seconds."
                if timed_out
                else "The operating system could not start the requested process.",
                process=startup_result,
                containment=ProcessContainment.BROKER,
                process_observations=(),
                console=console,
                retryable=timed_out,
            ) from exc
        assert process.stdout is not None
        assert process.stderr is not None
        containment = (
            ProcessContainment.PROCESS_GROUP if start_new_session else ProcessContainment.PROCESS
        )

        root_identity: psutil.Process | None = None
        if start_new_session and process.returncode is None:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                candidate = psutil.Process(process.pid)
                candidate.create_time()
                if candidate.ppid() == os.getpid():
                    root_identity = candidate

        output_budget = OutputBudget(request.max_output_bytes)
        stdout_buffer = bytearray()
        stderr_buffer = bytearray()
        tracked_descendants: dict[int, float | None] = {}
        stdout_task = asyncio.create_task(
            read_bounded(
                process.stdout,
                output_budget,
                output=stdout_buffer,
                retention=retention,
                stream_name="stdout",
            )
        )
        stderr_task = asyncio.create_task(
            read_bounded(
                process.stderr,
                output_budget,
                output=stderr_buffer,
                retention=retention,
                stream_name="stderr",
            )
        )
        stop_observation = asyncio.Event()
        resource_task = asyncio.create_task(
            self._observe_resources(
                process,
                tracked_descendants,
                stop_observation,
                baseline,
            )
        )

        async def finish_sampling() -> None:
            stop_observation.set()
            await asyncio.shield(asyncio.gather(resource_task, return_exceptions=True))

        final_resource_task: asyncio.Task[RuntimeResourceSummary] | None = None
        execution_settled = False
        stdin_task: asyncio.Task[None] | None = None
        if request.stdin_bytes is not None:
            assert process.stdin is not None
            stdin_task = asyncio.create_task(self._write_stdin(process.stdin, request.stdin_bytes))
        exit_task: asyncio.Task[None] | None = None
        teardown_task: asyncio.Task[bool] | None = None

        def begin_teardown() -> asyncio.Task[bool]:
            nonlocal teardown_task
            if teardown_task is None:
                teardown_task = asyncio.create_task(
                    self._terminate(
                        process,
                        request,
                        tracked_descendants,
                        root_identity=root_identity,
                        finish_sampling=finish_sampling,
                    )
                )
            return teardown_task

        try:
            async with asyncio.timeout_at(deadline):
                if on_started is not None:
                    await on_started(process.pid)
                process_observations.extend(
                    self._snapshot_processes(
                        process.pid,
                        ProcessSnapshotPhase.RUNNING,
                        True,
                        None,
                        None,
                        deadline=deadline,
                    )
                )
                self._track_observed_descendants(
                    process.pid,
                    process_observations,
                    tracked_descendants,
                )
                observed_identities = self._observation_identities(process_observations)

                async def wait_for_exit() -> None:
                    await self._wait_root_exit(process)
                    # Descendants may still hold the pipes open when the root exits.
                    if not await asyncio.shield(begin_teardown()):
                        raise _ProcessCleanupIncomplete

                exit_task = asyncio.create_task(wait_for_exit())
                await asyncio.gather(
                    asyncio.shield(stdout_task),
                    asyncio.shield(stderr_task),
                    asyncio.shield(exit_task),
                    asyncio.shield(resource_task),
                    *([asyncio.shield(stdin_task)] if stdin_task is not None else []),
                )
                stdout = stdout_task.result()
                stderr = stderr_task.result()
                execution_settled = True
                resources = None
                if baseline is not None:
                    readings = resource_task.result()
                    assert readings is not None
                    final_resource_task = asyncio.create_task(
                        asyncio.to_thread(
                            self._resource_summary, baseline, readings, enforce_policy=True
                        )
                    )
                    resources = await _wait_for_owned_task(final_resource_task)
        except BaseException as exc:
            # Cleanup belongs to the broker, including under AnyIO's repeated
            # cancellation. Callers must not need their own task/shield wrappers.
            with anyio.CancelScope(shield=True):
                try:
                    await self._settle_task(exit_task)
                    if execution_settled:
                        cleanup_complete = True
                        if on_cleanup is not None:
                            await asyncio.shield(on_cleanup(True))
                    else:
                        cleanup_complete = await self._terminate_with_observation(
                            process, process_observations, on_cleanup, begin_teardown
                        )
                finally:
                    stop_observation.set()
                    await self._settle_readers(stdout_task, stderr_task)
                    self._close_async_process_transport(process)
                    resources = (
                        exc.summary
                        if isinstance(exc, _ResourcePolicyExceeded)
                        else await self._failure_resource_summary(
                            baseline, resource_task, final_resource_task
                        )
                    )
                    await self._settle_task(stdin_task)
            partial_stdout, partial_stderr = bytes(stdout_buffer), bytes(stderr_buffer)
            # EOF observed during cleanup cannot establish that all writers finished normally.
            if retention is not None and not execution_settled:
                retention.mark_incomplete()
            console = await finish_console(retention)
            retryable = False
            failure_cause: ProcessCancellationCause | None
            if isinstance(exc, TimeoutError):
                failure_cause = ProcessCancellationCause.TIMEOUT
                code = ErrorCode.EXECUTION_TIMEOUT
                message = f"Process exceeded {request.timeout_seconds} seconds."
                retryable = True
            elif isinstance(exc, OutputLimitExceeded):
                failure_cause = ProcessCancellationCause.OUTPUT_LIMIT
                code = ErrorCode.LIMIT_EXCEEDED
                message = f"Process output exceeded {request.max_output_bytes} bytes."
            elif isinstance(exc, _ResourcePolicyExceeded):
                failure_cause = exc.cause
                code = exc.code
                message = _RESOURCE_FAILURE_MESSAGES[failure_cause]
            elif isinstance(exc, OutputSinkFailure):
                failure_cause = ProcessCancellationCause.IO_FAILURE
                code = ErrorCode.EXECUTION_FAILURE
                message = "Process output could not be written to the request-owned sink."
            elif isinstance(exc, _ProcessCleanupIncomplete):
                failure_cause = None
                code = ErrorCode.EXECUTION_FAILURE
                message = "Descendant cleanup could not be confirmed."
            elif isinstance(exc, asyncio.CancelledError):
                failure_cause = ProcessCancellationCause.CALLER_CANCELLED
            else:
                raise
            failure_process = ProcessResult(
                termination=process_termination_from_returncode(process.returncode),
                wall_time_ns=time.monotonic_ns() - started,
                cancellation_cause=failure_cause,
                cleanup_complete=cleanup_complete,
                observed_output_bytes=output_budget.observed_bytes
                if failure_cause is ProcessCancellationCause.OUTPUT_LIMIT
                else None,
                peak_rss_bytes=resources.peak_rss_bytes if resources is not None else None,
                resources=resources,
                stdout=partial_stdout.decode(errors="replace"),
                stderr=partial_stderr.decode(errors="replace"),
            )
            if isinstance(exc, asyncio.CancelledError):
                raise ProcessCancelledError(
                    process=failure_process,
                    process_observations=tuple(process_observations),
                    stdout=partial_stdout,
                    stderr=partial_stderr,
                    console=console,
                ) from None
            raise ProcessExecutionError(
                code,
                message,
                process=failure_process,
                containment=containment,
                process_observations=tuple(process_observations),
                stdout=partial_stdout,
                stderr=partial_stderr,
                console=console,
                retryable=retryable,
            ) from exc

        finished = time.monotonic_ns()
        process_observations.extend(
            self._snapshot_known_processes(
                observed_identities,
                ProcessSnapshotPhase.POST_ROOT_EXIT,
                False,
                None,
                None,
            )
        )
        result = ProcessResult(
            termination=process_termination_from_returncode(process.returncode),
            wall_time_ns=finished - started,
            cleanup_complete=True,
            peak_rss_bytes=resources.peak_rss_bytes if resources is not None else None,
            resources=resources,
        )
        console = await finish_console(retention)
        if isinstance(console, OutputSink) and console.io_error:
            raise ProcessExecutionError(
                ErrorCode.EXECUTION_FAILURE,
                "Process output could not be finalized in the request-owned sink.",
                process=result.validated_copy(
                    update={"cancellation_cause": ProcessCancellationCause.IO_FAILURE}
                ),
                containment=containment,
                process_observations=tuple(process_observations),
                stdout=stdout,
                stderr=stderr,
                console=console,
            )
        return ExecutionOutcome(
            process=result,
            stdout=stdout,
            stderr=stderr,
            resolved_executable=executable,
            executable_binding=binding,
            containment=containment,
            process_observations=tuple(process_observations),
            console=console,
        )

    async def _terminate_with_observation(
        self,
        process: asyncio.subprocess.Process,
        observations: list[ProcessObservation],
        on_cleanup: Callable[[bool], Awaitable[None]] | None,
        begin_teardown: Callable[[], asyncio.Task[bool]],
    ) -> bool:
        observations.extend(
            self._snapshot_processes(
                process.pid,
                ProcessSnapshotPhase.PRE_CLEANUP,
                True,
                "terminate",
                None,
            )
        )
        identities = self._observation_identities(observations)
        cleanup_complete = await asyncio.shield(begin_teardown())
        observations.extend(
            self._snapshot_known_processes(
                identities,
                ProcessSnapshotPhase.POST_CLEANUP,
                False,
                "terminate",
                str(cleanup_complete),
            )
        )
        if on_cleanup is not None:
            await asyncio.shield(on_cleanup(cleanup_complete))
        return cleanup_complete

    def _snapshot_processes(
        self,
        root_pid: int,
        phase: ProcessSnapshotPhase,
        alive_before_cleanup: bool | None,
        cleanup_action: str | None,
        cleanup_outcome: str | None,
        *,
        deadline: float | None = None,
    ) -> tuple[ProcessObservation, ...]:
        started = time.monotonic()
        observation_deadline = min(
            started + 2.0,
            deadline if deadline is not None else started + 2.0,
        )
        processes, truncated = self._enumerate_processes(root_pid, observation_deadline)
        sampled: list[ProcessObservation] = []
        for process, source in processes:
            if time.monotonic() > observation_deadline:
                truncated = True
                break
            sampled.append(
                self._observe_process(
                    process,
                    source,
                    phase,
                    alive_before_cleanup,
                    cleanup_action,
                    cleanup_outcome,
                    deadline=observation_deadline,
                )
            )
        if not sampled:
            failure = "observation_budget_exceeded" if truncated else "process_unavailable"
            return (
                ProcessObservation(
                    pid=root_pid,
                    discovery_source=ProcessDiscoverySource.ROOT,
                    snapshot_phase=phase,
                    cleanup_action=cleanup_action,
                    cleanup_outcome=cleanup_outcome,
                    failures=(failure,),
                ),
            )
        if truncated:
            root = sampled[0]
            sampled[0] = root.validated_copy(
                update={"failures": (*root.failures, "descendant_enumeration_truncated")}
            )
        return tuple(sampled)

    def _enumerate_processes(
        self, root_pid: int, deadline: float
    ) -> tuple[list[tuple[psutil.Process, ProcessDiscoverySource]], bool]:
        processes: list[tuple[psutil.Process, ProcessDiscoverySource]] = []
        pending: deque[tuple[psutil.Process, ProcessDiscoverySource]] = deque()
        truncated = False
        try:
            pending.append((psutil.Process(root_pid), ProcessDiscoverySource.ROOT))
            while pending and len(processes) < self._MAX_OBSERVED_PROCESSES:
                if time.monotonic() > deadline:
                    truncated = True
                    break
                process, source = pending.popleft()
                processes.append((process, source))
                try:
                    children = process.children(recursive=False)
                except psutil.Error:
                    children = []
                    truncated = True
                if time.monotonic() > deadline:
                    truncated = True
                    break
                for child in children:
                    if len(processes) + len(pending) >= self._MAX_OBSERVED_PROCESSES:
                        truncated = True
                        break
                    pending.append((child, ProcessDiscoverySource.ANCESTRY))
            truncated = truncated or bool(pending)
        except psutil.Error:
            return [], False
        return processes, truncated

    def _snapshot_known_processes(
        self,
        identities: tuple[tuple[int, float | None, ProcessDiscoverySource], ...],
        phase: ProcessSnapshotPhase,
        alive_before_cleanup: bool | None,
        cleanup_action: str | None,
        cleanup_outcome: str | None,
    ) -> tuple[ProcessObservation, ...]:
        started = time.monotonic()
        observations: list[ProcessObservation] = []
        for pid, create_time, _source in identities:
            source = ProcessDiscoverySource.PREVIOUSLY_OBSERVED
            expired = time.monotonic() > started + 2.0
            failure = "identity_unavailable"
            if expired:
                failure = "observation_budget_exceeded"
            elif create_time is not None:
                try:
                    process = psutil.Process(pid)
                    if process.create_time() != create_time:
                        failure = "pid_reused"
                    else:
                        observation = self._observe_process(
                            process,
                            source,
                            phase,
                            alive_before_cleanup,
                            cleanup_action,
                            cleanup_outcome,
                            deadline=started + 2.0,
                        )
                        # Attribute the reads only if the same process survived the sample.
                        if observation.create_time == create_time and process.is_running():
                            observations.append(observation)
                            continue
                except psutil.NoSuchProcess:
                    failure = "process_unavailable"
                except (psutil.Error, OSError):
                    failure = "identity_unavailable"
            observations.append(
                ProcessObservation(
                    pid=pid,
                    create_time=create_time,
                    discovery_source=source,
                    snapshot_phase=phase,
                    cleanup_action=cleanup_action,
                    cleanup_outcome=cleanup_outcome,
                    failures=(failure,),
                )
            )
            if expired:
                break
        return tuple(observations)

    @staticmethod
    def _observation_identities(
        observations: list[ProcessObservation],
    ) -> tuple[tuple[int, float | None, ProcessDiscoverySource], ...]:
        return tuple(
            dict.fromkeys(
                (item.pid, item.create_time, item.discovery_source) for item in observations
            )
        )

    @staticmethod
    def _observe_process(
        process: psutil.Process,
        source: ProcessDiscoverySource,
        phase: ProcessSnapshotPhase,
        alive_before_cleanup: bool | None,
        cleanup_action: str | None,
        cleanup_outcome: str | None,
        *,
        deadline: float | None,
    ) -> ProcessObservation:
        failures: list[str] = []

        def read(name: str, default: Any = None) -> Any:
            if deadline is not None and time.monotonic() > deadline:
                failures.append("observation_budget_exceeded")
                return default
            try:
                return getattr(process, name)()
            except (psutil.Error, OSError, PermissionError, AttributeError):
                failures.append(name)
                return default

        create_time = read("create_time")
        parent = read("parent")
        parent_pid = None
        parent_create_time = None
        if parent is not None:
            try:
                parent_pid = parent.pid
                parent_create_time = parent.create_time()
            except psutil.Error:
                failures.append("parent_identity")
        memory = read("memory_info")
        cpu = read("cpu_times")
        fd_count = read("num_fds")
        if fd_count is None:
            fd_count = read("num_handles")
        alive = read("is_running")
        return ProcessObservation(
            pid=process.pid,
            create_time=create_time,
            parent_pid=parent_pid,
            parent_create_time=parent_create_time,
            discovery_source=source,
            name=read("name"),
            status=read("status"),
            rss_bytes=getattr(memory, "rss", None),
            cpu_user_seconds=getattr(cpu, "user", None),
            cpu_system_seconds=getattr(cpu, "system", None),
            thread_count=read("num_threads"),
            fd_count=fd_count,
            snapshot_phase=phase,
            alive_before_cleanup=alive_before_cleanup if alive is not None else None,
            cleanup_action=cleanup_action,
            cleanup_outcome=cleanup_outcome,
            failures=tuple(sorted(set(failures))),
        )

    async def _write_stdin(
        self,
        stream: asyncio.StreamWriter,
        stdin_bytes: bytes,
    ) -> None:
        try:
            stream.write(stdin_bytes)
            await stream.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            stream.close()
            with suppress(Exception):
                await stream.wait_closed()

    async def _observe_resources(
        self,
        process: asyncio.subprocess.Process,
        tracked_descendants: dict[int, float | None],
        stop: asyncio.Event,
        baseline: _ResourceBaseline | None,
    ) -> _ResourceReadings | None:
        if baseline is None:
            while process.returncode is None and not stop.is_set():
                self._remember_descendants(self._descendants(process.pid), tracked_descendants)
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=0.1)
            return None
        policy = baseline.policy
        interval = policy.sampling_interval_ms / 1_000
        readings = _ResourceReadings()
        while process.returncode is None and not stop.is_set():
            free = await asyncio.to_thread(readings.sample_free_space, policy.filesystem_path)
            rss = None
            if process.returncode is None:
                retained = tracked_descendants.copy()
                sample = await asyncio.to_thread(self._sample_rss, process.pid, retained)
                for pid in sample.expired:
                    if tracked_descendants.get(pid) == retained[pid]:
                        tracked_descendants.pop(pid, None)
                tracked_descendants.update(sample.identities)
                rss = sample.size_bytes
                if sample.access_denied:
                    readings.unavailable.add("peak_rss_bytes")
                if rss is not None:
                    readings.peak_rss = (
                        rss if readings.peak_rss is None else max(readings.peak_rss, rss)
                    )
            cause: ResourcePolicyCancellationCause | None = None
            triggering_growth = None
            if free is not None and free < policy.minimum_free_bytes:
                cause = ProcessCancellationCause.STORAGE_RESERVE_EXCEEDED
            elif (
                rss is not None
                and policy.maximum_rss_bytes is not None
                and rss > policy.maximum_rss_bytes
            ):
                cause = ProcessCancellationCause.MEMORY_LIMIT_EXCEEDED
            elif policy.maximum_writable_growth_bytes is not None:
                growth = await asyncio.to_thread(self._writable_growth, baseline)
                if isinstance(growth, TreeScanFailure):
                    readings.unavailable.add("writable_root_growth_bytes")
                    cause = _WRITABLE_SCAN_FAILURE_CAUSES[growth]
                elif growth > policy.maximum_writable_growth_bytes:
                    cause = ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED
                    triggering_growth = growth
            if cause is not None:
                summary = await asyncio.to_thread(
                    self._resource_summary,
                    baseline,
                    readings,
                    termination=cause,
                    triggering_growth=triggering_growth,
                )
                raise _ResourcePolicyExceeded(summary, cause)
            if process.returncode is None and not stop.is_set():
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=interval)
        return readings

    def _sample_rss(self, pid: int, tracked_descendants: Mapping[int, float | None]) -> _RssSample:
        """Observe the process family that the broker owns and can still identify."""
        try:
            root = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return _RssSample(None, False, {}, set())

        current: list[psutil.Process] = []
        access_denied = False
        try:
            current = root.children(recursive=True)
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            access_denied = True

        if os.name == "posix":
            group, group_access_denied = self._group_members(pid)
            current.extend(group)
            access_denied |= group_access_denied
        population = self._tracked_processes(current, tracked_descendants, root_pid=pid)
        access_denied |= population.access_denied
        identities: dict[int, float | None] = {}
        self._remember_descendants(population.members.values(), identities)

        rss: int | None = None
        for observed in (root, *population.members.values()):
            try:
                measured = observed.memory_info().rss
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                access_denied = True
            else:
                rss = (rss or 0) + measured
        return _RssSample(
            rss,
            access_denied,
            {pid: birth for pid, birth in identities.items() if birth is not None},
            population.expired,
        )

    def _writable_growth(
        self,
        baseline: _ResourceBaseline,
        final_sizes: Mapping[Path, int | TreeScanFailure] | None = None,
    ) -> int | TreeScanFailure:
        growth = 0
        for root, initial in baseline.enforced.items():
            current = (
                bounded_tree_size(root, max_files=baseline.policy.max_observed_files)
                if final_sizes is None
                else final_sizes[root]
            )
            if isinstance(current, TreeScanFailure):
                return current
            growth += max(0, current - initial)
        return growth

    def _resource_summary(
        self,
        baseline: _ResourceBaseline,
        readings: _ResourceReadings,
        *,
        enforce_policy: bool = False,
        termination: ResourcePolicyCancellationCause | None = None,
        triggering_growth: int | None = None,
    ) -> RuntimeResourceSummary:
        policy = baseline.policy
        free = readings.sample_free_space(policy.filesystem_path) if termination is None else None
        unavailable = readings.unavailable.copy()
        final_sizes = {
            root: bounded_tree_size(root, max_files=policy.max_observed_files)
            for root in baseline.writable
        }
        if enforce_policy and free is not None and free < policy.minimum_free_bytes:
            termination = ProcessCancellationCause.STORAGE_RESERVE_EXCEEDED
        elif enforce_policy and policy.maximum_writable_growth_bytes is not None:
            measured = self._writable_growth(baseline, final_sizes)
            if isinstance(measured, TreeScanFailure):
                unavailable.add("writable_root_growth_bytes")
                termination = _WRITABLE_SCAN_FAILURE_CAUSES[measured]
            elif measured > policy.maximum_writable_growth_bytes:
                termination = ProcessCancellationCause.WRITABLE_LIMIT_EXCEEDED
                triggering_growth = measured
        growth: dict[str, int] = {}
        for root, initial in baseline.writable.items():
            final = final_sizes[root]
            if not isinstance(initial, int) or not isinstance(final, int):
                unavailable.add(f"writable_root_growth:{root}")
            else:
                growth[str(root)] = max(0, final - initial)
        staging_growth: int | None = None
        if policy.staging_root is not None:
            final_staging = bounded_tree_size(
                policy.staging_root,
                max_files=policy.max_observed_files,
                exclude=policy.writable_roots,
            )
            if not isinstance(baseline.staging, int) or not isinstance(final_staging, int):
                unavailable.add("staging_growth_bytes")
            else:
                staging_growth = max(0, final_staging - baseline.staging)
        if readings.peak_rss is None:
            unavailable.add("peak_rss_bytes")
        if readings.minimum_free is None:
            unavailable.add("minimum_free_bytes")
        summary = RuntimeResourceSummary(
            sampling_interval_ms=policy.sampling_interval_ms,
            minimum_free_bytes=readings.minimum_free,
            staging_growth_bytes=staging_growth,
            writable_root_growth_bytes=growth,
            peak_rss_bytes=readings.peak_rss,
            peak_rss_backend=(
                "psutil_recursive_polling" if readings.peak_rss is not None else None
            ),
            unavailable_metrics=tuple(sorted(unavailable)),
            policy_termination=termination,
            observed_file_limit=policy.max_observed_files
            if termination is ProcessCancellationCause.WRITABLE_FILE_LIMIT_EXCEEDED
            else None,
            triggering_writable_growth_bytes=triggering_growth,
        )
        if enforce_policy and termination is not None:
            raise _ResourcePolicyExceeded(summary, termination)
        return summary

    async def _terminate(
        self,
        process: asyncio.subprocess.Process,
        request: ExecutionRequest,
        tracked_descendants: dict[int, float | None],
        *,
        root_identity: psutil.Process | None,
        finish_sampling: Callable[[], Awaitable[None]],
    ) -> bool:
        descendants = tuple(
            self._tracked_processes(
                self._descendants(process.pid), tracked_descendants, root_pid=process.pid
            ).members.values()
        )
        for descendant in descendants:
            with suppress(psutil.Error):
                descendant.terminate()
        if process.returncode is None:
            if os.name == "posix":
                if self._signal_group(process.pid, signal.SIGTERM) is _GroupSignal.DENIED:
                    self._signal_root(root_identity, signal.SIGTERM)
            else:
                with suppress(ProcessLookupError, PermissionError):
                    process.terminate()
            with suppress(TimeoutError):
                async with asyncio.timeout(request.graceful_shutdown_seconds):
                    await self._wait_root_exit(process)

        # A graceful root exit can leave reparented members in the owned group.
        group_signal = _GroupSignal.ABSENT
        if os.name == "posix":
            group_signal = self._signal_group(process.pid, signal.SIGKILL)
            if group_signal is _GroupSignal.DENIED and process.returncode is None:
                self._signal_root(root_identity, signal.SIGKILL)
        elif process.returncode is None:
            with suppress(ProcessLookupError, PermissionError):
                process.kill()
        with suppress(TimeoutError):
            async with asyncio.timeout(_PROCESS_SETTLE_SECONDS):
                await self._wait_root_exit(process)
        # A sample can discover an escaping child while termination starts.
        # Collect its identity before issuing a complete cleanup receipt.
        await finish_sampling()
        final_population = self._tracked_processes(
            descendants, tracked_descendants, root_pid=process.pid
        )
        descendants_stopped = await self._finish_descendant_cleanup(
            tuple(final_population.members.values())
        )
        group_stopped = group_signal is _GroupSignal.ABSENT or await self._confirm_group_exit(
            process.pid
        )
        return (
            process.returncode is not None
            and descendants_stopped
            and not final_population.access_denied
            and group_stopped
        )

    @staticmethod
    def _signal_root(root: psutil.Process | None, signum: signal.Signals) -> None:
        # The launch-time handle checks identity across PID reuse and leaves
        # reaping to the asyncio child watcher.
        if root is not None:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                root.send_signal(signum)

    @staticmethod
    def _signal_group(group_id: int, signum: signal.Signals) -> _GroupSignal:
        try:
            os.killpg(group_id, signum)
        except ProcessLookupError:
            return _GroupSignal.ABSENT
        except PermissionError:
            # Darwin can report this for an unreaped zombie as well as a denied signal.
            return _GroupSignal.DENIED
        return _GroupSignal.DELIVERED

    @staticmethod
    async def _confirm_group_exit(group_id: int) -> bool:
        # killpg only queues the signal. A surviving PID can still be runnable
        # during cleanup, and zombies can keep a settled group in the process table.
        try:
            async with asyncio.timeout(_PROCESS_SETTLE_SECONDS):
                while (
                    await asyncio.to_thread(SubprocessBroker._group_state, group_id)
                    is not _GroupState.SETTLED
                ):
                    await asyncio.sleep(0.01)
        except TimeoutError:
            return False
        return True

    @staticmethod
    def _group_state(group_id: int) -> _GroupState:
        with suppress(PermissionError):
            try:
                os.killpg(group_id, 0)
            except ProcessLookupError:
                return _GroupState.SETTLED
        group, access_denied = SubprocessBroker._group_members(group_id)
        if any(not SubprocessBroker._process_stopped(member) for member in group):
            return _GroupState.MEMBER_UNSETTLED
        # An existing group with incomplete or empty enumeration has not
        # established that the visible zombies are its entire membership.
        if access_denied or not group:
            return _GroupState.UNAVAILABLE
        return _GroupState.SETTLED

    @staticmethod
    def _group_members(group_id: int) -> tuple[list[psutil.Process], bool]:
        members: list[psutil.Process] = []
        access_denied = False
        for pid in psutil.pids():
            try:
                if os.getpgid(pid) == group_id:
                    members.append(psutil.Process(pid))
            except (ProcessLookupError, psutil.NoSuchProcess):
                continue
            except (PermissionError, psutil.AccessDenied):
                access_denied = True
        return members, access_denied

    @staticmethod
    async def _wait_root_exit(process: asyncio.subprocess.Process) -> None:
        # Process.wait() also waits for pipe transports. A reader that has hit
        # its output limit can leave a paused pipe, even after the root is reaped.
        # Readers are settled and transports closed by run() after termination.
        while process.returncode is None:
            await asyncio.sleep(0.01)

    @staticmethod
    def _descendants(root_pid: int) -> tuple[psutil.Process, ...]:
        try:
            return tuple(psutil.Process(root_pid).children(recursive=True))
        except psutil.Error:
            return ()

    @staticmethod
    def _remember_descendants(
        current: Iterable[psutil.Process],
        tracked_descendants: dict[int, float | None],
    ) -> None:
        for descendant in current:
            try:
                tracked_descendants[descendant.pid] = descendant.create_time()
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                tracked_descendants.setdefault(descendant.pid, None)

    @staticmethod
    def _track_observed_descendants(
        root_pid: int,
        observations: list[ProcessObservation],
        tracked_descendants: dict[int, float | None],
    ) -> None:
        for observation in observations:
            if observation.pid != root_pid:
                tracked_descendants.setdefault(observation.pid, observation.create_time)

    @staticmethod
    def _tracked_processes(
        current: Iterable[psutil.Process],
        tracked_descendants: Mapping[int, float | None],
        *,
        root_pid: int,
    ) -> _ProcessMembership:
        members = {item.pid: item for item in current if item.pid != root_pid}
        expired: set[int] = set()
        access_denied = False
        for pid, expected_create_time in tracked_descendants.items():
            if pid == root_pid or pid in members:
                continue
            if expected_create_time is None:
                expired.add(pid)
                continue
            try:
                candidate = psutil.Process(pid)
                if candidate.create_time() != expected_create_time:
                    expired.add(pid)
                else:
                    members[pid] = candidate
            except psutil.NoSuchProcess:
                expired.add(pid)
            except psutil.AccessDenied:
                access_denied = True
        return _ProcessMembership(members, expired, access_denied)

    @staticmethod
    async def _finish_descendant_cleanup(descendants: tuple[psutil.Process, ...]) -> bool:
        for descendant in descendants:
            with suppress(psutil.Error):
                if descendant.is_running() and descendant.status() != psutil.STATUS_ZOMBIE:
                    descendant.kill()
        if descendants:
            await asyncio.to_thread(psutil.wait_procs, descendants, timeout=_PROCESS_SETTLE_SECONDS)
        return all(SubprocessBroker._process_stopped(item) for item in descendants)

    @staticmethod
    def _process_stopped(process: psutil.Process) -> bool:
        try:
            return not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True
        except psutil.AccessDenied:
            return False

    async def _settle_readers(
        self,
        *tasks: asyncio.Task[bytes],
    ) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _close_async_process_transport(process: asyncio.subprocess.Process) -> None:
        # A cancelled reader can leave an asyncio pipe transport alive after
        # the process has been reaped. Close the owning transport while its
        # event loop is still active, avoiding loop-closed __del__ warnings.
        transport = getattr(process, "_transport", None)
        if transport is not None:
            # asyncio may try to kill a still-running child after closing its pipes.
            with suppress(PermissionError):
                transport.close()

    async def _failure_resource_summary(
        self,
        baseline: _ResourceBaseline | None,
        live: asyncio.Task[_ResourceReadings | None],
        final: asyncio.Task[RuntimeResourceSummary] | None,
    ) -> RuntimeResourceSummary | None:
        (measurement,) = await asyncio.gather(
            final if final is not None else live, return_exceptions=True
        )
        if isinstance(measurement, _ResourcePolicyExceeded):
            return measurement.summary
        if isinstance(measurement, RuntimeResourceSummary):
            return measurement
        if baseline is None or not isinstance(measurement, _ResourceReadings):
            return None
        pending = asyncio.create_task(
            asyncio.to_thread(self._resource_summary, baseline, measurement)
        )
        return await _wait_for_owned_task(pending)

    async def _settle_task(self, task: asyncio.Task[Any] | None) -> None:
        if task is None:
            return
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def _resolve_cwd(self, cwd: Path, allowed_roots: tuple[Path, ...]) -> Path:
        try:
            resolved = resolve_directory(cwd)
            roots = tuple(resolve_directory(root) for root in allowed_roots)
        except (OSError, RuntimeError, ValueError) as error:
            raise DomainError(
                ErrorCode.INVALID_INPUT, "Working directory or allowed root cannot be resolved."
            ) from error
        for root in roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise DomainError(
            ErrorCode.INVALID_INPUT,
            "Working directory is outside the allowed roots.",
        )

    def _build_environment(self, request: ExecutionRequest) -> dict[str, str]:
        environment = {
            name: os.environ[name]
            for name in request.environment_allowlist
            if name in os.environ and not is_dangerous_environment_name(name)
        }
        for name, value in request.environment_overrides.items():
            if is_dangerous_environment_name(name) and not is_safe_control_override(name, value):
                raise DomainError(
                    ErrorCode.INVALID_INPUT,
                    "An environment override name is blocked by policy.",
                )
            if not is_valid_filesystem_environment_entry(name, value):
                raise DomainError(
                    ErrorCode.INVALID_INPUT,
                    "Environment overrides contain invalid data.",
                )
            environment[name] = value
        return environment

    def _bound_executable(
        self,
        request: ExecutionRequest,
    ) -> ResolvedExecutable:
        resolver = ExecutableResolver()
        binding = request.executable_binding
        if request.argv[0] not in {
            binding.requested_token,
            str(binding.invocation_path),
            str(binding.canonical_target),
        }:
            raise DomainError(
                ErrorCode.MISSING_OR_CHANGED_INPUT,
                "Execution argv does not match the bound executable.",
            )
        return resolver.revalidate(binding)
