from __future__ import annotations

import hashlib
import io
import os
import secrets
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, cast

from pydantic import JsonValue, ValidationError

from flameox.atomic import atomic_write_json
from flameox.canonical import sha256_id
from flameox.command_binding import ExecutableResolver
from flameox.executable_models import (
    ExecutableResolutionRequest,
    ExecutableTrustPolicy,
)
from flameox.execution import ExecutionRequest, ResourcePolicy, SubprocessBroker
from flameox.filesystem import BoundedFileSystem
from flameox.process_models import process_exit_code
from flameox.runtime_contracts import RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import NativeSource, copy_verified_file, sha256_file
from flameox.workers.protocol import (
    TYPED_WORKER_RESPONSE,
    WORKER_NATIVE_INPUT,
    WorkerDefinition,
    WorkerExitCode,
    WorkerFailed,
    WorkerOutputFile,
    WorkerRequestEnvelope,
    WorkerSucceeded,
    decode_worker_envelope,
    worker_failure_error_code,
)

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")


@dataclass(frozen=True, slots=True)
class WorkerRuntimeConfig:
    working_directory: Path
    staging_root: Path
    filesystem_path: Path
    child_environment_allowlist: tuple[str, ...] = ("PATH",)
    minimum_free_bytes: int = 64 * 1024 * 1024
    maximum_rss_bytes: int | None = 1024**3
    resource_sampling_interval_ms: int = 250
    max_resource_observed_files: int = 10_000
    max_response_bytes: int = 4 * 1024 * 1024


class IsolatedWorkerHarness:
    """Own the one bounded request/response protocol for isolated native readers."""

    def __init__(
        self,
        runtime: WorkerRuntimeConfig,
        *,
        broker: SubprocessBroker | None = None,
        python: Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.broker = broker or SubprocessBroker()
        python = python or Path(sys.executable)
        self.executable_binding = ExecutableResolver().resolve(
            ExecutableResolutionRequest(
                token=str(python),
                cwd=runtime.working_directory,
                environment={},
                policy=ExecutableTrustPolicy.TRUSTED_HOST_TOOL,
            )
        )

    @contextmanager
    def run_staged_input_session(
        self,
        definition: WorkerDefinition[RequestT, ResponseT],
        request: RequestT,
        source: NativeSource,
        *,
        staged_suffix: Callable[[Path], str] | None = None,
        timeout_seconds: float | None = None,
        maximum_rss_bytes: int | None = None,
        maximum_writable_growth_bytes: int | None = None,
    ) -> Iterator[tuple[ResponseT, Path]]:
        """Keep verified input staging and worker outputs until the consumer finishes."""
        if source.is_directory:
            raise DomainError(ErrorCode.INVALID_INPUT, "The worker requires a native file.")
        with self._job_scope(definition.name) as job_root:
            try:
                if (
                    shutil.disk_usage(job_root).free - source.size_bytes
                    < self.runtime.minimum_free_bytes
                ):
                    raise DomainError(
                        ErrorCode.LIMIT_EXCEEDED, "Insufficient space to stage native input."
                    )
                staged = job_root / WORKER_NATIVE_INPUT
                copy_verified_file(source, staged)
                if staged_suffix is not None:
                    staged = staged.rename(staged.with_suffix(staged_suffix(staged)))
                if os.name == "posix":
                    staged.chmod(0o400)
            except OSError as error:
                raise RuntimeFailure(
                    "IO_FAILURE", "Could not stage the admitted native input."
                ) from error
            response = self._execute_typed(
                definition,
                request,
                job_root,
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_writable_growth_bytes,
            )
            try:
                observed = sha256_file(staged, max_bytes=source.size_bytes)
            except OSError as error:
                raise RuntimeFailure(
                    "IO_FAILURE", "Could not verify the private native input."
                ) from error
            except RuntimeFailure as error:
                raise DomainError(
                    ErrorCode.DECODE_FAILURE, "Reader modified its private native input."
                ) from error
            if observed != (source.sha256, source.size_bytes):
                raise DomainError(
                    ErrorCode.DECODE_FAILURE, "Reader modified its private native input."
                )
            yield response, job_root

    @contextmanager
    def _job_scope(self, name: str) -> Iterator[Path]:
        job_root = self._job_root(name)
        try:
            job_root.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            raise DomainError(
                ErrorCode.IO_FAILURE, f"Could not prepare the {name} worker request."
            ) from error
        try:
            yield job_root
        finally:
            shutil.rmtree(job_root, ignore_errors=True)

    def _execute_typed(
        self,
        definition: WorkerDefinition[RequestT, ResponseT],
        request: RequestT,
        job_root: Path,
        *,
        timeout_seconds: float | None,
        maximum_rss_bytes: int | None,
        maximum_writable_growth_bytes: int | None,
    ) -> ResponseT:
        try:
            request_path, response_path, request_id = self._prepare_request(
                definition, request, job_root
            )
        except OSError as error:
            raise DomainError(
                ErrorCode.IO_FAILURE, f"Could not prepare the {definition.name} worker request."
            ) from error
        outcome = self.broker.run_sync(
            self._execution_request(
                definition.module,
                request_path,
                response_path,
                job_root,
                timeout_seconds=(
                    definition.timeout_seconds if timeout_seconds is None else timeout_seconds
                ),
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_writable_growth_bytes,
            )
        )
        return self._load_typed_response(
            process_exit_code(outcome.process.termination),
            outcome.stderr,
            response_path,
            definition=definition,
            request_id=request_id,
        )

    @contextmanager
    def run_typed_sync_session(
        self,
        definition: WorkerDefinition[RequestT, ResponseT],
        request: RequestT,
        *,
        timeout_seconds: float | None = None,
        maximum_rss_bytes: int | None = None,
        maximum_writable_growth_bytes: int | None = None,
    ) -> Iterator[tuple[ResponseT, Path]]:
        """Run one closed typed protocol and retain staged outputs during consumption."""
        with self._job_scope(definition.name) as job_root:
            response = self._execute_typed(
                definition,
                request,
                job_root,
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_writable_growth_bytes,
            )
            yield response, job_root

    def run_typed_sync(
        self,
        definition: WorkerDefinition[RequestT, ResponseT],
        request: RequestT,
        *,
        timeout_seconds: float | None = None,
        maximum_rss_bytes: int | None = None,
        maximum_writable_growth_bytes: int | None = None,
    ) -> ResponseT:
        with self.run_typed_sync_session(
            definition,
            request,
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_writable_growth_bytes,
        ) as (response, _job_root):
            return response

    @contextmanager
    def open_verified_outputs(
        self, job_root: Path, outputs: Sequence[WorkerOutputFile], *, max_bytes: int
    ) -> Iterator[Mapping[str, io.BytesIO]]:
        """Keep the exact verified bytes available for one bounded consumption scope."""
        if sum(output.byte_length for output in outputs) > max_bytes:
            raise DomainError(ErrorCode.LIMIT_EXCEEDED, "Worker outputs exceed the byte budget.")
        if len({output.role for output in outputs}) != len(outputs):
            raise DomainError(ErrorCode.DECODE_FAILURE, "Worker output roles must be unique.")
        filesystem = BoundedFileSystem((job_root,))
        with ExitStack() as scope:
            snapshots: dict[str, io.BytesIO] = {}
            for output in outputs:
                snapshot = scope.enter_context(io.BytesIO())
                remaining = output.byte_length
                digest = hashlib.sha256()
                try:
                    with filesystem.open_regular(
                        job_root / output.relative_path,
                        max_bytes=output.byte_length,
                        require_single_link=True,
                    ) as descriptor:
                        while remaining and (
                            chunk := os.read(descriptor, min(1024 * 1024, remaining))
                        ):
                            digest.update(chunk)
                            snapshot.write(chunk)
                            remaining -= len(chunk)
                        if remaining or os.read(descriptor, 1):
                            raise DomainError(
                                ErrorCode.MISSING_OR_CHANGED_INPUT,
                                "Worker output size does not match its declaration.",
                            )
                except OSError as error:
                    raise DomainError(
                        ErrorCode.IO_FAILURE, "Could not read a declared worker output."
                    ) from error
                if sha256_id(digest.hexdigest()) != output.sha256:
                    raise DomainError(
                        ErrorCode.MISSING_OR_CHANGED_INPUT,
                        "Worker output digest does not match its declaration.",
                    )
                snapshot.seek(0)
                snapshots[output.role] = snapshot
            yield snapshots

    def _job_root(self, name: str) -> Path:
        return self.runtime.staging_root / "artifact-workers" / f"{name}-{secrets.token_hex(16)}"

    def _prepare_request(
        self,
        definition: WorkerDefinition[RequestT, ResponseT],
        request: RequestT,
        job_root: Path,
    ) -> tuple[Path, Path, str]:
        request_path = job_root / "request.json"
        response_path = job_root / "response.json"
        request_id = secrets.token_hex(16)
        payload = cast(
            JsonValue,
            definition.request.dump_python(
                definition.request.validate_python(request),
                mode="json",
            ),
        )
        atomic_write_json(
            request_path,
            WorkerRequestEnvelope(
                request_id=request_id,
                operation=definition.operation,
                implementation=definition.implementation,
                payload=payload,
            ).model_dump(mode="json"),
        )
        return request_path, response_path, request_id

    def _execution_request(
        self,
        module: str,
        request_path: Path,
        response_path: Path,
        job_root: Path,
        *,
        timeout_seconds: float,
        maximum_rss_bytes: int | None = None,
        maximum_writable_growth_bytes: int | None = None,
    ) -> ExecutionRequest:
        return ExecutionRequest(
            argv=(
                str(self.executable_binding.invocation_path),
                "-m",
                module,
                "--request",
                str(request_path),
                "--response",
                str(response_path),
            ),
            executable_binding=self.executable_binding,
            cwd=self.runtime.working_directory,
            environment_allowlist=self.runtime.child_environment_allowlist,
            allowed_working_roots=(self.runtime.working_directory,),
            timeout_seconds=timeout_seconds,
            max_output_bytes=1_048_576,
            resource_policy=ResourcePolicy(
                filesystem_path=self.runtime.filesystem_path,
                staging_root=self.runtime.staging_root,
                writable_roots=(job_root,),
                minimum_free_bytes=self.runtime.minimum_free_bytes,
                maximum_rss_bytes=(maximum_rss_bytes or self.runtime.maximum_rss_bytes),
                maximum_writable_growth_bytes=maximum_writable_growth_bytes,
                sampling_interval_ms=self.runtime.resource_sampling_interval_ms,
                max_observed_files=self.runtime.max_resource_observed_files,
            ),
        )

    def _load_typed_response(
        self,
        exit_code: int | None,
        stderr: bytes,
        response_path: Path,
        *,
        definition: WorkerDefinition[RequestT, ResponseT],
        request_id: str,
    ) -> ResponseT:
        def untrusted_response() -> DomainError:
            return DomainError(
                ErrorCode.DECODE_FAILURE,
                f"{definition.name} worker transport failed before a trustworthy response.",
                details={
                    "exit_code": exit_code,
                    "stderr": stderr.decode(errors="replace")[-2_000:],
                },
            )

        if exit_code == WorkerExitCode.REQUEST_IO_FAILURE:
            raise DomainError(
                ErrorCode.IO_FAILURE, f"Could not read the {definition.name} worker request."
            )
        if exit_code == WorkerExitCode.RESPONSE_IO_FAILURE:
            raise DomainError(
                ErrorCode.IO_FAILURE, f"Could not publish the {definition.name} worker response."
            )
        if exit_code not in {WorkerExitCode.SUCCESS, WorkerExitCode.FAILURE}:
            raise untrusted_response()
        try:
            raw = BoundedFileSystem((response_path.parent,)).read_bytes(
                response_path,
                max_bytes=self.runtime.max_response_bytes,
                require_single_link=True,
            )
        except DomainError as error:
            if error.code is not ErrorCode.EXECUTION_FAILURE:
                raise
            raise untrusted_response() from error
        except OSError as error:
            raise DomainError(
                ErrorCode.IO_FAILURE, f"Could not read the {definition.name} worker response."
            ) from error
        try:
            envelope = decode_worker_envelope(raw, TYPED_WORKER_RESPONSE.validate_json)
        except (ValueError, RecursionError) as exc:
            raise DomainError(
                ErrorCode.DECODE_FAILURE,
                f"{definition.name} worker response violates the transport contract.",
            ) from exc
        if (
            envelope.request_id != request_id
            or envelope.operation is not definition.operation
            or envelope.implementation != definition.implementation
        ):
            raise DomainError(
                ErrorCode.MISSING_OR_CHANGED_INPUT,
                f"{definition.name} worker response is bound to another request.",
            )
        if isinstance(envelope, WorkerSucceeded):
            if exit_code != WorkerExitCode.SUCCESS:
                raise DomainError(
                    ErrorCode.DECODE_FAILURE,
                    f"{definition.name} worker success envelope has a failure exit status.",
                )
            try:
                return definition.response.validate_python(envelope.payload)
            except ValidationError as exc:
                raise DomainError(
                    ErrorCode.DECODE_FAILURE,
                    f"{definition.name} worker success payload violates its exact schema.",
                ) from exc
        if not isinstance(envelope, WorkerFailed) or exit_code != WorkerExitCode.FAILURE:
            raise DomainError(
                ErrorCode.DECODE_FAILURE,
                f"{definition.name} worker failure envelope has an invalid exit status.",
            )
        raise DomainError(
            worker_failure_error_code(envelope.failure.kind),
            envelope.failure.message,
        )
