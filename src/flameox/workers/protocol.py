from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import AfterValidator, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from flameox.canonical import finite_json_float, unique_json_object
from flameox.filesystem import BoundedFileSystem
from flameox.models import ContractModel
from flameox.paths import normalized_relative_path
from flameox.runtime_errors import DomainError, ErrorCode

_MAX_REQUEST_BYTES = 4 * 1024 * 1024
WORKER_TRANSPORT: Literal["flameox.artifact-worker/v1"] = "flameox.artifact-worker/v1"
WORKER_NATIVE_INPUT = "native-input"


class WorkerExitCode(IntEnum):
    SUCCESS = 0
    FAILURE = 1
    REJECTED_REQUEST = 2
    RESPONSE_IO_FAILURE = 3
    REQUEST_IO_FAILURE = 4


class WorkerOperationId(StrEnum):
    AIPERF_PARSE = "aiperf.parse"
    BENCHMARK_SAMPLES_PARSE = "benchmark_samples.parse"
    COMPUTE_SANITIZER_PARSE = "compute_sanitizer.parse"
    COVERAGE_PARSE = "coverage.parse"
    MEMRAY_PARSE = "memray.parse"
    NSIGHT_COMPUTE_PARSE = "nsight_compute.parse"
    OTLP_PARSE = "otlp.parse"
    PERFETTO_QUERY = "perfetto.query"
    PSTATS_PARSE = "pstats.parse"
    PYPERF_PARSE = "pyperf.parse"
    V8_PROFILE_PARSE = "v8_profile.parse"


class WorkerFailureKind(StrEnum):
    INVALID_REQUEST = "invalid_request"
    INPUT_UNAVAILABLE = "input_unavailable"
    INPUT_FORMAT_UNSUPPORTED = "input_format_unsupported"
    INPUT_MALFORMED = "input_malformed"
    IO_FAILURE = "io_failure"
    REPOSITORY_IO_FAILURE = "repository_io_failure"
    REPOSITORY_CORRUPTION = "repository_corruption"
    EXECUTION_FAILURE = "execution_failure"
    ROW_OR_OUTPUT_LIMIT = "row_or_output_limit"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_INCOMPATIBLE = "provider_incompatible"
    WORKER_INTERNAL_ERROR = "worker_internal_error"
    OUTPUT_INVALID = "output_invalid"


_FAILURE_ERROR_CODES = {
    WorkerFailureKind.INVALID_REQUEST: ErrorCode.INVALID_INPUT,
    WorkerFailureKind.INPUT_UNAVAILABLE: ErrorCode.MISSING_OR_CHANGED_INPUT,
    WorkerFailureKind.INPUT_FORMAT_UNSUPPORTED: ErrorCode.UNSUPPORTED_FORMAT,
    WorkerFailureKind.INPUT_MALFORMED: ErrorCode.DECODE_FAILURE,
    WorkerFailureKind.IO_FAILURE: ErrorCode.IO_FAILURE,
    WorkerFailureKind.REPOSITORY_IO_FAILURE: ErrorCode.REPOSITORY_IO_FAILURE,
    WorkerFailureKind.REPOSITORY_CORRUPTION: ErrorCode.REPOSITORY_CORRUPTION,
    WorkerFailureKind.EXECUTION_FAILURE: ErrorCode.EXECUTION_FAILURE,
    WorkerFailureKind.ROW_OR_OUTPUT_LIMIT: ErrorCode.LIMIT_EXCEEDED,
    WorkerFailureKind.PROVIDER_UNAVAILABLE: ErrorCode.UNAVAILABLE_CAPABILITY,
    WorkerFailureKind.PROVIDER_INCOMPATIBLE: ErrorCode.UNSUPPORTED_FORMAT,
    WorkerFailureKind.WORKER_INTERNAL_ERROR: ErrorCode.INTERNAL_FAILURE,
    WorkerFailureKind.OUTPUT_INVALID: ErrorCode.DECODE_FAILURE,
}
# Dedicated input-format and output-schema verdicts are selected at those boundaries.
_DEFAULT_FAILURE_KINDS = {
    code: kind
    for kind, code in _FAILURE_ERROR_CODES.items()
    if kind not in {WorkerFailureKind.INPUT_FORMAT_UNSUPPORTED, WorkerFailureKind.OUTPUT_INVALID}
}


class WorkerRequestEnvelope(ContractModel):
    transport: Literal["flameox.artifact-worker/v1"] = WORKER_TRANSPORT
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    operation: WorkerOperationId
    implementation: str = Field(min_length=1, max_length=200)
    payload: JsonValue


class TypedWorkerFailure(ContractModel):
    kind: WorkerFailureKind
    message: str = Field(min_length=1, max_length=500)


class WorkerSucceeded(ContractModel):
    model_config = ConfigDict(allow_inf_nan=False)

    transport: Literal["flameox.artifact-worker/v1"] = WORKER_TRANSPORT
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    operation: WorkerOperationId
    implementation: str = Field(min_length=1, max_length=200)
    kind: Literal["success"] = "success"
    payload: JsonValue


class WorkerFailed(ContractModel):
    transport: Literal["flameox.artifact-worker/v1"] = WORKER_TRANSPORT
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    operation: WorkerOperationId
    implementation: str = Field(min_length=1, max_length=200)
    kind: Literal["failure"] = "failure"
    failure: TypedWorkerFailure


type TypedWorkerResponse = Annotated[WorkerSucceeded | WorkerFailed, Field(discriminator="kind")]
TYPED_WORKER_RESPONSE: TypeAdapter[TypedWorkerResponse] = TypeAdapter(TypedWorkerResponse)


class WorkerOutputFile(ContractModel):
    role: str = Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9._-]*$")
    relative_path: Annotated[str, AfterValidator(normalized_relative_path)] = Field(
        min_length=1,
        max_length=255,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]*$",
    )
    media_type: str = Field(min_length=1, max_length=200)
    byte_length: int = Field(ge=0)
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class WorkerDefinition[RequestT, ResponseT]:
    operation: WorkerOperationId
    module: str
    request: TypeAdapter[RequestT]
    response: TypeAdapter[ResponseT]
    name: str
    implementation: str
    timeout_seconds: float = 120


@dataclass(frozen=True, slots=True)
class WorkerApplication[RequestT, ResponseT]:
    definition: WorkerDefinition[RequestT, ResponseT]
    handler: Callable[[RequestT, Path], ResponseT]
    invalid_failure: WorkerFailureKind
    invalid_message: str
    caught: tuple[type[Exception], ...]


def worker_failure_error_code(kind: WorkerFailureKind) -> ErrorCode:
    return _FAILURE_ERROR_CODES[kind]


def decode_worker_envelope[T](raw: bytes, validate_json: Callable[[bytes], T]) -> T:
    # Let the wire schema enforce its JSON syntax and nesting limits before checking
    # the original object members, which its typed result no longer distinguishes.
    envelope = validate_json(raw)
    json.loads(
        raw,
        object_pairs_hook=unique_json_object,
        parse_int=str,
        parse_float=finite_json_float,
        parse_constant=finite_json_float,
    )
    return envelope


def run_typed_worker[RequestT, ResponseT](
    application: WorkerApplication[RequestT, ResponseT],
) -> int:
    """Execute one exact typed worker request with one shared transport contract."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        raw = BoundedFileSystem((arguments.request.parent,)).read_bytes(
            arguments.request, max_bytes=_MAX_REQUEST_BYTES
        )
    except OSError:
        return WorkerExitCode.REQUEST_IO_FAILURE
    except DomainError:
        return WorkerExitCode.REJECTED_REQUEST
    try:
        envelope = decode_worker_envelope(raw, WorkerRequestEnvelope.model_validate_json)
    except (ValueError, RecursionError):
        return WorkerExitCode.REJECTED_REQUEST
    if envelope.operation is not application.definition.operation:
        return WorkerExitCode.REJECTED_REQUEST
    if envelope.implementation != application.definition.implementation:
        return WorkerExitCode.REJECTED_REQUEST
    outgoing = _execute_request(application, envelope, arguments.request.parent)
    try:
        _write_typed_response(arguments.response, outgoing)
    except OSError:
        return WorkerExitCode.RESPONSE_IO_FAILURE
    return WorkerExitCode.FAILURE if isinstance(outgoing, WorkerFailed) else WorkerExitCode.SUCCESS


def _execute_request[RequestT, ResponseT](
    application: WorkerApplication[RequestT, ResponseT], envelope: WorkerRequestEnvelope, root: Path
) -> TypedWorkerResponse:
    def failed(kind: WorkerFailureKind, message: str) -> WorkerFailed:
        return WorkerFailed(
            request_id=envelope.request_id,
            operation=envelope.operation,
            implementation=envelope.implementation,
            failure=TypedWorkerFailure(kind=kind, message=_bounded_message(message)),
        )

    try:
        request = application.definition.request.validate_python(envelope.payload)
    except ValidationError:
        return failed(
            WorkerFailureKind.INVALID_REQUEST, "Payload does not match the worker request"
        )

    decoder_errors: tuple[type[Exception], ...] = (ValidationError, *application.caught)
    try:
        response = application.handler(request, root)
    except DomainError as exc:
        return failed(
            _DEFAULT_FAILURE_KINDS.get(exc.code, WorkerFailureKind.INPUT_MALFORMED), exc.message
        )
    except decoder_errors as exc:
        return failed(
            application.invalid_failure, f"{application.invalid_message}: {type(exc).__name__}"
        )

    try:
        validated = application.definition.response.validate_python(response)
        return WorkerSucceeded(
            request_id=envelope.request_id,
            operation=envelope.operation,
            implementation=envelope.implementation,
            payload=cast(
                JsonValue, application.definition.response.dump_python(validated, mode="json")
            ),
        )
    except ValueError:
        return failed(WorkerFailureKind.OUTPUT_INVALID, "Result does not match the worker response")


def _bounded_message(value: str) -> str:
    return " ".join(value.split())[:500] or "Worker operation failed."


def _write_typed_response(path: Path, payload: TypedWorkerResponse) -> None:
    temporary = path.with_suffix(".tmp")
    encoded = TYPED_WORKER_RESPONSE.dump_json(payload)
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
