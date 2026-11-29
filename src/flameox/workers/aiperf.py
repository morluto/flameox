from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import sys
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast

from flameox.canonical import sha256_id, unique_json_object
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.aiperf_contract import (
    AIPERF_WORKER,
    AIPerfErrorCategory,
    AIPerfOutcome,
    AIPerfProjectionRow,
    AIPerfWorkerRequest,
    AIPerfWorkerResult,
)
from flameox.workers.input_file import open_verified_worker_input
from flameox.workers.protocol import (
    WorkerApplication,
    WorkerFailureKind,
    WorkerOutputFile,
    run_typed_worker,
)

if TYPE_CHECKING:
    from aiperf.common.models import MetricRecordInfo, MetricValue

_ERROR_TYPES = {
    "AuthenticationError": "authentication",
    "CancelledError": "cancelled",
    "ConnectionError": "connection",
    "InvalidRequestError": "invalid_request",
    "NotFoundError": "not_found",
    "PermissionError": "permission_denied",
    "RateLimitError": "rate_limited",
    "RequestCancellationError": "cancelled",
    "ServerError": "server_error",
    "TimeoutError": "timeout",
    "UnavailableError": "unavailable",
}
_TIME_FACTORS = {"ns": 1, "us": 1_000, "µs": 1_000, "ms": 1_000_000, "s": 1_000_000_000}


def _duration_ns(metric: MetricValue | None) -> int | None:
    if metric is None or isinstance(metric.value, bool):
        return None
    value: int | float = metric.value
    factor = _TIME_FACTORS.get(metric.unit)
    if factor is None or value < 0:
        return None
    if not value <= sys.float_info.max:
        raise ValueError("duration exceeds finite nanosecond bounds")
    scaled = (Fraction(value) if isinstance(value, float) else value) * factor
    if scaled > sys.float_info.max:
        raise ValueError("duration exceeds finite nanosecond bounds")
    return round(scaled)


def _token_count(metrics: dict[str, MetricValue], name: str) -> int:
    metric = metrics.get(name)
    if metric is None or metric.unit != "tokens" or isinstance(metric.value, bool):
        raise ValueError(f"{name} must be reported in tokens")
    value: int | float = metric.value
    if value < 0 or (
        isinstance(value, float) and (not math.isfinite(value) or not value.is_integer())
    ):
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _error_category(error_type: str | None, code: int | None) -> AIPerfErrorCategory:
    if code == 401:
        return "authentication"
    if code == 403:
        return "permission_denied"
    if code == 404:
        return "not_found"
    if code == 408:
        return "timeout"
    if code == 429:
        return "rate_limited"
    if code is not None and 500 <= code <= 599:
        return "server_error"
    return cast(AIPerfErrorCategory, _ERROR_TYPES.get(error_type or "", "provider_error"))


def _projection(record: MetricRecordInfo, line_index: int) -> AIPerfProjectionRow:
    metadata = record.metadata
    outcome: AIPerfOutcome = (
        "cancelled"
        if metadata.was_cancelled
        else ("failed" if record.error is not None else "succeeded")
    )
    input_tokens = (
        _token_count(record.metrics, "input_sequence_length")
        if outcome == "succeeded" or "input_sequence_length" in record.metrics
        else None
    )
    output_tokens = (
        _token_count(record.metrics, "output_sequence_length")
        if outcome == "succeeded" or "output_sequence_length" in record.metrics
        else None
    )
    latency_ns = _duration_ns(record.metrics.get("request_latency"))
    ttft_ns = _duration_ns(record.metrics.get("time_to_first_token"))
    tpot_ns = (
        round(Fraction(latency_ns - ttft_ns, output_tokens - 1))
        if latency_ns is not None
        and ttft_ns is not None
        and latency_ns >= ttft_ns
        and output_tokens is not None
        and output_tokens > 1
        else None
    )
    source_request_id = (
        f"{metadata.conversation_id}:{metadata.turn_index}"
        if metadata.conversation_id is not None and metadata.turn_index is not None
        else str(metadata.session_num)
    )
    error_type = None
    error_code = None
    if record.error is not None:
        error_type = _error_category(record.error.type, record.error.code)
        error_code = str(record.error.code) if record.error.code is not None else None
    return AIPerfProjectionRow(
        line_index=line_index,
        source_request_id=source_request_id,
        provider_request_id=metadata.x_request_id,
        conversation_id=metadata.conversation_id,
        turn_index=metadata.turn_index,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        scheduled_ns=metadata.credit_issued_ns,
        observed_started_ns=metadata.request_start_ns,
        ttft_ns=ttft_ns,
        latency_ns=latency_ns,
        tpot_ns=tpot_ns,
        mean_itl_ns=_duration_ns(record.metrics.get("inter_token_latency")),
        outcome=outcome,
        error_type=error_type,
        error_code=error_code,
    )


def _has_unprojected_records(stream: BinaryIO) -> bool:
    while chunk := stream.read(64 * 1024):
        if chunk.strip():
            return True
    return False


def _handle(request: AIPerfWorkerRequest, job_root: Path) -> AIPerfWorkerResult:
    try:
        from aiperf.common.models import MetricRecordInfo
    except ImportError as error:
        raise DomainError(
            ErrorCode.UNAVAILABLE_CAPABILITY,
            "AIPerf analysis requires the optional aiperf package; install Flameox's inference "
            "extra with `uv sync --extra inference`.",
        ) from error

    output = job_root / "projection.jsonl"
    temporary = output.with_suffix(".tmp")
    digest = hashlib.sha256()
    byte_count = 0
    row_count = 0
    try:
        with (
            open_verified_worker_input(
                request.source, verify_on_error=(ValueError, DomainError)
            ) as input_stream,
            temporary.open("xb") as output_stream,
        ):
            line_index = 0
            while row_count < request.max_rows and (
                raw := input_stream.readline(request.max_line_bytes + 1)
            ):
                if len(raw) > request.max_line_bytes:
                    raise ValueError(f"record line {line_index} exceeds the byte limit")
                if not raw.strip():
                    line_index += 1
                    continue
                # Pydantic keeps the last duplicate member; reject ambiguous records first.
                json.loads(raw, object_pairs_hook=unique_json_object)
                record = MetricRecordInfo.model_validate_json(raw)
                encoded = _projection(record, line_index).model_dump_json().encode() + b"\n"
                next_byte_count = byte_count + len(encoded)
                if next_byte_count > request.max_projection_bytes:
                    raise DomainError(
                        ErrorCode.LIMIT_EXCEEDED, "AIPerf projection exceeds its byte budget."
                    )
                output_stream.write(encoded)
                digest.update(encoded)
                byte_count = next_byte_count
                row_count += 1
                line_index += 1
            truncated = row_count == request.max_rows and _has_unprojected_records(input_stream)
        os.replace(temporary, output)
    except OSError as error:
        raise DomainError(
            ErrorCode.IO_FAILURE, "Could not publish the AIPerf projection."
        ) from error
    finally:
        # The harness owns final job cleanup. Keep the operation's original failure.
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
    result = AIPerfWorkerResult(
        output=WorkerOutputFile(
            role="request_projection",
            relative_path="projection.jsonl",
            media_type="application/x-ndjson",
            byte_length=byte_count,
            sha256=sha256_id(digest.hexdigest()),
        ),
        row_count=row_count,
        truncated=truncated,
        aiperf_version=importlib.metadata.version("aiperf"),
    )
    return result


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=AIPERF_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="The AIPerf export violates its native record schema",
            caught=(ValueError,),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
