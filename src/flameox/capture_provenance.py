"""Size capture provenance before starting any scheduled workload."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from flameox.canonical import canonical_bytes
from flameox.capture_outcome import CaptureFailureReason
from flameox.execution import ProcessContainment
from flameox.runtime_contracts import MAX_SAFE_JSON_INTEGER
from flameox.runtime_errors import ErrorCode

_LIMIT_GUIDANCE = {
    "timeout": (
        "seconds",
        "Adjust target.budget.timeout_seconds if the workload duration is expected.",
    ),
    "output_limit": (
        "bytes",
        "Reduce target output or raise limits.max_output_bytes within the server ceiling. "
        "A higher server ceiling requires restart or reconnect with --limits.",
    ),
    "memory_limit_exceeded": (
        "bytes",
        "Adjust target.budget.max_memory_bytes only if the workload is trusted.",
    ),
    "writable_file_limit_exceeded": (
        "files",
        "Reduce the number of regular files produced in each writable root.",
    ),
    "writable_limit_exceeded": (
        "bytes",
        "Reduce capture artifacts or raise limits.max_output_bytes within the server ceiling. "
        "A higher server ceiling requires restart or reconnect with --limits.",
    ),
    "storage_reserve_exceeded": (
        "bytes_free",
        "Free storage before retrying; do not lower the reserve blindly.",
    ),
}

_MAX_FAILURE_CODE = max((*ErrorCode, *CaptureFailureReason, "ARTIFACT_IO_FAILURE"), key=len)


def limit_receipt(
    kind: str, configured: int | float | None, observed: int | float | None
) -> dict[str, Any]:
    unit, recovery = _LIMIT_GUIDANCE[kind]
    return {
        "kind": kind,
        "configured": configured,
        "observed": observed,
        "unit": unit,
        "observation_available": observed is not None,
        "recovery": recovery,
    }


def artifact_rejection(role: str, code: str) -> dict[str, str]:
    description = {
        "LIMIT_EXCEEDED": "Capture artifact exceeds session storage bounds",
        "ARTIFACT_IO_FAILURE": "Capture artifact could not be inspected",
    }.get(code, "Capture artifact failed validation")
    return {
        "role": role,
        "code": code,
        "message": f"{description}; the case's native output bundle was discarded.",
    }


def _console_envelope(full: bool, max_output_bytes: int) -> dict[str, Any]:
    if full:
        return {
            "output_streams": {
                "stdout_bytes": max_output_bytes,
                "stderr_bytes": max_output_bytes,
                "stdout_complete": False,
                "stderr_complete": False,
                "io_error": False,
            }
        }
    diagnostics: dict[str, Any] = {}
    for stream in ("stdout", "stderr"):
        diagnostics.update(
            {
                stream: "",
                f"{stream}_complete": False,
                f"{stream}_observed_bytes": MAX_SAFE_JSON_INTEGER,
                f"{stream}_retained_bytes": 4096,
                f"{stream}_omitted_bytes": MAX_SAFE_JSON_INTEGER,
            }
        )
    return {"console_diagnostics": diagnostics}


def terminal_metadata_envelope(
    *,
    full_output: bool,
    max_output_bytes: int,
    artifact_roles: Sequence[str],
    workload_returncode: bool,
    oracle_argv: Sequence[str] | None,
    full_oracle_output: bool,
) -> dict[str, Any]:
    """Upper-bound the variable fields of one execution, excluding diagnostic text."""
    # Nonnegative binary64 canonical JSON has at most 17 significant digits and
    # at most five leading fractional zeroes before switching to exponent form.
    widest_number = 0.0000012345678901234567
    largest_limit = max(
        (limit_receipt(kind, widest_number, widest_number) for kind in _LIMIT_GUIDANCE),
        key=lambda item: len(canonical_bytes(item)),
    )
    status = {
        # Native subprocess wait status fits a 32-bit integer.
        "returncode": -(2**32),
        "status": "succeeded",
        "failure_code": _MAX_FAILURE_CODE,
        "limit": largest_limit,
    }
    capture = {
        **status,
        "wall_time_ns": MAX_SAFE_JSON_INTEGER,
        "workload_returncode": status["returncode"] if workload_returncode else None,
        "containment": max(ProcessContainment, key=len),
        "missing_artifact_roles": list(artifact_roles),
        "artifact_rejections": [],
        "semantic_oracle": None,
        **_console_envelope(full_output, max_output_bytes),
    }
    if artifact_roles:
        # Rejection stops artifact inspection, so at most one rejection is recorded.
        capture["artifact_rejections"] = [
            max(
                (
                    artifact_rejection(role, code)
                    for role in artifact_roles
                    for code in ("LIMIT_EXCEEDED", "ARTIFACT_IO_FAILURE", _MAX_FAILURE_CODE)
                ),
                key=lambda item: len(canonical_bytes(item)),
            )
        ]
    if oracle_argv:
        # The oracle runs only after a successful workload and accepted artifacts.
        with_oracle = capture | {
            "returncode": 0,
            "workload_returncode": 0 if workload_returncode else None,
            "missing_artifact_roles": [],
            "artifact_rejections": [],
            "limit": None,
            "semantic_oracle": {
                **status,
                "status": "passed",
                "argv": list(oracle_argv),
                **_console_envelope(full_oracle_output, max_output_bytes),
            },
        }
        return max((capture, with_oracle), key=lambda item: len(canonical_bytes(item)))
    return capture
