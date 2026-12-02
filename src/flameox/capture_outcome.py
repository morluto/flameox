"""Terminal outcomes of capture processes and their optional semantic oracles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Literal

from flameox.execution import ExecutionOutcome, ProcessContainment, ProcessExecutionError
from flameox.process_models import ProcessResult, process_returncode
from flameox.runtime_contracts import RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode


@dataclass(frozen=True, slots=True)
class CaptureLimitSemantics:
    unit: str
    failure_code: ErrorCode
    recovery: str


CAPTURE_LIMITS = {
    "timeout": CaptureLimitSemantics(
        "seconds",
        ErrorCode.EXECUTION_TIMEOUT,
        "Adjust target.budget.timeout_seconds if the workload duration is expected.",
    ),
    "output_limit": CaptureLimitSemantics(
        "bytes",
        ErrorCode.LIMIT_EXCEEDED,
        "Reduce target output or raise limits.max_output_bytes within the server ceiling. "
        "A higher server ceiling requires restart or reconnect with --limits.",
    ),
    "memory_limit_exceeded": CaptureLimitSemantics(
        "bytes",
        ErrorCode.LIMIT_EXCEEDED,
        "Adjust target.budget.max_memory_bytes only if the workload is trusted.",
    ),
    "writable_file_limit_exceeded": CaptureLimitSemantics(
        "files",
        ErrorCode.LIMIT_EXCEEDED,
        "Reduce the number of regular files produced in each writable root.",
    ),
    "writable_limit_exceeded": CaptureLimitSemantics(
        "bytes",
        ErrorCode.LIMIT_EXCEEDED,
        "Reduce capture artifacts or raise limits.max_output_bytes within the server ceiling. "
        "A higher server ceiling requires restart or reconnect with --limits.",
    ),
    "storage_reserve_exceeded": CaptureLimitSemantics(
        "bytes_free",
        ErrorCode.LIMIT_EXCEEDED,
        "Free storage before retrying; do not lower the reserve blindly.",
    ),
}


@dataclass(frozen=True, slots=True)
class CaptureProcessAttempt:
    """A broker receipt or a rejection that prevented one from being produced."""

    outcome: ExecutionOutcome | DomainError | RuntimeFailure

    @property
    def receipt(self) -> ExecutionOutcome | ProcessExecutionError | None:
        if isinstance(self.outcome, (ExecutionOutcome, ProcessExecutionError)):
            return self.outcome
        return None

    @property
    def process(self) -> ProcessResult | None:
        receipt = self.receipt
        return receipt.process if receipt is not None else None

    @property
    def returncode(self) -> int | None:
        process = self.process
        return process_returncode(process.termination) if process is not None else None

    @property
    def failure_code(self) -> str | None:
        return None if isinstance(self.outcome, ExecutionOutcome) else str(self.outcome.code)

    @property
    def containment(self) -> str:
        receipt = self.receipt
        return receipt.containment.value if receipt is not None else ProcessContainment.BROKER.value


class CaptureFailureReason(StrEnum):
    MISSING = "CAPTURE_ARTIFACT_MISSING"
    REJECTED = "CAPTURE_ARTIFACT_REJECTED"
    ORACLE = "SEMANTIC_ORACLE_FAILED"


type ArtifactFailure = Literal[CaptureFailureReason.MISSING, CaptureFailureReason.REJECTED]


@dataclass(frozen=True, slots=True)
class CaptureSucceeded:
    status: ClassVar[Literal["succeeded"]] = "succeeded"
    failure_code: ClassVar[None] = None

    def after_oracle(self, status: Literal["passed", "failed"]) -> CaptureOutcome:
        return self if status == "passed" else CaptureFailed(CaptureFailureReason.ORACLE)


@dataclass(frozen=True, slots=True)
class CaptureFailed:
    failure_code: str | None
    status: ClassVar[Literal["failed"]] = "failed"


type CaptureOutcome = CaptureSucceeded | CaptureFailed


def assess_capture(
    returncode: int | None,
    failure_code: str | None,
    *,
    artifact_failure: ArtifactFailure | None,
) -> CaptureOutcome:
    if failure_code is not None:
        return CaptureFailed(failure_code)
    if artifact_failure is not None and (
        returncode == 0 or artifact_failure == CaptureFailureReason.REJECTED
    ):
        return CaptureFailed(artifact_failure)
    return CaptureSucceeded() if returncode == 0 else CaptureFailed(None)


def oracle_status(returncode: int | None, failure_code: str | None) -> Literal["passed", "failed"]:
    return "passed" if returncode == 0 and failure_code is None else "failed"
