"""Terminal outcomes of capture processes and their optional semantic oracles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar, Literal


class CaptureFailureReason(StrEnum):
    MISSING = "CAPTURE_ARTIFACT_MISSING"
    REJECTED = "CAPTURE_ARTIFACT_REJECTED"
    ORACLE = "SEMANTIC_ORACLE_FAILED"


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
    missing_artifacts: bool,
    rejected_artifacts: bool,
) -> CaptureOutcome:
    if failure_code is not None:
        return CaptureFailed(failure_code)
    if returncode == 0 and missing_artifacts:
        return CaptureFailed(CaptureFailureReason.MISSING)
    if rejected_artifacts:
        return CaptureFailed(CaptureFailureReason.REJECTED)
    return CaptureSucceeded() if returncode == 0 else CaptureFailed(None)


def oracle_status(returncode: int | None, failure_code: str | None) -> Literal["passed", "failed"]:
    return "passed" if returncode == 0 and failure_code is None else "failed"
