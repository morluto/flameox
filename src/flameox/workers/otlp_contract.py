from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from flameox.models import ContractModel
from flameox.workers.protocol import WorkerDefinition, WorkerOperationId

type OtlpRow = dict[str, JsonValue]


class OtlpOperation(StrEnum):
    SUMMARY = "summarize_trace"
    WINDOW = "inspect_trace_window"
    OPERATIONS = "summarize_trace_operations"
    LIFECYCLE = "summarize_trace_lifecycle"


class OtlpWorkerRequest(ContractModel):
    artifact_path: str = Field(min_length=1, max_length=4_096)
    artifact_size_bytes: int = Field(strict=True, ge=0, le=1024**3)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation: OtlpOperation
    row_limit: Annotated[int, Field(gt=0, le=100_000_000)]
    start_ns: Annotated[int, Field(ge=0)] | None = None
    end_ns: Annotated[int, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def window_is_complete_and_ordered(self) -> OtlpWorkerRequest:
        if (self.start_ns is None) != (self.end_ns is None):
            raise ValueError("OTLP window bounds must be supplied together")
        if self.start_ns is not None and self.end_ns is not None and self.end_ns <= self.start_ns:
            raise ValueError("OTLP end_ns must be greater than start_ns")
        if (self.operation is OtlpOperation.WINDOW) != (self.start_ns is not None):
            raise ValueError("Only the OTLP window operation takes window bounds")
        return self


type Count = Annotated[int, Field(ge=0)]


class OtlpInventoryCounts(ContractModel):
    resources_count: Count
    scopes_count: Count
    spans_count: Count
    events_count: Count
    links_count: Count
    counts_are_lower_bounds: bool
    spans_without_valid_interval: Count | None = None

    @property
    def rows_observed(self) -> int:
        return (
            self.resources_count
            + self.scopes_count
            + self.spans_count
            + self.events_count
            + self.links_count
        )


class OtlpOperationCounts(ContractModel):
    operation_count: Count
    span_count: Count
    missing_duration_count: Count

    @property
    def rows_observed(self) -> int:
        return self.operation_count


class OtlpLifecycleCounts(ContractModel):
    transition_count: Count
    span_count: Count
    event_count: Count

    @property
    def rows_observed(self) -> int:
        return self.transition_count


class OtlpWorkerResult(ContractModel):
    metrics: OtlpInventoryCounts | OtlpOperationCounts | OtlpLifecycleCounts
    rows: tuple[OtlpRow, ...]
    limitations: tuple[str, ...] = Field(max_length=1_024)

    @model_validator(mode="after")
    def rows_within_population(self) -> OtlpWorkerResult:
        if len(self.rows) > self.metrics.rows_observed:
            raise ValueError("OTLP projection exceeds the observed population")
        return self


OTLP_WORKER = WorkerDefinition(
    operation=WorkerOperationId.OTLP_PARSE,
    module="flameox.workers.otlp",
    request=TypeAdapter(OtlpWorkerRequest),
    response=TypeAdapter(OtlpWorkerResult),
    name="OTLP",
    implementation="flameox.workers.otlp/v5",
)
