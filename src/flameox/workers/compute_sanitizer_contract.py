from __future__ import annotations

from typing import Annotated

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from flameox.models import ContractModel
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.protocol import WorkerDefinition, WorkerOperationId


class ComputeSanitizerWorkerRequest(ContractModel):
    source: WorkerInputFile
    max_records: Annotated[int, Field(gt=0, le=100_000_000)]
    max_frames: Annotated[int, Field(gt=0, le=4_096)]


class ComputeSanitizerWorkerResult(ContractModel):
    records: tuple[dict[str, JsonValue], ...]
    classifications: dict[str, Annotated[int, Field(ge=0)]] = Field(max_length=128)
    limitations: tuple[str, ...] = Field(default=(), max_length=1_024)
    frames_truncated: bool

    @model_validator(mode="after")
    def classifications_count_records(self) -> ComputeSanitizerWorkerResult:
        remaining = self.classifications.copy()
        for row in self.records:
            name = row.get("classification")
            if not isinstance(name, str) or remaining.get(name, 0) == 0:
                raise ValueError("retained classifications must be covered by the population")
            remaining[name] -= 1
        return self


COMPUTE_SANITIZER_WORKER = WorkerDefinition(
    operation=WorkerOperationId.COMPUTE_SANITIZER_PARSE,
    module="flameox.workers.compute_sanitizer",
    request=TypeAdapter(ComputeSanitizerWorkerRequest),
    response=TypeAdapter(ComputeSanitizerWorkerResult),
    name="Compute Sanitizer",
    implementation="flameox.workers.compute_sanitizer/v3",
)
