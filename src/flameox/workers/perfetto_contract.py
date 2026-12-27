from __future__ import annotations

import os
from typing import Annotated, Literal, Self

from pydantic import Field, TypeAdapter, model_validator

from flameox.canonical import digest_model
from flameox.executable_models import ResolvedExecutable
from flameox.models import ContractModel
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.protocol import WorkerDefinition, WorkerOperationId


class PerfettoReader(ContractModel):
    executable: ResolvedExecutable
    search_path_hex: str | None = Field(pattern=r"^(?:[0-9a-f]{2})*$")

    @property
    def projection_identity(self) -> str:
        return digest_model(
            {
                "executable_sha256": self.executable.identity.sha256,
                "invocation_path": os.fsencode(self.executable.invocation_path).hex(),
                "canonical_target": os.fsencode(self.executable.canonical_target).hex(),
                "search_path": self.search_path_hex,
            },
            projection="flameox.perfetto.reader/v7",
        )


class PerfettoExtractRequest(ContractModel):
    operation: Literal["extract"]
    source: WorkerInputFile
    reader: PerfettoReader
    max_rows: Annotated[int, Field(gt=0, le=100_000_000)]
    projection: Literal["slices", "call_graph", "pytorch"] = "slices"
    read_memory_counters: bool = False


class PerfettoWindowRequest(ContractModel):
    operation: Literal["window"]
    source: WorkerInputFile
    reader: PerfettoReader
    start_ns: int
    end_ns: int
    limit: Annotated[int, Field(gt=0, le=10_000)]


type PerfettoWorkerRequest = Annotated[
    PerfettoExtractRequest | PerfettoWindowRequest,
    Field(discriminator="operation"),
]


class PerfettoSliceRow(ContractModel):
    id: int
    parent_id: int | None
    name: str
    ts: int
    dur: int
    track_id: int
    category: str | None
    thread_name: str | None
    process_name: str | None
    filename: str | None
    line: int | None
    input_shapes: str | None
    input_shapes_status: Literal["text", "indexed_only", "unavailable"]
    allocation_bytes: int | None
    copy_bytes: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    src_agent: str | None = Field(default=None, exclude_if=lambda value: value is None)
    dst_agent: str | None = Field(default=None, exclude_if=lambda value: value is None)
    phase: str | None
    correlation_id: str | None
    external_id: str | None
    device: str | None
    stream: str | None


class PerfettoCallGraphRow(ContractModel):
    parent: str
    child: str
    sample_count: Annotated[int, Field(gt=0)]
    inclusive_duration_ns: Annotated[int, Field(gt=0)]


class PerfettoWindowRow(ContractModel):
    id: int
    parent_id: int | None
    name: str
    category: str | None
    ts: int
    dur: int
    track_id: int


class PerfettoPage[Row](ContractModel):
    total: Annotated[int, Field(ge=0)]
    rows: tuple[Row, ...]

    @model_validator(mode="after")
    def rows_within_population(self) -> Self:
        if len(self.rows) > self.total:
            raise ValueError("Perfetto rows exceed the matching population")
        return self


MAX_MEMORY_TRACKS = 32


class PerfettoMemoryCounter(ContractModel):
    track_id: int
    name: str = Field(max_length=200)
    sample_count: int = Field(gt=0)
    peak_sample_bytes: float = Field(allow_inf_nan=False)


class PerfettoSlicesResult(PerfettoPage[PerfettoSliceRow]):
    operation: Literal["slices"] = "slices"
    memory_counters: tuple[PerfettoMemoryCounter, ...] = Field(max_length=MAX_MEMORY_TRACKS)
    counters_truncated: bool


class PerfettoPytorchRow(PerfettoSliceRow):
    operator_slice_id: int | None
    operator_name: str | None


class PerfettoPytorchResult(PerfettoPage[PerfettoPytorchRow]):
    gpu_kernel_count: int = Field(ge=0)
    operation: Literal["pytorch"] = "pytorch"
    source_slice_count: int = Field(ge=0)

    @model_validator(mode="after")
    def matches_within_source(self) -> Self:
        if not self.gpu_kernel_count <= self.total <= self.source_slice_count:
            raise ValueError("PyTorch events exceed the source slice count")
        return self


class PerfettoCallGraphResult(PerfettoPage[PerfettoCallGraphRow]):
    operation: Literal["call_graph"] = "call_graph"


class PerfettoWindowResult(PerfettoPage[PerfettoWindowRow]):
    operation: Literal["window"] = "window"


type PerfettoWorkerResult = Annotated[
    PerfettoSlicesResult | PerfettoPytorchResult | PerfettoCallGraphResult | PerfettoWindowResult,
    Field(discriminator="operation"),
]


PERFETTO_WORKER: WorkerDefinition[PerfettoWorkerRequest, PerfettoWorkerResult] = WorkerDefinition(
    operation=WorkerOperationId.PERFETTO_QUERY,
    module="flameox.workers.perfetto",
    request=TypeAdapter(PerfettoWorkerRequest),
    response=TypeAdapter(PerfettoWorkerResult),
    name="Perfetto",
    implementation="flameox.workers.perfetto/v7",
)
