from __future__ import annotations

import json
import math
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    StrictFloat,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from flameox.canonical import unique_json_object
from flameox.models import ContractModel

MetricName = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=200,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$",
    ),
]
DimensionValue = Annotated[str, StringConstraints(max_length=200)]
SampleValue = StrictInt | StrictFloat


class BenchmarkSampleSum:
    """Sum native integers and binary floating-point samples without intermediate rounding."""

    def __init__(self) -> None:
        self._integers = 0
        self._numerators: dict[int, int] = {}

    def add(self, value: int | float) -> None:
        if isinstance(value, int):
            self._integers += value
        else:
            numerator, denominator = value.as_integer_ratio()
            self._numerators[denominator] = self._numerators.get(denominator, 0) + numerator

    def total(self) -> int | Fraction:
        if not self._numerators:
            return self._integers
        # Finite binary floats have power-of-two denominators; the largest is
        # a common denominator. There are at most 1,075 denominator buckets.
        denominator = max(self._numerators)
        numerator = self._integers * denominator + sum(
            partial * (denominator // divisor) for divisor, partial in self._numerators.items()
        )
        return Fraction(numerator, denominator)


def benchmark_series_identity(
    row: Mapping[str, Any], *, input_dimension: str | None = None
) -> dict[str, Any]:
    """Keep semantic axes distinct while pooling repeated trials, blocks, and worker runs."""
    dimensions = row.get("dimensions", {})
    return {
        "benchmark": str(row["benchmark"]),
        "unit": str(row["unit"]),
        "dimensions": {key: value for key, value in dimensions.items() if key != input_dimension},
        **({"intra_op_threads": row["intra_op_threads"]} if "intra_op_threads" in row else {}),
        **{
            field: row.get(field)
            for field in ("scope", "phase", "loop_count", "worker_id", "variant_id")
        },
    }


class BenchmarkDevice(ContractModel):
    type: Literal["cuda", "hip", "xpu", "mps", "other"]
    index: Annotated[int, Field(ge=0)] | None = None
    stream: Annotated[str, StringConstraints(max_length=200)] | None = None


class BenchmarkSeriesLabel(ContractModel):
    name: MetricName
    dimensions: dict[MetricName, DimensionValue] = Field(default_factory=dict, max_length=32)

    @field_validator("dimensions")
    @classmethod
    def user_dimensions(cls, dimensions: dict[str, str]) -> dict[str, str]:
        reserved = {"measurement_clock", "producer", "producer_version", "synchronization"}
        if conflicts := sorted(
            key for key in dimensions if key in reserved or key.startswith("device.")
        ):
            raise ValueError("benchmark dimensions use reserved keys: " + ", ".join(conflicts))
        return dimensions


class BenchmarkSeries(BenchmarkSeriesLabel):
    unit: Literal["ns", "bytes", "count", "ratio"]
    measurement_clock: Literal[
        "host_monotonic", "cuda_event", "hip_event", "device_event", "unknown"
    ]
    synchronization: Literal[
        "not_required",
        "device_synchronize",
        "event_synchronize",
        "stream_synchronize",
        "none",
        "unknown",
    ]
    scope: Literal["process", "thread", "operator", "device", "workload"] = "workload"
    phase: Annotated[str, StringConstraints(max_length=100)] | None = "steady_state"
    intra_op_threads: Annotated[StrictInt, Field(gt=0)] | None = None
    loop_count: Annotated[int, Field(gt=0)] | None = None
    worker_id: Annotated[str, StringConstraints(max_length=200)] | None = None
    worker_run_index: Annotated[int, Field(ge=0)] | None = None
    trial_id: Annotated[str, StringConstraints(max_length=200)] | None = None
    block_id: Annotated[str, StringConstraints(max_length=200)] | None = None
    variant_id: Annotated[str, StringConstraints(max_length=200)] | None = None
    order_in_block: Annotated[int, Field(ge=0)] | None = None
    device: BenchmarkDevice | None = None
    warmups: Annotated[tuple[SampleValue, ...], Field(max_length=1_000_000)] = ()
    samples: Annotated[tuple[SampleValue, ...], Field(min_length=1, max_length=1_000_000)]

    @field_validator("warmups", "samples")
    @classmethod
    def finite_values(cls, values: tuple[SampleValue, ...]) -> tuple[SampleValue, ...]:
        if any(isinstance(value, float) and not math.isfinite(value) for value in values):
            raise ValueError("benchmark samples must be finite")
        return values

    @model_validator(mode="after")
    def values_match_unit(self) -> BenchmarkSeries:
        values = (*self.warmups, *self.samples)
        if self.unit in {"ns", "bytes", "count"} and any(
            not isinstance(value, int) for value in values
        ):
            raise ValueError(f"{self.unit} samples require exact integer values")
        return self


class BenchmarkSamplesV1(ContractModel):
    schema_version: Literal["flameox.benchmark-samples.v1"]
    producer: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    producer_version: Annotated[str, StringConstraints(max_length=200)] | None = None
    benchmarks: Annotated[tuple[BenchmarkSeries, ...], Field(min_length=1, max_length=1_000)]

    @classmethod
    def read_file(cls, path: Path) -> Self:
        """Reject ambiguous native evidence before import or append."""
        with path.open(encoding="utf-8") as stream:
            try:
                document = json.load(stream, object_pairs_hook=unique_json_object)
            except RecursionError as error:
                raise ValueError("benchmark sample document exceeds JSON nesting limits") from error
        return cls.model_validate(document)

    @model_validator(mode="after")
    def metric_names_do_not_mix_timing_semantics(self) -> BenchmarkSamplesV1:
        semantics_by_name: dict[str, tuple[str, str, str]] = {}
        for series in self.benchmarks:
            semantics = (series.unit, series.measurement_clock, series.synchronization)
            prior = semantics_by_name.setdefault(series.name, semantics)
            if prior != semantics:
                raise ValueError(
                    "a benchmark metric name cannot mix timing clocks or synchronization"
                )
        return self
