"""Typed direct-tool arguments projected from runtime-owned contracts."""

from __future__ import annotations

import re
from datetime import datetime
from types import GenericAlias
from typing import Annotated, Any, Literal, cast

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationInfo,
    WithJsonSchema,
    create_model,
    field_validator,
    model_validator,
)

from flameox.evidence_query import creation_bounds_reversed
from flameox.providers.availability import MANAGED_PROVIDER_EXTRAS, SYSTEM_PROVIDER_GUIDANCE
from flameox.runtime_contracts import (
    LOWERCASE_SHA256_PATTERN,
    MAX_ROWS,
    DirectTarget,
    EvidenceSource,
    ExperimentDesign,
    Operation,
    PathSource,
    RequestLimits,
    StrictModel,
    compatible_capture_providers,
    normalize_source_kind,
)

PREPARABLE_PROVIDER_IDS = tuple(sorted(MANAGED_PROVIDER_EXTRAS | SYSTEM_PROVIDER_GUIDANCE))


def literal_type(values: tuple[str, ...]) -> Any:
    """Construct the same Literal used by validation and JSON Schema."""
    return Literal.__getitem__(values)


def _preparable_provider(value: str) -> str:
    if value not in PREPARABLE_PROVIDER_IDS:
        raise ValueError(f"unknown provider; accepted values: {', '.join(PREPARABLE_PROVIDER_IDS)}")
    return value


PreparableProviderId = Annotated[
    str,
    AfterValidator(_preparable_provider),
    Field(json_schema_extra={"enum": PREPARABLE_PROVIDER_IDS}),
]


class McpEvidenceSource(EvidenceSource):
    kind: Literal["evidence"] = "evidence"


McpSource = Annotated[
    PathSource | McpEvidenceSource,
    Field(discriminator="kind"),
    BeforeValidator(normalize_source_kind),
]


class EvidenceArguments(StrictModel):
    limits: RequestLimits | None = Field(
        default=None,
        description="Lower analysis, decoder, output and provenance limits for this request. "
        "Omitted fields inherit server policy; requests cannot raise server limits.",
    )
    page_size: int | None = Field(
        default=None,
        ge=1,
        le=MAX_ROWS,
        description="Rows per page; omit to inherit limits.max_rows or the server default. "
        "If both page_size and limits.max_rows are supplied, they must agree.",
    )

    @model_validator(mode="after")
    def consistent_page_size(self) -> EvidenceArguments:
        if (
            self.page_size is not None
            and self.limits is not None
            and "max_rows" in self.limits.model_fields_set
            and self.page_size != self.limits.max_rows
        ):
            raise ValueError("page_size and limits.max_rows must agree when both are supplied")
        return self

    def request_limits(self) -> RequestLimits:
        limits = self.limits.model_copy(deep=True) if self.limits is not None else RequestLimits()
        if self.page_size is not None:
            limits.max_rows = self.page_size
        return limits


class AnalysisArguments(EvidenceArguments):
    sources: list[McpSource] = Field(
        description="Ordered native paths or preserved evidence sources."
    )
    continuation: str | None = Field(
        default=None, description="Opaque continuation from next_page; copy its complete call."
    )


class CaptureArguments(EvidenceArguments):
    target: DirectTarget = Field(
        description="Explicit argv and absolute cwd for workload execution."
    )
    provider: StrictModel = Field(description="Collector and its typed settings.")
    preserve: bool = Field(
        default=False, description="Publish native artifacts as immutable evidence."
    )


def analysis_arguments(spec: Operation) -> type[AnalysisArguments]:
    """Expose operation options as fields while retaining their validators."""
    path_model = create_model(
        _model_name(spec.name, "PathSource"),
        __base__=PathSource,
        format=(
            literal_type(spec.formats) | None,
            Field(default=None, description="Native format; omit for unambiguous detection."),
        ),
    )
    source_type = cast(Any, Annotated)[
        path_model | McpEvidenceSource,
        Field(discriminator="kind"),
        BeforeValidator(normalize_source_kind),
    ]
    model = create_model(
        _model_name(spec.name, "Analysis"),
        __base__=cast(tuple[type[BaseModel], ...], (spec.model, AnalysisArguments)),
        __config__=ConfigDict(json_schema_extra={"examples": [analysis_example(spec)]}),
        sources=(
            GenericAlias(list, source_type),
            Field(
                description=f"Ordered artifacts in these formats: {', '.join(spec.formats)}.",
                min_length=spec.minimum_sources,
                max_length=spec.maximum_sources,
                json_schema_extra={
                    "if": {"minItems": 2},
                    "then": {
                        "items": {
                            "properties": {"format": {"enum": [spec.multiple_source_format, None]}}
                        }
                    },
                }
                if spec.multiple_source_format is not None
                else None,
            ),
        ),
    )

    return cast(type[AnalysisArguments], model)


def capture_arguments(spec: Operation) -> type[CaptureArguments]:
    """Advertise only compatible collectors, including their exact typed fields."""
    providers: Any = None
    for contract in compatible_capture_providers(spec):
        provider_model = create_model(
            _model_name(contract.id, "Collector"),
            __base__=contract.argument_model,
            kind=(
                literal_type((contract.id,)),
                Field(description=f"Captures {contract.artifact_description}."),
            ),
        )
        providers = provider_model if providers is None else providers | provider_model
    fields: dict[str, Any] = {
        "provider": (providers, Field(discriminator="kind", description="Compatible collector.")),
    }
    if spec.supports_experiments:
        fields["experiment"] = (
            ExperimentDesign | None,
            Field(
                default=None, description="Randomized paired experiment; omit for one execution."
            ),
        )
    model = create_model(
        _model_name(spec.name, "Capture"),
        __base__=cast(tuple[type[BaseModel], ...], (spec.model, CaptureArguments)),
        __config__=ConfigDict(json_schema_extra={"examples": [capture_example(spec)]}),
        **fields,
    )

    return cast(type[CaptureArguments], model)


def option_example(spec: Operation) -> dict[str, Any]:
    example = dict(spec.model.model_json_schema().get("examples", [{}])[0])
    spec.model.model_validate(example)
    return example


def analysis_example(spec: Operation) -> dict[str, Any]:
    format_name = spec.formats[0]
    return {
        **option_example(spec),
        "sources": [
            {"path": f"/absolute/path/artifact-{index + 1}.{format_name}", "format": format_name}
            for index in range(spec.minimum_sources)
        ],
    }


def capture_example(spec: Operation) -> dict[str, Any]:
    # pyperf command times one invocation and cannot supply an elements sweep.
    providers = compatible_capture_providers(spec)
    provider = (
        next(item for item in providers if item.id == "benchmark-samples")
        if spec.name == "analyze_benchmark_scaling"
        else providers[0]
    )
    executable = "node" if provider.id.startswith("node-") else "python"
    workload = "workload.js" if executable == "node" else "workload.py"
    argv = (
        [executable, "-m", "pytest", "test_workload.py"]
        if provider.id == "pytest"
        else [executable, workload]
    )
    return {
        **option_example(spec),
        "target": {"argv": argv, "cwd": "/absolute/workdir"},
        "provider": {"kind": provider.id},
    }


def _model_name(identity: str, suffix: str) -> str:
    return "".join(word.title() for word in identity.replace("-", ".").split(".")) + suffix


class PrepareProvidersArguments(StrictModel):
    provider_ids: list[PreparableProviderId] = Field(
        description="Provider IDs to prepare together in one environment.",
        min_length=1,
        max_length=16,
    )
    timeout_seconds: int = Field(default=1_800, ge=1, le=3_600)


class InspectEvidenceArguments(StrictModel):
    evidence_id: str = Field(pattern=LOWERCASE_SHA256_PATTERN)


class PreserveArguments(StrictModel):
    analysis_id: str = Field(pattern=LOWERCASE_SHA256_PATTERN)


class RescueArguments(PreserveArguments):
    destination: str = Field(
        min_length=1,
        max_length=4096,
        pattern=r"^[^\x00]*$",
        description="Agent-selected absolute path for a distinct new evidence directory.",
    )


_RFC3339 = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt]"
    r"[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6}0*)?(?:[Zz]|[+-][0-9]{2}:[0-9]{2})$"
)


def _require_query_timestamp(value: object) -> object:
    if isinstance(value, datetime) or (isinstance(value, str) and re.fullmatch(_RFC3339, value)):
        return value
    raise ValueError(
        "Expected a timezone-aware RFC3339 timestamp exactly representable in microseconds"
    )


_QueryTimestamp = Annotated[
    AwareDatetime,
    BeforeValidator(_require_query_timestamp),
    WithJsonSchema(
        {"type": "string", "format": "date-time", "pattern": _RFC3339}, mode="validation"
    ),
]


class QueryArguments(StrictModel):
    evidence_kind: str | None = None
    operation: str | None = Field(
        default=None,
        min_length=1,
        max_length=160,
        description="Task name that produced the preserved evidence.",
    )
    provider_id: str | None = Field(
        default=None,
        description=(
            "Analysis provider ID, or the capture collector ID recorded in capture evidence."
        ),
    )
    input_sha256: str | None = Field(default=None, pattern=LOWERCASE_SHA256_PATTERN)
    created_after: _QueryTimestamp | None = Field(
        default=None, description="Inclusive lower creation bound as a timezone-aware RFC3339 date."
    )
    created_before: _QueryTimestamp | None = Field(
        default=None, description="Inclusive upper creation bound as a timezone-aware RFC3339 date."
    )
    page_size: int = Field(default=50, ge=1, le=200)
    cursor: str | None = None

    @field_validator("created_before")
    @classmethod
    def ordered_creation_bounds(
        cls, value: datetime | None, info: ValidationInfo
    ) -> datetime | None:
        after = info.data.get("created_after")
        if creation_bounds_reversed(after, value):
            raise ValueError("created_before must not precede created_after")
        return value
