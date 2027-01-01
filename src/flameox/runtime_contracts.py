from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    field_serializer,
    field_validator,
    model_validator,
)

from flameox.benchmark_samples import RESERVED_DIMENSIONS, is_reserved_dimension
from flameox.environment_policy import blocked_environment_override, is_valid_environment_entry

MAX_INPUTS = 32
MAX_CAPTURE_ENVIRONMENT_ENTRIES = 32
MAX_ROWS = 1_000
MAX_SAFE_JSON_INTEGER = 2**53 - 1
LOWERCASE_SHA256_PATTERN = r"^[0-9a-f]{64}$"
SEMANTIC_ORACLE_STDOUT_ENV = "FLAMEOX_CAPTURE_STDOUT"
SEMANTIC_ORACLE_STDERR_ENV = "FLAMEOX_CAPTURE_STDERR"


class RuntimeFailure(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
        remediation: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.details = code, message, dict(details or {})
        self.retryable = retryable
        self.remediation = remediation


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _valid_argv(value: list[str]) -> list[str]:
    if not value[0]:
        raise ValueError("argv[0] must identify an executable")
    return value


def _argv_schema(schema: dict[str, Any]) -> None:
    schema["prefixItems"] = [{**schema["items"], "minLength": 1}]


type Argument = Annotated[str, Field(max_length=16_384, pattern=r"^[^\x00]*$")]
type Argv = Annotated[
    list[Argument],
    Field(min_length=1, json_schema_extra=_argv_schema),
    AfterValidator(_valid_argv),
]


class PathSource(StrictModel):
    kind: Literal["path"] = "path"
    path: str = Field(
        description="Path to the native artifact or artifact directory.",
        min_length=1,
        max_length=4096,
        pattern=r"^[^\x00]*$",
    )
    format: str | None = Field(
        default=None,
        description="Explicit artifact format; omit to detect it from the artifact.",
        min_length=1,
        max_length=80,
    )
    producer: str | None = Field(
        default=None,
        description="Optional producer identity used to interpret otherwise ambiguous formats.",
        min_length=1,
        max_length=80,
    )
    expected_sha256: str | None = Field(
        default=None,
        description="Expected lowercase SHA-256 digest; analysis fails if the artifact differs.",
        pattern=LOWERCASE_SHA256_PATTERN,
    )


class EvidenceSource(StrictModel):
    kind: Literal["evidence"]
    evidence_id: str = Field(
        description="Identifier of previously preserved immutable evidence.",
        pattern=LOWERCASE_SHA256_PATTERN,
    )
    artifact_selector: str | None = Field(
        default=None,
        description=(
            "Opaque selector from inspect_evidence. Omit to use the sole recorded analysis input."
        ),
        pattern=LOWERCASE_SHA256_PATTERN,
    )


def normalize_source_kind(value: Any) -> Any:
    """Select the source kind from its identity when the discriminator is omitted.

    An explicit ``kind`` is left untouched, so unknown values keep failing validation.
    """
    if isinstance(value, Mapping) and "kind" not in value:
        value = dict(value)
        value["kind"] = "evidence" if "evidence_id" in value else "path"
    return value


Source = Annotated[
    PathSource | EvidenceSource,
    Field(discriminator="kind"),
    BeforeValidator(normalize_source_kind),
]


def _integral_json_number(value: object) -> object:
    # JSON Schema integers include 2.0. Let strict model validation reject other scalar types.
    return int(value) if isinstance(value, float) and value.is_integer() else value


_JsonInteger = Annotated[int, BeforeValidator(_integral_json_number)]
_OptionalJsonInteger = Annotated[int | None, BeforeValidator(_integral_json_number)]


class EmptyArguments(StrictModel):
    pass


class BenchmarkSummaryArguments(StrictModel):
    nvbench_series: Literal["sample_times", "sample_freqs"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="NVBench only. Select times or frequencies before applying nvbench_offset.",
    )
    nvbench_offset: _OptionalJsonInteger = Field(
        default=None,
        exclude_if=lambda value: value is None,
        ge=0,
        le=MAX_SAFE_JSON_INTEGER,
        description=(
            "NVBench only. Start a new bounded summary at this zero-based sample across "
            "inputs in native order. Follow ordinary pages before using next_nvbench_offset."
        ),
    )

    def validate_formats(self, formats: Iterable[str]) -> None:
        if (self.nvbench_offset is not None or self.nvbench_series is not None) and any(
            fmt != "nvbench" for fmt in formats
        ):
            raise RuntimeFailure(
                "INVALID_INPUT", "NVBench series and offset require NVBench inputs only."
            )


class PreviewArguments(StrictModel):
    text_fragment_chars: _OptionalJsonInteger = Field(
        default=None,
        description=(
            "For text files only, return bounded fragments of this many decoded characters "
            "instead of whole lines. Enables recovery of oversized log lines; offset and "
            "continuations count fragment rows. Text retains LF delimiters and uses UTF-8 "
            "replacement decoding; these are not native-byte offsets."
        ),
        ge=1,
        le=4096,
    )
    offset: _JsonInteger = Field(
        default=0,
        description=(
            "Zero-based logical row offset: text lines, JSONL records, CSV data records, "
            "Parquet records, or projected JSON entries. With text_fragment_chars, counts "
            "text fragments instead. Continuations advance in the same unit."
        ),
        ge=0,
        le=MAX_SAFE_JSON_INTEGER,
    )


PstatsMetric = Literal[
    "self_time_seconds",
    "cumulative_time_seconds",
    "total_calls",
    "primitive_calls",
]


class CpuHotspotArguments(StrictModel):
    metric: PstatsMetric | None = Field(
        default=None,
        description=(
            "Ranking metric for pstats artifacts; omit for self_time_seconds. Other CPU formats "
            "use their native fixed weight metric."
        ),
    )

    def validate_formats(self, formats: Iterable[str]) -> None:
        if self.metric is not None and any(format_name != "pstats" for format_name in formats):
            raise RuntimeFailure(
                "INVALID_INPUT",
                "rank_cpu_hotspots metric selection is supported only for pstats artifacts",
                details={
                    "operation": "rank_cpu_hotspots",
                    "option": "metric",
                    "supported_formats": ["pstats"],
                },
                remediation=(
                    "Omit metric to use the native fixed-weight metric for this CPU format.",
                ),
            )


class CpuCallGraphArguments(StrictModel):
    function: str | None = Field(
        default=None,
        description="Bound edges to function or file identities containing this text.",
        min_length=1,
        max_length=200,
    )
    direction: Literal["callers", "callees", "both"] = Field(
        default="both",
        description="Return callers of, callees from, or all edges touching the function filter.",
    )


class ScalingArguments(StrictModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"input_dimension": "elements"}]})

    input_dimension: str = Field(
        description="Numeric benchmark dimension used as the scaling input axis.",
        min_length=1,
        max_length=120,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$",
    )
    metric: str | None = Field(
        default=None,
        description="Benchmark series to analyze; omit to analyze every compatible series.",
        min_length=1,
        max_length=200,
    )


type PathSelector = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\u0000]+$")]


class StaticArguments(StrictModel):
    source_root: str | None = Field(
        default=None,
        description=(
            "Absolute source-tree root for SARIF location normalization and path filters; "
            "does not read source contents. Set when the report is exported elsewhere."
        ),
        min_length=1,
        max_length=4096,
    )
    include_paths: list[PathSelector] = Field(
        default_factory=list,
        description="Path patterns eligible for static analysis.",
        max_length=128,
    )
    exclude_paths: list[PathSelector] = Field(
        default_factory=list,
        description="Path patterns excluded after includes are applied.",
        max_length=128,
    )

    @field_validator("source_root")
    @classmethod
    def absolute_source_root(cls, value: str | None) -> str | None:
        if value is not None and ("\x00" in value or not Path(value).is_absolute()):
            raise ValueError("source_root must be an absolute path without NUL")
        return value


_WINDOW_INTEGER_MAX = 2**63 - 1
_WINDOW_INTEGER_MAX_TEXT = str(_WINDOW_INTEGER_MAX)
# Decimal alternatives express the same signed 64-bit ceiling to JSON Schema clients.
_WINDOW_DECIMAL_PATTERN = (
    r"^(?:0|[1-9][0-9]{0,17}|"
    + "|".join(
        f"{_WINDOW_INTEGER_MAX_TEXT[:index]}[{int(index == 0)}-{int(digit) - 1}]"
        f"[0-9]{{{len(_WINDOW_INTEGER_MAX_TEXT) - index - 1}}}"
        for index, digit in enumerate(_WINDOW_INTEGER_MAX_TEXT)
        if int(digit) > int(index == 0)
    )
    + f"|{_WINDOW_INTEGER_MAX_TEXT})$"
)
type _WindowDecimal = Annotated[
    str,
    Field(
        pattern=_WINDOW_DECIMAL_PATTERN,
        json_schema_extra={"allOf": [{"not": {"pattern": "[^0-9]"}}]},
    ),
]
type _PositiveWindowDecimal = Annotated[
    _WindowDecimal, Field(json_schema_extra={"not": {"const": "0"}})
]


def _window_integer(value: Any) -> int:
    if type(value) is int:
        return value
    if type(value) is float and value.is_integer() and abs(value) <= MAX_SAFE_JSON_INTEGER:
        return int(value)
    if (
        isinstance(value, str)
        and value.isascii()
        and value.isdecimal()
        and (value == "0" or not value.startswith("0"))
        and len(value) <= len(_WINDOW_INTEGER_MAX_TEXT)
    ):
        return int(value)
    raise ValueError("window bounds require exact integers or canonical decimal strings")


class WindowArguments(StrictModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"start_ns": 0, "end_ns": 1_000_000}]}
    )

    start_ns: Annotated[
        int,
        BeforeValidator(
            _window_integer,
            json_schema_input_type=Annotated[int, Field(ge=0, le=_WINDOW_INTEGER_MAX)]
            | _WindowDecimal,
        ),
    ] = Field(
        description="Inclusive trace-window start in nanoseconds; exact decimal strings accepted.",
        ge=0,
        le=_WINDOW_INTEGER_MAX,
    )
    end_ns: Annotated[
        int,
        BeforeValidator(
            _window_integer,
            json_schema_input_type=Annotated[int, Field(gt=0, le=_WINDOW_INTEGER_MAX)]
            | _PositiveWindowDecimal,
        ),
    ] = Field(
        description="Exclusive trace-window end in nanoseconds; exact decimal strings accepted.",
        gt=0,
        le=_WINDOW_INTEGER_MAX,
    )

    @field_serializer("start_ns", "end_ns", when_used="json")
    def canonical_bound(self, value: int) -> int | str:
        return str(value) if value > MAX_SAFE_JSON_INTEGER else value

    @model_validator(mode="after")
    def ordered(self) -> WindowArguments:
        if self.end_ns <= self.start_ns:
            raise ValueError("end_ns must be greater than start_ns")
        return self


class CompareArguments(StrictModel):
    metric: str | None = Field(
        default=None,
        description="Metric to compare; omit for the operation's default metric.",
        min_length=1,
        max_length=120,
    )
    baseline_index: _JsonInteger = Field(
        default=0,
        description="Zero-based source index used as the comparison baseline.",
        ge=0,
        le=31,
    )


type PairedName = Annotated[
    str, Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
]


class PairedMetricArguments(StrictModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "metric": "latency",
                    "unit": "ns",
                    "direction": "lower",
                    "work_counters": ["completed"],
                    "block_ids": ["a", "b", "c"],
                }
            ]
        }
    )

    metric: PairedName = Field(description="One native benchmark series name.")
    unit: Literal["ns", "bytes", "count", "ratio"] = Field(
        description="Required native unit for both variants."
    )
    direction: Literal["lower", "higher"] = Field(
        description="Which direction means improvement for this metric."
    )
    work_counters: list[PairedName] = Field(
        description="Matching decimal work dimensions. At least one must be positive per block.",
        min_length=1,
        max_length=32,
        json_schema_extra={
            "uniqueItems": True,
            "not": {
                "contains": {
                    "anyOf": [{"enum": list(RESERVED_DIMENSIONS)}, {"pattern": r"^device\."}]
                }
            },
        },
    )
    block_ids: list[PairedName] = Field(
        description="Planned block IDs. Include failed and missing trials.",
        min_length=1,
        max_length=1000,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("work_counters")
    @classmethod
    def user_dimensions(cls, names: list[str]) -> list[str]:
        if any(is_reserved_dimension(name) for name in names):
            raise ValueError("Reserved native dimensions cannot declare work.")
        return names

    @field_validator("block_ids", "work_counters")
    @classmethod
    def distinct_names(cls, names: list[str]) -> list[str]:
        if len(set(names)) != len(names):
            raise ValueError("Names must be unique.")
        return names


class InferenceCompareArguments(CompareArguments):
    allow_heterogeneous: bool = Field(
        default=False,
        description=(
            "Permit a numeric ratio across known-different inference identities and label it "
            "heterogeneous exploratory evidence."
        ),
    )


ArgumentModel = type[
    EmptyArguments
    | BenchmarkSummaryArguments
    | PreviewArguments
    | CpuHotspotArguments
    | CpuCallGraphArguments
    | ScalingArguments
    | StaticArguments
    | WindowArguments
    | CompareArguments
    | PairedMetricArguments
    | InferenceCompareArguments
]


class RequestLimits(StrictModel):
    max_rows: _JsonInteger = Field(
        default=100, description="Maximum evidence rows returned on this page.", ge=1, le=MAX_ROWS
    )
    max_input_bytes: _JsonInteger = Field(
        default=1024**3,
        description="Maximum total bytes read from source artifacts.",
        ge=1024,
        le=1024**3,
    )
    max_input_files: _JsonInteger = Field(
        default=4096, description="Maximum files traversed across source artifacts.", ge=1, le=4096
    )
    timeout_seconds: float = Field(
        default=300,
        description="Maximum time for each conversion or analysis worker; not the capture target.",
        gt=0,
        le=3600,
    )
    max_output_bytes: _JsonInteger = Field(
        default=16 * 1024 * 1024,
        description="Maximum output bytes from each bounded process or generated artifact.",
        ge=1024,
        le=64 * 1024 * 1024,
    )
    max_memory_bytes: _JsonInteger = Field(
        default=1024**3,
        description="Maximum RSS for each analysis worker tree; not the capture target.",
        ge=16 * 1024 * 1024,
        le=16 * 1024**3,
    )
    max_provenance_bytes: _JsonInteger = Field(
        default=16 * 1024 * 1024,
        description="Maximum captured execution metadata retained for preservation, in bytes.",
        ge=4 * 1024,
        le=64 * 1024 * 1024,
    )

    @classmethod
    def startup_snapshot(cls, limits: RequestLimits | None) -> RequestLimits:
        """Capture and validate every effective ceiling at the owner's startup boundary."""
        return cls.model_validate(
            limits.model_dump(exclude_unset=True) if limits is not None else {}
        )

    def lowered_against(self, startup: RequestLimits) -> RequestLimits:
        ceilings = startup.model_dump()
        overrides = self.model_dump(exclude_unset=True)
        exceeded = {
            name: ceilings[name] for name, value in overrides.items() if value > ceilings[name]
        }
        if exceeded:
            first = next(iter(exceeded))
            adjustments = " and ".join(f"limits.{name}={value}" for name, value in exceeded.items())
            raise RuntimeFailure(
                "LIMIT_EXCEEDED",
                f"{first} cannot raise the server limit",
                details={
                    "field": first,
                    "requested": overrides[first],
                    "effective_ceiling": ceilings[first],
                    "scope": "request_limit",
                    "mutability": "lower_only",
                    "safe_retry": exceeded,
                    "recovery": {"action": "restart_reconnect", "startup_setting": first},
                },
                remediation=(
                    f"Retry with {adjustments}. To raise the server ceiling, "
                    "restart or reconnect Flameox with the desired --limits setting.",
                ),
            )
        return RequestLimits.model_validate(ceilings | overrides)


class WorkloadBudget(StrictModel):
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        le=86_400,
        description=(
            "Optional wall-time budget per target or semantic-oracle invocation, in seconds. "
            "Omitted or null means no Flameox workload deadline; cancellation still applies."
        ),
    )
    max_memory_bytes: _OptionalJsonInteger = Field(
        default=None,
        gt=0,
        le=2**53 - 1,
        description=(
            "Optional sampled RSS ceiling for the capture process tree, including its collector. "
            "Also applies separately to each semantic oracle. Omitted or null means no RSS cap. "
            "This is best-effort observation, not an operating-system memory quota."
        ),
    )


def _valid_environment(value: dict[str, str]) -> dict[str, str]:
    if any(
        len(key) > 256 or len(item) > 8192 or not is_valid_environment_entry(key, item)
        for key, item in value.items()
    ):
        raise ValueError("environment overrides must be bounded UTF-8 names and values")
    blocked = blocked_environment_override(value)
    if blocked is not None:
        raise ValueError("an environment override name is blocked by policy")
    return value


_CaptureEnvironment = Annotated[
    dict[str, str],
    Field(max_length=MAX_CAPTURE_ENVIRONMENT_ENTRIES),
    AfterValidator(_valid_environment),
]


class DirectTarget(StrictModel):
    budget: WorkloadBudget = Field(
        default_factory=WorkloadBudget,
        description="Optional workload time and memory budgets, independent of analysis limits.",
    )
    console_output: Literal["diagnostics", "full"] = Field(
        default="diagnostics",
        description=(
            "Keep bounded in-memory console diagnostics with omission counts by default. "
            "Select full for disk-backed console retention. Process-output evidence and "
            "semantic-oracle inputs always retain full output; preservation alone does not."
        ),
    )
    argv: Argv = Field(
        description="Executable and arguments passed directly without a shell.",
        max_length=256,
    )
    cwd: str = Field(
        description="Existing absolute directory in which to execute the target.",
        min_length=1,
        max_length=4_096,
        pattern=r"^[^\x00]*$",
    )
    environment: _CaptureEnvironment = Field(
        default_factory=dict,
        description=(
            "Variables added to Flameox's minimal allowlisted environment (normally PATH); "
            "credential names and sensitive loader overrides are rejected."
        ),
    )

    @field_validator("cwd")
    @classmethod
    def absolute_cwd(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("cwd must be an absolute path")
        return value


class CaptureTarget(DirectTarget):
    provider_id: str = Field(min_length=1, max_length=80)
    capture_arguments: dict[str, Any] = Field(default_factory=dict)
    analysis_arguments: dict[str, Any] = Field(default_factory=dict)


# pyperf strips Python whitespace from names. Spell out that set so JSON Schema
# validators in other languages enforce the same boundary.
_PYPERF_WHITESPACE = (
    r"\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
)
# pyperf re-emits --name and its value as separate worker arguments. An
# option-like token is consumed as a flag, even if the manager used --name=...
_PYPERF_INVALID_NAME = (
    rf"[\u0000\r\n]|^[{_PYPERF_WHITESPACE}]|[{_PYPERF_WHITESPACE}]$"
    r"|^-(?![0-9]+$|[0-9]*\.[0-9]+$)[^ ]+$"
)


class PyperfCaptureArguments(StrictModel):
    processes: _JsonInteger = Field(
        default=1, description="Number of worker processes used by pyperf.", ge=1, le=32
    )
    values: _JsonInteger = Field(
        default=3, description="Measured values collected per pyperf process.", ge=1, le=100
    )
    warmups: _JsonInteger = Field(
        default=1, description="Warmup values collected per pyperf process.", ge=0, le=100
    )
    loops: _JsonInteger = Field(
        default=0,
        description="Each loop times a fresh process including startup. Zero enables calibration. "
        "Use benchmark-samples for in-process accelerator timing.",
        ge=0,
        le=1_000_000_000,
    )
    min_time: float = Field(
        default=0.1, description="Minimum duration of each pyperf value in seconds.", gt=0, le=60
    )
    name: str = Field(
        default="command",
        description="Single-line benchmark label without outer whitespace or option-like tokens.",
        min_length=1,
        max_length=120,
        json_schema_extra={"not": {"pattern": _PYPERF_INVALID_NAME}},
    )

    @field_validator("name")
    @classmethod
    def native_benchmark_name(cls, value: str) -> str:
        if re.search(_PYPERF_INVALID_NAME, value):
            raise ValueError(
                "Use a single-line, trim-stable pyperf label that does not look like an option"
            )
        return value


class PySpyCaptureArguments(StrictModel):
    rate: _JsonInteger = Field(
        default=100, description="Sampling frequency in samples per second.", ge=1, le=1_000
    )
    gil: bool = Field(
        default=False, description="Include only threads currently holding the Python GIL."
    )
    native: bool = Field(
        default=False, description="Include native extension frames when supported."
    )
    subprocesses: bool = Field(
        default=False,
        description="Monitor newly created Python child processes and preserve process markers.",
    )


class PerfCaptureArguments(StrictModel):
    frequency: _JsonInteger = Field(
        default=99, description="Sampling frequency in samples per second.", ge=1, le=1_000
    )
    call_graph: Literal["dwarf", "fp"] = Field(
        default="dwarf", description="Call-graph unwinding mode: DWARF metadata or frame pointers."
    )


class MemrayCaptureArguments(StrictModel):
    native: bool = Field(
        default=False, description="Track native allocations and include native stack frames."
    )


class ComputeSanitizerCaptureArguments(StrictModel):
    tool: Literal["memcheck", "racecheck", "initcheck", "synccheck"] = Field(
        default="memcheck", description="Compute Sanitizer analysis tool to run."
    )


def _default_nsys_traces() -> list[Literal["cuda", "nvtx", "osrt", "cublas", "cudnn"]]:
    return ["cuda", "nvtx", "osrt"]


class NsightSystemsCaptureArguments(StrictModel):
    trace: list[Literal["cuda", "nvtx", "osrt", "cublas", "cudnn"]] = Field(
        default_factory=_default_nsys_traces,
        description="Nsight Systems trace domains to collect.",
        min_length=1,
        max_length=5,
    )


class NsightComputeCaptureArguments(StrictModel):
    replay_mode: Literal["kernel", "application", "range"] = Field(
        default="kernel", description="Nsight Compute replay mode."
    )
    launch_skip: _JsonInteger = Field(
        default=0,
        description="Matching kernel launches to skip before profiling.",
        ge=0,
        le=1_000_000,
    )
    launch_count: _JsonInteger = Field(
        default=1, description="Matching kernel launches to profile.", ge=1, le=1_000_000
    )
    section: list[Annotated[str, Field(min_length=1, max_length=200, pattern=r"^[^\u0000]+$")]] = (
        Field(
            default_factory=list,
            description="Nsight Compute section identifiers; empty uses its default section set.",
            max_length=32,
        )
    )


def _rocprof_domain_schema(schema: dict[str, Any]) -> None:
    domains = RocprofCaptureArguments.model_fields
    schema["not"] = {
        "required": [name for name, field in domains.items() if field.default is True],
        "properties": {name: {"const": False} for name in domains},
    }


class RocprofCaptureArguments(StrictModel):
    model_config = ConfigDict(json_schema_extra=_rocprof_domain_schema)

    hip_trace: bool = Field(default=False, description="Collect HIP API events.")
    kernel_trace: bool = Field(default=True, description="Collect kernel dispatch events.")
    memory_copy_trace: bool = Field(default=False, description="Collect memory-copy events.")
    memory_allocation_trace: bool = Field(
        default=False, description="Collect memory-allocation events."
    )
    scratch_memory_trace: bool = Field(default=False, description="Collect scratch-memory events.")
    marker_trace: bool = Field(default=False, description="Collect marker events.")

    @property
    def enabled_domains(self) -> tuple[str, ...]:
        return tuple(name for name in RocprofCaptureArguments.model_fields if getattr(self, name))

    @model_validator(mode="after")
    def at_least_one_domain(self) -> RocprofCaptureArguments:
        if not self.enabled_domains:
            raise ValueError("at least one ROCprof trace domain must be enabled")
        return self


class XctraceCaptureArguments(StrictModel):
    template: Literal["Metal System Trace", "Time Profiler"] = Field(
        default="Metal System Trace", description="Instruments recording template."
    )


def _default_torch_activities() -> list[Literal["cpu", "cuda", "cuda_if_available"]]:
    return ["cpu"]


class TorchProfilerCaptureArguments(StrictModel):
    activities: list[Literal["cpu", "cuda", "cuda_if_available"]] = Field(
        default_factory=_default_torch_activities,
        description="Profiler activities. cuda_if_available uses CPU when CUDA is unavailable.",
        min_length=1,
        max_length=2,
    )
    wait: _JsonInteger = Field(
        default=0, description="Profiler schedule steps to wait per cycle.", ge=0, le=10_000
    )
    warmup: _JsonInteger = Field(
        default=1, description="Profiler schedule warmup steps per cycle.", ge=0, le=10_000
    )
    active: _JsonInteger = Field(
        default=1, description="Profiler schedule recording steps per cycle.", ge=1, le=10_000
    )
    skip_first: _JsonInteger = Field(
        default=0, description="Initial target steps skipped before the schedule.", ge=0, le=10_000
    )
    record_shapes: bool = Field(default=False, description="Record operator input shapes.")
    profile_memory: bool = Field(
        default=False, description="Record tensor allocation and deallocation events."
    )
    with_stack: bool = Field(default=False, description="Record source stacks when supported.")
    with_flops: bool = Field(default=False, description="Estimate supported operator FLOPs.")
    with_modules: bool = Field(default=False, description="Record module hierarchy when supported.")


class CoverageCaptureArguments(StrictModel):
    branch: bool = Field(default=False, description="Measure branch as well as statement coverage.")
    source: list[PathSelector] = Field(
        default_factory=list, description="coverage.py source selectors to measure.", max_length=64
    )
    include: list[PathSelector] = Field(
        default_factory=list, description="coverage.py file patterns to include.", max_length=64
    )
    omit: list[PathSelector] = Field(
        default_factory=list, description="coverage.py file patterns to omit.", max_length=64
    )


class TorchBenchmarkRuntimeArguments(StrictModel):
    min_run_time_seconds: float = Field(
        default=0.2,
        description="Minimum adaptive timing duration per sample in seconds.",
        gt=0,
        le=60,
    )
    max_samples: _JsonInteger = Field(
        default=100, description="Maximum raw timing samples to retain.", ge=1, le=1_000
    )
    num_threads: _JsonInteger = Field(
        default=1, description="PyTorch intra-op threads used by the benchmark.", ge=1, le=256
    )
    cuda_event_timing: bool = Field(
        default=False,
        description=(
            "Record CUDA or HIP events on the current stream. Join other streams before "
            "the callable returns to include their work in the interval."
        ),
    )


class BenchmarkSamplesCaptureArguments(StrictModel):
    torch_benchmark: TorchBenchmarkRuntimeArguments | None = Field(
        default=None,
        description="Configure calls to flameox.sdk.torch_benchmark() in the workload.",
    )


type CaptureArguments = (
    EmptyArguments
    | PyperfCaptureArguments
    | PySpyCaptureArguments
    | PerfCaptureArguments
    | MemrayCaptureArguments
    | ComputeSanitizerCaptureArguments
    | NsightSystemsCaptureArguments
    | NsightComputeCaptureArguments
    | RocprofCaptureArguments
    | XctraceCaptureArguments
    | TorchProfilerCaptureArguments
    | CoverageCaptureArguments
    | BenchmarkSamplesCaptureArguments
)


@dataclass(frozen=True, slots=True)
class CaptureArtifactContract:
    role: str
    format: str


@dataclass(frozen=True, slots=True)
class CaptureProviderContract:
    id: str
    argument_model: type[StrictModel]
    artifacts: tuple[CaptureArtifactContract, ...]
    artifact_description: str


def _capture_provider(
    provider_id: str,
    argument_model: type[StrictModel],
    artifacts: tuple[tuple[str, str], ...],
    description: str,
) -> CaptureProviderContract:
    return CaptureProviderContract(
        provider_id,
        argument_model,
        tuple(CaptureArtifactContract(role, format_name) for role, format_name in artifacts),
        description,
    )


CAPTURE_PROVIDER_CONTRACTS = {
    item.id: item
    for item in (
        _capture_provider(
            "direct",
            EmptyArguments,
            (("stdout", "text"), ("stderr", "text")),
            "stdout and stderr text",
        ),
        _capture_provider(
            "pyperf", PyperfCaptureArguments, (("benchmark", "pyperf"),), "native pyperf JSON suite"
        ),
        _capture_provider(
            "py-spy",
            PySpyCaptureArguments,
            (("cpu-profile", "py-spy"),),
            "py-spy Speedscope profile",
        ),
        _capture_provider(
            "perf",
            PerfCaptureArguments,
            (("cpu-profile", "perf-data"),),
            "native perf.data profile",
        ),
        _capture_provider(
            "node-cpu-profile",
            EmptyArguments,
            (("cpu-profile", "cpuprofile"),),
            "native V8 CPU profile",
        ),
        _capture_provider(
            "node-heap-profile",
            EmptyArguments,
            (("memory-profile", "heapprofile"),),
            "native V8 sampling heap profile",
        ),
        _capture_provider(
            "memray",
            MemrayCaptureArguments,
            (("memory", "memray"),),
            "native Memray allocation file",
        ),
        _capture_provider(
            "torch-profiler",
            TorchProfilerCaptureArguments,
            (("trace", "pytorch"),),
            "native PyTorch Chrome trace",
        ),
        _capture_provider(
            "triton",
            EmptyArguments,
            (("autotune", "triton-cache"),),
            "fresh native Triton cache including compilation artifacts and autotune timings; "
            "forces cold-cache tuning, not representative warm-cache execution",
        ),
        _capture_provider(
            "benchmark-samples",
            BenchmarkSamplesCaptureArguments,
            (("benchmark", "samples"),),
            "native Flameox benchmark samples",
        ),
        _capture_provider(
            "nvbench",
            EmptyArguments,
            (("benchmark", "nvbench"),),
            "native NVBench JSON-bin directory from a direct linked benchmark executable "
            "checked with --version before capture. Omit --jsonbin from argv",
        ),
        _capture_provider(
            "compute-sanitizer",
            ComputeSanitizerCaptureArguments,
            (("sanitizer", "compute-sanitizer"),),
            "native Compute Sanitizer log",
        ),
        _capture_provider(
            "nsight-systems",
            NsightSystemsCaptureArguments,
            (("trace", "nsys-rep"),),
            "native Nsight Systems report",
        ),
        _capture_provider(
            "nsight-compute",
            NsightComputeCaptureArguments,
            (("report", "nsight-compute"),),
            "native Nsight Compute report",
        ),
        _capture_provider(
            "rocprofv3",
            RocprofCaptureArguments,
            (("trace", "rocprof-pftrace"),),
            "native ROCprof PFTrace",
        ),
        _capture_provider(
            "xctrace",
            XctraceCaptureArguments,
            (("trace", "xctrace"),),
            "native Apple .trace bundle",
        ),
        _capture_provider(
            "coverage",
            CoverageCaptureArguments,
            (("coverage", "coverage"),),
            "native coverage.py data file",
        ),
        _capture_provider(
            "observations",
            EmptyArguments,
            (("observations", "observations"),),
            "native Flameox observation stream",
        ),
        _capture_provider(
            "pytest",
            EmptyArguments,
            (("reliability", "pytest"),),
            "bounded native pytest event stream",
        ),
    )
}


class ExperimentCase(StrictModel):
    name: str = Field(
        description="Stable case label used in comparison evidence.", min_length=1, max_length=80
    )
    argv: Argv | None = Field(
        default=None,
        description="Case-specific executable and arguments; omit to inherit target.argv.",
        max_length=256,
    )
    environment: _CaptureEnvironment = Field(
        default_factory=dict,
        description="Case variables merged over target.environment.",
    )


class ExperimentDesign(StrictModel):
    cases: list[ExperimentCase] = Field(
        description="Compared cases in declaration order; the first case is the baseline.",
        min_length=2,
        max_length=16,
    )
    blocks: _JsonInteger = Field(
        description="Paired repetitions; case order is randomized independently within each block.",
        ge=1,
        le=100,
    )
    seed: _JsonInteger = Field(
        description="Seed for reproducible case ordering and confidence-interval resampling.",
        ge=-MAX_SAFE_JSON_INTEGER,
        le=MAX_SAFE_JSON_INTEGER,
    )
    metric: Literal["wall_time_ns"] = Field(
        description="Total wall-clock time of each invoked capture process, including collector "
        "startup and overhead, used for paired differences."
    )
    estimand: Literal["median_difference", "mean_difference"] = Field(
        description="Summary statistic of candidate-minus-baseline paired differences."
    )
    practical_threshold: int | float = Field(
        description=(
            "Absolute margin for describing the observed point estimate, in nanoseconds. "
            "Being within this margin does not establish statistical or semantic equivalence."
        ),
        ge=0,
    )
    semantic_oracle: Argv | None = Field(
        default=None,
        description=(
            "Separate executable argv run after each successful capture; element zero is "
            f"resolved without a shell. {SEMANTIC_ORACLE_STDOUT_ENV} and "
            f"{SEMANTIC_ORACLE_STDERR_ENV} name the capture process console files. Wrapped "
            "collectors may produce summary-only console output; use workload-owned results "
            "for semantic checks when needed. A nonzero exit excludes "
            "that case-block pair."
        ),
        max_length=256,
    )

    @field_validator("practical_threshold")
    @classmethod
    def finite_threshold(cls, value: int | float) -> int | float:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("experiment threshold must be finite")
        return value

    @field_serializer("practical_threshold", when_used="json")
    def canonical_threshold(self, value: int | float) -> int | float | str:
        return str(value) if isinstance(value, int) and value > MAX_SAFE_JSON_INTEGER else value

    @model_validator(mode="after")
    def case_names_are_unique(self) -> ExperimentDesign:
        names = [case.name for case in self.cases]
        if len(names) != len(set(names)):
            raise ValueError("experiment case names must be unique")
        return self


class InputIdentity(StrictModel):
    path: str
    sha256: str = Field(pattern=LOWERCASE_SHA256_PATTERN)
    size_bytes: int = Field(ge=0)
    format: str
    producer: str | None
    role: str


class ProviderIdentity(StrictModel):
    id: str
    version: str


class MetricsBlock(StrictModel):
    type: Literal["metrics"]
    values: dict[str, JsonValue]


class TableBlock(StrictModel):
    type: Literal["table"]
    rows: list[dict[str, JsonValue]]


EvidenceBlock = Annotated[MetricsBlock | TableBlock, Field(discriminator="type")]


class Coverage(StrictModel):
    rows_returned: int = Field(description="Evidence rows included on this page.", ge=0)
    rows_observed: int = Field(
        description="Evidence rows observed within the provider's readable projection.", ge=0
    )
    complete: bool = Field(
        description="Whether all available evidence was returned without truncation."
    )


class Truncation(StrictModel):
    reason: Literal["row_limit", "provider_limit"] = Field(
        description="Bound that prevented the complete result from being returned."
    )
    next_offset: int = Field(description="Zero-based offset of the next unread row.", ge=0)


class AnalysisFailure(StrictModel):
    code: str
    message: str
    details: dict[str, JsonValue] = Field(
        description="Failure details, including analysis_source_count: the number of retained "
        "native inputs available for reanalysis. Zero means a new capture is needed.",
    )


class AnalysisResult(StrictModel):
    analysis_id: str = Field(
        description="Session-local handle accepted by preserve_evidence and rescue_evidence.",
        pattern=LOWERCASE_SHA256_PATTERN,
    )
    operation: str = Field(description="Evidence operation that produced this result.")
    provider: ProviderIdentity = Field(description="Analysis provider identity and version.")
    inputs: list[InputIdentity] = Field(
        description="Ordered analyzed input identities and digests."
    )
    blocks: list[EvidenceBlock] = Field(description="Bounded metrics and evidence tables.")
    coverage: Coverage
    truncation: Truncation | None = Field(
        description="Bound and next unread offset, or null when no bound was reached."
    )
    limitations: list[str] = Field(
        description="Constraints on interpreting or generalizing the evidence."
    )
    continuation: str | None = Field(
        description="Opaque next-page token, or null when no further page is retrievable."
    )
    capture: dict[str, JsonValue] | None = Field(
        default=None,
        description="Capture executions and outcome when Flameox produced the input artifacts.",
    )
    analysis_failure: AnalysisFailure | None = Field(
        default=None,
        description="Typed post-capture analysis failure, or null when analysis succeeded.",
    )


@dataclass(frozen=True, slots=True)
class Operation:
    name: str
    summary: str
    formats: tuple[str, ...]
    model: ArgumentModel
    limitation: str = "Observed artifact contents do not by themselves prove causality."
    minimum_sources: int = 1
    maximum_sources: int = 1
    multiple_source_format: str | None = None
    supports_experiments: bool = False

    @property
    def capture_name(self) -> str:
        return f"capture_and_{self.name}"

    def validate_source_count(self, count: int, *, formats: Iterable[str] = ()) -> None:
        maximum = self.maximum_sources
        if self.multiple_source_format is not None and any(
            format_name != self.multiple_source_format for format_name in formats
        ):
            maximum = 1
        if self.minimum_sources <= count <= maximum:
            return
        expected = (
            str(self.minimum_sources)
            if self.minimum_sources == maximum
            else f"{self.minimum_sources} to {maximum}"
        )
        raise RuntimeFailure(
            "INVALID_INPUT",
            f"{self.name} requires {expected} analysis source(s); received {count}.",
            details={
                "operation": self.name,
                "minimum_sources": self.minimum_sources,
                "maximum_sources": maximum,
                "actual_sources": count,
            },
        )


OPERATIONS = (
    Operation(
        "summarize_trace",
        "Summarize bounded execution-trace evidence.",
        (
            "perfetto",
            "chrome-trace",
            "otlp",
            "nsys-rep",
            "nsys-parquet",
            "pytorch",
            "rocprof-pftrace",
            "xctrace",
        ),
        EmptyArguments,
    ),
    Operation(
        "inspect_trace_call_graph",
        "Project bounded caller-callee edges from Chrome, Perfetto, or PyTorch traces.",
        ("perfetto", "chrome-trace", "pytorch"),
        EmptyArguments,
    ),
    Operation(
        "summarize_pytorch_trace",
        "Summarize PyTorch operators, GPU kernels, memory activity and native flow links.",
        ("perfetto", "chrome-trace", "pytorch"),
        EmptyArguments,
    ),
    Operation(
        "inspect_distributed_steps",
        "Align numbered host steps from PyTorch Chrome JSON exports with distributedInfo "
        "and a shared distributed_run_id. Compare local durations and activity overlaps "
        "without assuming synchronized clocks.",
        ("pytorch",),
        EmptyArguments,
        maximum_sources=MAX_INPUTS,
    ),
    Operation(
        "summarize_trace_operations",
        "Summarize bounded operation timing from OTLP or Nsight Systems traces.",
        ("otlp", "nsys-rep", "nsys-parquet"),
        EmptyArguments,
    ),
    Operation(
        "summarize_trace_lifecycle",
        "Summarize bounded execution lifecycle events from OTLP or Nsight Systems traces.",
        ("otlp", "nsys-rep", "nsys-parquet"),
        EmptyArguments,
    ),
    Operation(
        "inspect_trace_window",
        "Read a bounded trace time window.",
        ("perfetto", "chrome-trace", "pytorch", "otlp"),
        WindowArguments,
    ),
    Operation(
        "rank_cpu_hotspots",
        "Rank bounded CPU evidence. Multiple inputs require V8 CPU profiles; "
        "rows retain separate artifact identities.",
        ("cpuprofile", "pstats", "py-spy", "perf", "perf-data"),
        CpuHotspotArguments,
        maximum_sources=MAX_INPUTS,
        multiple_source_format="cpuprofile",
    ),
    Operation(
        "inspect_cpu_callers",
        "Project bounded caller-callee edges from pstats or sampled py-spy stacks. "
        "Sample weights are not deterministic invocation counts.",
        ("pstats", "py-spy"),
        CpuCallGraphArguments,
    ),
    Operation(
        "rank_allocation_hotspots",
        "Rank bounded allocation hotspots from Memray or V8 sampling heap profiles. "
        "Multiple inputs require V8 heap profiles; rows retain separate artifact identities.",
        ("memray", "heapprofile"),
        EmptyArguments,
        maximum_sources=MAX_INPUTS,
        multiple_source_format="heapprofile",
    ),
    Operation(
        "rank_retained_memory",
        "Rank bounded retained-memory evidence from a Memray capture.",
        ("memray",),
        EmptyArguments,
    ),
    Operation(
        "summarize_benchmarks",
        "Summarize bounded benchmark latency measurements.",
        ("pyperf", "samples", "nvbench"),
        BenchmarkSummaryArguments,
        maximum_sources=MAX_INPUTS,
        supports_experiments=True,
    ),
    Operation(
        "analyze_benchmark_scaling",
        "Estimate how benchmark measurements scale across a declared numeric input axis.",
        ("pyperf", "samples", "nvbench"),
        ScalingArguments,
        maximum_sources=MAX_INPUTS,
        supports_experiments=True,
    ),
    Operation(
        "compare_benchmarks",
        "Compare compatible benchmark artifacts.",
        ("pyperf", "samples", "nvbench"),
        CompareArguments,
        minimum_sources=2,
        maximum_sources=MAX_INPUTS,
    ),
    Operation(
        "compare_paired_metrics",
        "Compare paired benchmark samples by block ID and work counters, baseline first. "
        "Withhold the median improvement if any planned block is incompatible or missing.",
        ("samples",),
        PairedMetricArguments,
        minimum_sources=2,
        maximum_sources=2,
    ),
    Operation(
        "summarize_inference",
        "Summarize bounded inference-export measurements.",
        ("aiperf", "vllm-benchmark", "sglang-benchmark", "mooncake-trace"),
        EmptyArguments,
    ),
    Operation(
        "compare_inference",
        "Compare compatible prompt-free inference measurements.",
        ("aiperf", "vllm-benchmark", "sglang-benchmark", "mooncake-trace"),
        InferenceCompareArguments,
        minimum_sources=2,
        maximum_sources=MAX_INPUTS,
    ),
    Operation(
        "inspect_gpu_launches",
        "Summarize GPU launch evidence.",
        ("nsys-rep", "nsys-parquet"),
        EmptyArguments,
    ),
    Operation(
        "inspect_gpu_kernel_metrics",
        "Summarize GPU kernel metrics.",
        ("nsight-compute",),
        EmptyArguments,
    ),
    Operation(
        "inspect_triton_autotune",
        "Summarize Triton autotune events or native configuration-timing caches.",
        ("triton", "triton-cache"),
        EmptyArguments,
    ),
    Operation(
        "inspect_sanitizer_failures",
        "Summarize Compute Sanitizer failures.",
        ("compute-sanitizer",),
        EmptyArguments,
    ),
    Operation(
        "inspect_kernel_validation",
        "Summarize semantic kernel validation results.",
        ("kernel-validation",),
        EmptyArguments,
    ),
    Operation(
        "compare_kernel_validation",
        "Compare compatible kernel evidence.",
        ("kernel-validation",),
        CompareArguments,
        minimum_sources=2,
        maximum_sources=MAX_INPUTS,
    ),
    Operation(
        "summarize_failures",
        "Summarize bounded reliability evidence.",
        ("pytest", "observations"),
        EmptyArguments,
    ),
    Operation(
        "inspect_pytest_fixtures",
        "Rank bounded pytest fixture setup and finalizer evidence.",
        ("pytest",),
        EmptyArguments,
    ),
    Operation(
        "summarize_coverage",
        "Summarize native coverage.py evidence.",
        ("coverage",),
        EmptyArguments,
    ),
    Operation(
        "inspect_performance_candidates",
        "Normalize performance candidates from an existing SARIF report.",
        ("sarif",),
        StaticArguments,
    ),
    Operation(
        "preview_artifact",
        "Preview a bounded artifact without mutation.",
        ("json", "jsonl", "csv", "text", "parquet"),
        PreviewArguments,
        maximum_sources=MAX_INPUTS,
        supports_experiments=True,
    ),
)
OPERATION_BY_NAME = {item.name: item for item in OPERATIONS}


def compatible_capture_providers(spec: Operation) -> tuple[CaptureProviderContract, ...]:
    """Return capture providers whose artifacts can feed an operation."""

    if spec.name.startswith("compare_") or spec.name == "inspect_distributed_steps":
        return ()
    return tuple(
        contract
        for contract in CAPTURE_PROVIDER_CONTRACTS.values()
        if set(spec.formats).intersection(artifact.format for artifact in contract.artifacts)
    )


OPERATION_BY_CAPTURE_TOOL = {
    operation.capture_name: operation
    for operation in OPERATIONS
    if compatible_capture_providers(operation)
}
