"""Parsed immutable evidence contracts; filesystem verification belongs to the repository."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from flameox.canonical import canonical_bytes
from flameox.capture_outcome import (
    CAPTURE_LIMITS,
    ArtifactFailure,
    CaptureFailureReason,
    CaptureSucceeded,
    assess_capture,
    oracle_status,
)
from flameox.paths import normalized_relative_path
from flameox.runtime_contracts import (
    LOWERCASE_SHA256_PATTERN,
    MAX_SAFE_JSON_INTEGER,
    Argv,
    CaptureTarget,
    ExperimentDesign,
)
from flameox.source_files import bundle_digest

REPOSITORY_FORMAT = "4"
ANALYSIS_DATA_PATH = "data/analysis.json"
EVIDENCE_MEDIA_TYPE = f"application/vnd.flameox.evidence+json;version={REPOSITORY_FORMAT}"

type Digest = Annotated[str, Field(pattern=LOWERCASE_SHA256_PATTERN)]
type Nonempty = Annotated[str, Field(min_length=1)]
type Count = Annotated[int, Field(ge=0)]


MAX_CAPTURE_DIAGNOSTIC_BYTES = 4096
_CAPTURE_CONSOLE_ROLES = frozenset({"stdout", "stderr", "oracle_stdout", "oracle_stderr"})

_CAPTURE_CONSOLE_ROLE = re.compile(r"capture-[0-9]{4,}/(?:oracle_)?(?:stdout|stderr)")


def capture_role_prefix(sequence_number: int) -> str:
    return f"capture-{sequence_number:04d}/"


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class VersionHeader(EvidenceModel):
    model_config = ConfigDict(extra="ignore")
    format_version: str


class Episode(EvidenceModel):
    created_at: str

    @field_validator("created_at")
    @classmethod
    def aware_timestamp(cls, value: str) -> str:
        if datetime.fromisoformat(value).tzinfo is None:
            raise ValueError("Evidence timestamps require a timezone")
        return value


class RepositoryMetadata(Episode):
    format_version: str


class ArtifactMetadata(EvidenceModel):
    format_version: str
    sha256: Digest
    size_bytes: Count


class ArtifactReference(ArtifactMetadata):
    role: Nonempty
    format: Nonempty
    producer: str | None = None


class InputIdentity(EvidenceModel):
    sha256: Digest
    size_bytes: Count
    format: Nonempty
    role: Nonempty


class ProviderIdentity(EvidenceModel):
    id: Nonempty
    version: Nonempty


class Coverage(EvidenceModel):
    rows_returned: Count
    rows_observed: Count
    complete: bool

    @model_validator(mode="after")
    def returned_rows_were_observed(self) -> Coverage:
        if self.rows_returned > self.rows_observed:
            raise ValueError("Returned rows exceed observed rows")
        return self


class DataReference(EvidenceModel):
    path: Annotated[Nonempty, AfterValidator(normalized_relative_path)]
    sha256: Digest
    size_bytes: Count
    media_type: Nonempty


class ExecutionLimit(EvidenceModel):
    kind: str
    configured: int | float = Field(gt=0)
    observed: int | float | None = Field(ge=0)
    unit: str
    observation_available: bool
    recovery: str

    @model_validator(mode="after")
    def coherent_observation(self) -> ExecutionLimit:
        semantics = CAPTURE_LIMITS.get(self.kind)
        if semantics is None or self.unit != semantics.unit:
            raise ValueError("Limit kind and measurement unit must agree")
        if self.observation_available != (self.observed is not None):
            raise ValueError("Limit observation availability contradicts the recorded value")
        return self

    def validate_failure_code(self, failure_code: str | None) -> None:
        if failure_code != CAPTURE_LIMITS[self.kind].failure_code:
            raise ValueError("Process failure code must agree with the limit kind")


class OutputStreams(EvidenceModel):
    stdout_bytes: int = Field(ge=0)
    stderr_bytes: int = Field(ge=0)
    stdout_complete: bool
    stderr_complete: bool
    io_error: bool

    @model_validator(mode="after")
    def io_failure_is_incomplete(self) -> OutputStreams:
        if self.io_error and (self.stdout_complete or self.stderr_complete):
            raise ValueError("Output I/O failures cannot claim complete streams")
        return self


class ConsoleDiagnostics(EvidenceModel):
    stdout: str = Field(max_length=MAX_CAPTURE_DIAGNOSTIC_BYTES)
    stderr: str = Field(max_length=MAX_CAPTURE_DIAGNOSTIC_BYTES)
    stdout_observed_bytes: int = Field(ge=0)
    stderr_observed_bytes: int = Field(ge=0)
    stdout_retained_bytes: int = Field(ge=0, le=MAX_CAPTURE_DIAGNOSTIC_BYTES)
    stderr_retained_bytes: int = Field(ge=0, le=MAX_CAPTURE_DIAGNOSTIC_BYTES)
    stdout_omitted_bytes: int = Field(ge=0)
    stderr_omitted_bytes: int = Field(ge=0)
    stdout_complete: bool
    stderr_complete: bool

    @model_validator(mode="after")
    def byte_accounting(self) -> ConsoleDiagnostics:
        for stream in ("stdout", "stderr"):
            observed = getattr(self, f"{stream}_observed_bytes")
            retained = getattr(self, f"{stream}_retained_bytes")
            omitted = getattr(self, f"{stream}_omitted_bytes")
            if observed != retained + omitted:
                raise ValueError("Console byte counts must satisfy observed = retained + omitted")
            text = getattr(self, stream)
            encoded = len(text.encode("utf-8"))
            # A decoded replacement character can represent one to three source bytes.
            if not encoded - 2 * text.count("\ufffd") <= retained <= encoded:
                raise ValueError("Retained byte count cannot produce the recorded console text")
        return self


class ExecutionConsole(EvidenceModel):
    output_streams: OutputStreams | None = None
    console_diagnostics: ConsoleDiagnostics | None = None

    @model_validator(mode="after")
    def exclusive_console(self) -> ExecutionConsole:
        if self.output_streams is not None and self.console_diagnostics is not None:
            raise ValueError("An execution must use one console retention mode")
        return self


class OracleOutcome(ExecutionConsole):
    argv: Argv
    returncode: int | None
    status: Literal["passed", "failed"]
    failure_code: str | None
    limit: ExecutionLimit | None = None

    @model_validator(mode="after")
    def verdict(self) -> OracleOutcome:
        if self.limit is not None:
            self.limit.validate_failure_code(self.failure_code)
        if self.status != oracle_status(self.returncode, self.failure_code):
            raise ValueError("Oracle status contradicts the observed process outcome")
        return self


class ArtifactRejection(EvidenceModel):
    role: Nonempty
    code: Nonempty
    message: Nonempty


def _recorded_cwd(value: str) -> str:
    if "\x00" in value or not (
        PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
    ):
        raise ValueError("Recorded working directory must be absolute on the capture host")
    return value


class RecordedCaptureTarget(CaptureTarget):
    @field_validator("cwd")
    @classmethod
    def absolute_cwd(cls, value: str) -> str:
        return _recorded_cwd(value)


class CaptureExecution(ExecutionConsole):
    case: str
    block: Annotated[int, Field(ge=1)]
    argv: Argv
    capture_argv: Argv
    cwd: Annotated[str, AfterValidator(_recorded_cwd)]
    returncode: int | None
    status: Literal["succeeded", "failed"]
    failure_code: str | None
    missing_artifact_roles: Annotated[list[Nonempty], Field(max_length=1)]
    semantic_oracle: OracleOutcome | None
    wall_time_ns: Count | None
    containment: str
    limit: ExecutionLimit | None
    returncode_scope: Literal["workload", "collector"]
    workload_returncode: int | None
    collector_executable_sha256: Digest
    workload_executable_sha256: Digest
    artifact_rejections: Annotated[list[ArtifactRejection], Field(max_length=1)] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def attribution(self) -> CaptureExecution:
        if (self.returncode_scope == "collector" and self.workload_returncode is not None) or (
            self.returncode_scope == "workload" and self.workload_returncode != self.returncode
        ):
            raise ValueError("Invalid capture exit attribution")
        if self.returncode is not None and self.wall_time_ns is None:
            raise ValueError("A recorded capture exit requires elapsed wall time")
        if self.missing_artifact_roles and self.artifact_rejections:
            raise ValueError("Native output cannot be both missing and rejected")
        artifact_failure: ArtifactFailure | None = None
        if self.missing_artifact_roles:
            artifact_failure = CaptureFailureReason.MISSING
        elif self.artifact_rejections:
            artifact_failure = CaptureFailureReason.REJECTED
        process_failure = None if self.failure_code in CaptureFailureReason else self.failure_code
        if self.limit is not None:
            self.limit.validate_failure_code(process_failure)
        verdict = assess_capture(
            self.returncode,
            process_failure,
            artifact_failure=artifact_failure,
        )
        if self.semantic_oracle is not None:
            if not isinstance(verdict, CaptureSucceeded):
                raise ValueError(
                    "Oracle verdict requires a successful capture process and artifacts"
                )
            verdict = verdict.after_oracle(self.semantic_oracle.status)
        if (self.status, self.failure_code) != (verdict.status, verdict.failure_code):
            raise ValueError("Capture verdict contradicts the observed execution outcome")
        return self


class CaptureRequest(EvidenceModel):
    target: RecordedCaptureTarget
    mode: Literal["single", "experiment"]
    experiment: ExperimentDesign | None
    executions: list[CaptureExecution]

    @field_validator("experiment", mode="before")
    @classmethod
    def read_numeric_threshold(cls, value: object) -> object:
        # Existing manifests stored thresholds as binary64. RFC 8785 can spell
        # such a float as an integer token. New wide integers use decimal strings.
        if isinstance(value, dict):
            threshold = value.get("practical_threshold")
            if isinstance(threshold, int) and threshold > MAX_SAFE_JSON_INTEGER:
                try:
                    return {**value, "practical_threshold": float(threshold)}
                except OverflowError as error:
                    raise ValueError("numeric threshold exceeds the binary64 range") from error
        return value

    @model_validator(mode="after")
    def executions_cover_schedule(self) -> CaptureRequest:
        if (self.mode == "experiment") != (self.experiment is not None):
            raise ValueError("capture mode must agree with the experiment design")
        expected = (
            {("single", 1)}
            if self.experiment is None
            else {
                (case.name, block)
                for case in self.experiment.cases
                for block in range(1, self.experiment.blocks + 1)
            }
        )
        blocks = [execution.block for execution in self.executions]
        if blocks != sorted(blocks):
            raise ValueError("capture executions must follow the declared block order")
        scheduled = {(execution.case, execution.block) for execution in self.executions}
        if scheduled != expected or len(self.executions) != len(expected):
            raise ValueError("capture must record each scheduled case and block exactly once")
        return self

    @model_validator(mode="after")
    def execution_commands_match_design(self) -> CaptureRequest:
        workloads = (
            {case.name: case.argv or self.target.argv for case in self.experiment.cases}
            if self.experiment is not None
            else {"single": self.target.argv}
        )
        oracle = self.experiment.semantic_oracle if self.experiment is not None else None
        for execution in self.executions:
            if execution.argv != workloads.get(execution.case):
                raise ValueError("Recorded workload command differs from its declared case")
            if execution.semantic_oracle is not None:
                if execution.semantic_oracle.argv != oracle:
                    raise ValueError("Recorded oracle command differs from the experiment design")
            elif execution.status == "succeeded" and oracle is not None:
                raise ValueError("A successful execution requires its declared oracle result")
        return self


class AnalysisInput(EvidenceModel):
    sha256: Digest
    format: Nonempty
    path: Nonempty
    role: Nonempty
    producer: str | None
    is_directory: bool


class AnalysisFailure(EvidenceModel):
    code: Nonempty
    message: str
    details: dict[str, JsonValue]


class AnalysisRequest(EvidenceModel):
    operation: Nonempty
    inputs: list[AnalysisInput] = Field(default_factory=list)
    offset: Count | None = None
    failure: AnalysisFailure | None = None
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    limits: dict[str, JsonValue] = Field(default_factory=dict)
    projection_implementation: dict[str, Nonempty] = Field(default_factory=dict)


class LogicalSource(InputIdentity):
    producer: str | None
    is_directory: bool
    artifact_indices: list[Count]
    relative_paths: list[Nonempty]

    def validate_members(self, members: list[ArtifactReference]) -> None:
        if self.is_directory:
            paths = self.relative_paths
            if len(paths) != len(members) or len(set(paths)) != len(paths):
                raise ValueError("Invalid bundle member paths")
            for relative in paths:
                normalized_relative_path(relative)
            members_by_path = {PurePosixPath(relative) for relative in paths}
            if any(
                parent in members_by_path for path in members_by_path for parent in path.parents
            ):
                raise ValueError("Bundle members cannot contain another member")
            expected_digest = bundle_digest(
                (
                    (relative, member.sha256)
                    for relative, member in zip(paths, members, strict=True)
                ),
                expected=self.sha256,
            )
        else:
            if len(members) != 1 or members[0].role != self.role or self.relative_paths:
                raise ValueError("Invalid file membership")
            expected_digest = members[0].sha256
        if (self.sha256, self.size_bytes) != (
            expected_digest,
            sum(member.size_bytes for member in members),
        ):
            raise ValueError("Invalid source identity")


class SourceLayout(EvidenceModel):
    sources: list[LogicalSource]
    analysis_sources: list[Count]

    def bind_analysis_inputs(self, inputs: Sequence[AnalysisInput]) -> list[LogicalSource]:
        indices = self.analysis_sources
        if len(indices) != len(inputs):
            raise ValueError("Analysis source mapping does not match the analyzed input count")
        if len(indices) != len(set(indices)):
            raise ValueError("Each analysis input requires its own logical source position")
        bound: list[LogicalSource] = []
        for index, item in zip(indices, inputs, strict=True):
            if index >= len(self.sources):
                raise ValueError("Analysis source mapping is out of range")
            source = self.sources[index]
            if item.is_directory != source.is_directory:
                raise ValueError("Analysis input kind differs from its preserved source")
            if (source.sha256, source.format, source.producer) != (
                item.sha256,
                item.format,
                item.producer,
            ):
                raise ValueError("Analysis input is absent from preserved sources")
            bound.append(source)
        return bound


class ManifestBody(EvidenceModel):
    evidence_kind: Literal["analysis", "capture"]
    operation: Nonempty
    provider: ProviderIdentity
    inputs: list[InputIdentity]
    capture_request: CaptureRequest | None
    analysis_request: AnalysisRequest
    episode: Episode
    coverage: Coverage
    limitations: list[str]
    artifacts: list[ArtifactReference]
    data_files: Annotated[list[DataReference], Field(min_length=1)]
    source_layout: SourceLayout

    @field_validator("data_files")
    @classmethod
    def analysis_data_is_declared_once(cls, files: list[DataReference]) -> list[DataReference]:
        media_types = {item.path: item.media_type for item in files}
        if len(files) != len(media_types):
            raise ValueError("Evidence data paths must be unique")
        if media_types.get(ANALYSIS_DATA_PATH) != EVIDENCE_MEDIA_TYPE:
            raise ValueError("Evidence must declare its analysis data and media type")
        return files

    @model_validator(mode="after")
    def membership(self) -> ManifestBody:
        if len({item.role for item in self.artifacts}) != len(self.artifacts):
            raise ValueError("Evidence artifact roles must be unique")
        layout = self.source_layout
        if len({item.role for item in layout.sources}) != len(layout.sources):
            raise ValueError("Evidence source roles must be unique")
        used: set[int] = set()
        for source in layout.sources:
            members = []
            for index in source.artifact_indices:
                if index >= len(self.artifacts) or index in used:
                    raise ValueError("Invalid artifact membership")
                used.add(index)
                member = self.artifacts[index]
                if (member.format, member.producer) != (source.format, source.producer):
                    raise ValueError("Inconsistent source metadata")
                members.append(member)
            source.validate_members(members)
        if used != set(range(len(self.artifacts))):
            raise ValueError("Incomplete artifact membership")
        return self

    @model_validator(mode="after")
    def inventory(self) -> ManifestBody:
        request = self.analysis_request
        if self.operation != request.operation:
            raise ValueError("Inventory operation differs from the analysis request")
        if (self.evidence_kind == "capture") != (self.capture_request is not None):
            raise ValueError("Evidence kind differs from the recorded request")

        layout = self.source_layout
        sources = layout.bind_analysis_inputs(request.inputs)
        if request.failure is None:
            if not request.inputs:
                raise ValueError("Successful analysis requires native inputs")
            roles = [item.role for item in request.inputs]
        else:
            if self.capture_request is None:
                raise ValueError("Only capture evidence may record a failed analysis")
            # Failed analysis inventories every retained capture source, including consoles.
            sources = layout.sources
            roles = [source.role for source in sources]
        if len(self.inputs) != len(sources):
            raise ValueError("Inventory input count differs from its source layout")
        for item, source, role in zip(self.inputs, sources, roles, strict=True):
            if (item.sha256, item.size_bytes, item.format, item.role) != (
                source.sha256,
                source.size_bytes,
                source.format,
                role,
            ):
                raise ValueError("Inventory input differs from its recorded source")
        return self

    @model_validator(mode="after")
    def capture_source_ownership(self) -> ManifestBody:
        capture = self.capture_request
        if capture is None:
            return self
        attempts = {
            capture_role_prefix(number): execution
            for number, execution in enumerate(capture.executions, 1)
        }
        for source in self.source_layout.sources:
            scope, separator, role = source.role.partition("/")
            execution = attempts.get(scope + separator)
            if execution is None or not role:
                raise ValueError("Retained capture sources must belong to a recorded execution")
            if source.producer != capture.target.provider_id:
                raise ValueError("Retained capture source producer differs from its capture target")
            if role in _CAPTURE_CONSOLE_ROLES:
                # A console name is only a console file when its execution retained that stream.
                oracle = execution.semantic_oracle
                receipt = (
                    (oracle.output_streams if oracle is not None else None)
                    if role.startswith("oracle_")
                    else execution.output_streams
                )
                if receipt is None or source.is_directory or source.format != "text":
                    raise ValueError("Capture console source lacks its retained stream receipt")
            elif execution.missing_artifact_roles or execution.artifact_rejections:
                raise ValueError("Capture source contradicts its recorded native output failure")
        return self

    @model_validator(mode="after")
    def console_files(self) -> ManifestBody:
        capture = self.capture_request
        if capture is None:
            return self
        by_role = {source.role: source for source in self.source_layout.sources}
        for number, execution in enumerate(capture.executions, 1):
            prefix = capture_role_prefix(number)
            oracle = execution.semantic_oracle
            for role_prefix, streams in (
                (prefix, execution.output_streams),
                (prefix + "oracle_", oracle.output_streams if oracle is not None else None),
            ):
                sources = (
                    by_role.pop(role_prefix + "stdout", None),
                    by_role.pop(role_prefix + "stderr", None),
                )
                if streams is None:
                    if any(source is not None for source in sources):
                        raise ValueError("Retained full console files require their stream receipt")
                    continue
                sizes = tuple(
                    source.size_bytes
                    if source is not None
                    and not source.is_directory
                    and source.format == "text"
                    and source.producer == capture.target.provider_id
                    else None
                    for source in sources
                )
                if sizes != (streams.stdout_bytes, streams.stderr_bytes):
                    raise ValueError(
                        "Full console byte counts must match the retained stream files"
                    )
        if any(_CAPTURE_CONSOLE_ROLE.fullmatch(role) for role in by_role):
            raise ValueError("Retained console files must belong to a recorded execution")
        return self


class EvidenceManifest(EvidenceModel):
    format_version: str
    evidence_id: Digest
    body: ManifestBody

    @model_validator(mode="before")
    @classmethod
    def verify_stored_body(cls, value: object) -> object:
        if not isinstance(value, dict) or "body" not in value:
            return value
        if hashlib.sha256(canonical_bytes(value["body"])).hexdigest() != value.get("evidence_id"):
            raise ValueError("Evidence identity does not match its stored body")
        return value

    @model_validator(mode="after")
    def artifact_versions_match_manifest(self) -> EvidenceManifest:
        if any(artifact.format_version != self.format_version for artifact in self.body.artifacts):
            raise ValueError("Artifact references must match the evidence format")
        return self
