"""Bounded process-lifespan analysis runtime."""

from __future__ import annotations

import csv
import errno
import hashlib
import os
import re
import secrets
import shutil
import sys
import tempfile
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager, closing, contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from decimal import InvalidOperation
from enum import Enum, auto
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, cast

import anyio
import ijson
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from flameox import __version__, capture_diagnostics
from flameox.adapters.artifact_preview import iter_preview_rows
from flameox.atomic import fsync_directory
from flameox.canonical import canonical_bytes
from flameox.capture_outcome import (
    ArtifactFailure,
    CaptureFailureReason,
    CaptureProcessAttempt,
    CaptureSucceeded,
    assess_capture,
    oracle_status,
)
from flameox.capture_plan import plan_capture
from flameox.capture_provenance import artifact_rejection, limit_receipt, terminal_metadata_envelope
from flameox.command_binding import ExecutableResolver
from flameox.evidence_models import (
    MAX_CAPTURE_DIAGNOSTIC_BYTES,
    ConsoleDiagnostics,
    OutputStreams,
    capture_role_prefix,
)
from flameox.executable_models import ResolvedExecutable
from flameox.execution import (
    ExecutionOutcome,
    ExecutionRequest,
    OutputSink,
    ProcessExecutionError,
    ResourcePolicy,
    SubprocessBroker,
)
from flameox.experiments import experiment_blocks
from flameox.filesystem import open_binary, owned_binary_stream, rename_exclusive, resolve_directory
from flameox.pagination import analysis_continuation, analysis_position
from flameox.paths import default_data_directory
from flameox.process_models import ProcessResult, process_exit_code
from flameox.providers.aiperf import AIPerfProvider
from flameox.providers.availability import (
    SYSTEM_PROVIDER_GUIDANCE,
    WORKLOAD_PYTHON_REQUIREMENTS,
)
from flameox.providers.benchmarks import BenchmarkProvider
from flameox.providers.capture import (
    CapturedNativeOutput,
    CaptureInvocation,
    MissingNativeOutput,
    RejectedNativeOutput,
    build_capture_invocation,
    collect_capture_artifact,
    perf_record_command,
)
from flameox.providers.contracts import (
    ProviderAnalysis,
    ProviderFailure,
    canonical_provider_projection,
    canonical_result_value,
)
from flameox.providers.cpu import CpuProfileProvider
from flameox.providers.inference_exports import InferenceExportProvider
from flameox.providers.kernel_evidence import KernelEvidenceProvider
from flameox.providers.memray import MemrayProvider
from flameox.providers.native_conversion import BoundNativeDecoder, ConversionKey
from flameox.providers.nsight_compute import NsightComputeProvider, NsightComputeReader
from flameox.providers.nsight_systems import NsightSystemsParquetProvider
from flameox.providers.nvbench import NVBENCH_OPERATIONS, NvbenchProvider
from flameox.providers.otlp import OtlpProvider
from flameox.providers.perf import PERF_SCRIPT_FIELDS, rank_script_output
from flameox.providers.perfetto import PerfettoProvider
from flameox.providers.preparation import ProviderDependencies
from flameox.providers.pytorch_steps import inspect_distributed_steps
from flameox.providers.reliability import ReliabilityProvider
from flameox.providers.source_evidence import SourceEvidenceProvider
from flameox.providers.structured_workers import StructuredWorkerProviders
from flameox.providers.trace_export import NSYS_OPERATIONS, TraceExport
from flameox.providers.xctrace import XctraceProvider
from flameox.repository import (
    EvidencePublication,
    EvidenceRepository,
    EvidenceSelection,
    PublishedEvidenceSyncError,
    RepositoryError,
    evidence_source,
)
from flameox.request_work import report_progress, run_joined_thread, run_required_cleanup
from flameox.runtime_contracts import (
    MAX_INPUTS,
    MAX_ROWS,
    OPERATION_BY_NAME,
    SEMANTIC_ORACLE_STDERR_ENV,
    SEMANTIC_ORACLE_STDOUT_ENV,
    AnalysisResult,
    BenchmarkSummaryArguments,
    CaptureTarget,
    CpuHotspotArguments,
    EvidenceSource,
    ExperimentCase,
    ExperimentDesign,
    PathSource,
    PerfCaptureArguments,
    PreviewArguments,
    PySpyCaptureArguments,
    RequestLimits,
    RuntimeFailure,
    Source,
    StaticArguments,
    WorkloadBudget,
)
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.scratch_usage import ScratchCommitment, ScratchReservation, scratch_commitment
from flameox.source_files import (
    NativeMember,
    NativeSource,
    NativeSourceIOError,
    copy_verified_file,
    copy_verified_source,
    inventory_native_source,
    resolve_native_source,
    sha256_file,
    verify_source_identity,
)
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.perfetto_contract import PerfettoReader

MAX_SESSION_ANALYSES = 64
MAX_SESSION_PROJECTIONS = 16
MAX_SESSION_PROJECTION_BYTES = 16 * 1024 * 1024
MAX_SESSION_RESCUES = 64
MAX_SESSION_SCRATCH_BYTES = 1024**3
MAX_SESSION_SCRATCH_FILES = 8192
MINIMUM_FREE_STORAGE_BYTES = 64 * 1024 * 1024
_EXPIRED_ANALYSIS_REMEDIATION = (
    "Use query_evidence to find preserved evidence and reanalyze it, or rerun the original "
    "analysis or capture from its source artifacts. The analysis_id alone cannot recover "
    "expired session data.",
)


class _RescueState(Enum):
    AWAITING_SYNC = auto()
    VERIFIED = auto()


@dataclass(frozen=True, slots=True)
class _Projection:
    # Session-owned canonical data. Only validated, detached pages leave the runtime.
    analysis: ProviderAnalysis
    size: int
    digest: str

    @classmethod
    def from_analysis(cls, analysis: ProviderAnalysis) -> _Projection:
        data = canonical_bytes(
            {field.name: getattr(analysis, field.name) for field in fields(analysis)}
        )
        return cls(analysis, len(data), hashlib.sha256(data).hexdigest())


@dataclass(frozen=True, slots=True)
class _RescuePublication:
    evidence_id: str
    continuation: str | None
    state: _RescueState


@dataclass(frozen=True, slots=True)
class _PreservationAwaitingSync:
    evidence_id: str


@dataclass(slots=True)
class CachedAnalysis:
    result: dict[str, Any]
    sources: list[NativeSource]
    manifest_body: dict[str, Any]
    replay_sources: list[dict[str, Any]]
    analysis_source_indices: list[int] | None = None
    preservation: EvidencePublication | _PreservationAwaitingSync | None = None
    capture_reader: NsightComputeReader | None = None

    @property
    def preserved(self) -> EvidencePublication | None:
        if isinstance(self.preservation, EvidencePublication):
            return self.preservation
        return None


@dataclass(frozen=True, slots=True)
class BoundCapture:
    sequence_number: int
    block: int
    case: ExperimentCase
    argv: list[str]
    environment: dict[str, str]
    directory: Path
    invocation: CaptureInvocation
    collector_binding: ResolvedExecutable
    workload_binding: ResolvedExecutable
    oracle_binding: ResolvedExecutable | None
    ncu_reader: NsightComputeReader | None

    def provenance(self, cwd: Path) -> dict[str, Any]:
        return {
            "case": self.case.name,
            "block": self.block,
            "argv": self.argv,
            "capture_argv": list(self.invocation.argv),
            "cwd": str(cwd),
            "collector_executable_sha256": self.collector_binding.identity.sha256.removeprefix(
                "sha256:"
            ),
            "workload_executable_sha256": self.workload_binding.identity.sha256.removeprefix(
                "sha256:"
            ),
            "returncode_scope": self.invocation.returncode_scope,
        }


@dataclass(frozen=True, slots=True)
class AdmittedCapture:
    executions: tuple[BoundCapture, ...]
    diagnostic_bytes: int


@dataclass(frozen=True, slots=True)
class _CaptureSettled:
    """The root stays pinned while finalization reads its captured artifacts."""


@dataclass(frozen=True, slots=True)
class _CachedConversion:
    path: Path
    output: NativeSource


type _ScratchKey = tuple[str, str] | ConversionKey
type _ScratchArtifact = NativeSource | _CachedConversion


class _SessionState(Enum):
    ACTIVE = auto()
    CLOSING = auto()
    CLOSED = auto()


class AnalysisRuntime:
    """Own registry, broker, scratch artifacts, and the session analysis cache."""

    def __init__(
        self,
        *,
        evidence_directory: Path | None = None,
        limits: RequestLimits | None = None,
    ) -> None:
        self._session_state = _SessionState.ACTIVE
        self._limits = RequestLimits.startup_snapshot(limits)
        self.session_id = f"{os.getpid()}-{secrets.token_hex(8)}"
        self._temporary = tempfile.TemporaryDirectory(prefix="flameox-session-")
        self.scratch = Path(self._temporary.name)
        self.broker = SubprocessBroker()
        self.workers = IsolatedWorkerHarness(
            WorkerRuntimeConfig(
                working_directory=self.scratch,
                staging_root=self.scratch,
                filesystem_path=self.scratch,
                maximum_rss_bytes=self.limits.max_memory_bytes,
                max_response_bytes=min(self.limits.max_output_bytes, 4 * 1024 * 1024),
            ),
            broker=self.broker,
        )
        self.perfetto = PerfettoProvider(self.workers)
        self.aiperf = AIPerfProvider(self.workers)
        self.benchmarks = BenchmarkProvider(self.workers)
        self.cpu_profiles = CpuProfileProvider()
        self.inference_exports = InferenceExportProvider()
        self.kernel_evidence = KernelEvidenceProvider()
        self.memray = MemrayProvider(self.workers)
        self.nvbench = NvbenchProvider()
        self.nsight_compute = NsightComputeProvider(self.workers)
        self.nsight_systems = NsightSystemsParquetProvider()
        self.otlp = OtlpProvider(self.workers)
        self.reliability = ReliabilityProvider()
        self.source_evidence = SourceEvidenceProvider(self.workers)
        self.structured_workers = StructuredWorkerProviders(self.workers)
        self.xctrace = XctraceProvider()
        self.repository = EvidenceRepository(
            evidence_directory or default_data_directory(), self.session_id
        )
        self._repository_configuration = (
            "explicit_directory"
            if evidence_directory is not None
            else "environment_override"
            if os.environ.get("FLAMEOX_DATA_DIR")
            else "platform_default"
        )
        self.analyses: OrderedDict[str, CachedAnalysis] = OrderedDict()
        self._projections: OrderedDict[str, _Projection] = OrderedDict()
        self.rescues: OrderedDict[tuple[str, str], _RescuePublication] = OrderedDict()
        self.scratch_artifacts: OrderedDict[_ScratchKey, _ScratchArtifact] = OrderedDict()
        self._protected_sources: set[Path] = set()
        self._active_capture_scratch: dict[Path, ScratchReservation | _CaptureSettled] = {}
        self._request_lock = anyio.Lock()
        self._active_preparations = 0
        self.dependencies = ProviderDependencies(
            self.broker,
            self.scratch,
            limits=self.limits,
            state_lock=self._request_lock,
            preparation_scope=self._prepare_in_session,
        )

    @property
    def limits(self) -> RequestLimits:
        """Return a detached copy of this session's startup ceilings."""
        return self._limits.model_copy(deep=True)

    async def run_in_request[T](self, operation: Callable[[], T]) -> T:
        """Join blocking state work before releasing its ownership to another request."""
        async with self._request_lock:
            self._require_active_session()
            return await run_joined_thread(operation)

    @contextmanager
    def _prepare_in_session(self) -> Iterator[None]:
        """Keep scratch alive while installers run outside the request lock."""
        self._require_active_session()
        self._active_preparations += 1
        try:
            yield
        finally:
            self._active_preparations -= 1

    def close(self) -> None:
        """Expire the session after its requests settle. A failed cleanup can be retried."""
        if self._session_state is _SessionState.CLOSED:
            return
        if (
            self._request_lock.statistics().locked
            or self._active_capture_scratch
            or self._active_preparations
        ):
            raise RuntimeFailure("SESSION_BUSY", "Finish or cancel active requests before closing")
        self._session_state = _SessionState.CLOSING
        self.analyses.clear()
        self._projections.clear()
        self.rescues.clear()
        self.scratch_artifacts.clear()
        self._protected_sources.clear()
        self._temporary.cleanup()
        # A retry can skip removal if TemporaryDirectory's existence probe cannot read scratch.
        try:
            os.lstat(self.scratch)
        except FileNotFoundError:
            self._session_state = _SessionState.CLOSED
        else:
            raise OSError("Session scratch remains after cleanup")

    def _require_active_session(self) -> None:
        if self._session_state is not _SessionState.ACTIVE:
            raise RuntimeFailure("SESSION_CLOSED", "Open a new runtime to start another session")

    def _cache_analysis(self, analysis_id: str, cached: CachedAnalysis) -> None:
        self.analyses[analysis_id] = cached
        self.analyses.move_to_end(analysis_id)
        while len(self.analyses) > MAX_SESSION_ANALYSES:
            self._evict_oldest_analysis()

    def _cache_projection(self, key: str, projection: _Projection) -> None:
        if projection.size > MAX_SESSION_PROJECTION_BYTES:
            return
        projections = self._projections
        projections[key] = projection
        while (
            len(projections) > MAX_SESSION_PROJECTIONS
            or sum(item.size for item in projections.values()) > MAX_SESSION_PROJECTION_BYTES
        ):
            projections.popitem(last=False)

    def _evict_oldest_analysis(self, *, protected_roots: Sequence[Path] = ()) -> bool:
        selected = next(
            (
                analysis_id
                for analysis_id, cached in self.analyses.items()
                if not any(
                    self._scratch_paths_overlap(source.path, root)
                    for source in cached.sources
                    for root in protected_roots
                )
            ),
            None,
        )
        if selected is None:
            return False
        cached = self.analyses.pop(selected)
        self._release_analysis_scratch(cached)
        return True

    def _release_analysis_scratch(self, cached: CachedAnalysis) -> None:
        capture_roots: set[Path] = set()
        for source in cached.sources:
            try:
                relative = source.path.relative_to(self.scratch)
            except ValueError:
                try:
                    relative = source.path.resolve(strict=False).relative_to(
                        self.scratch.resolve(strict=False)
                    )
                except (OSError, ValueError, RuntimeError):
                    continue
            if relative.parts and relative.parts[0].startswith("capture-"):
                capture_roots.add(self.scratch / relative.parts[0])
            elif len(relative.parts) >= 2 and relative.parts[0] == "evidence-sources":
                capture_roots.add(self.scratch / relative.parts[0] / relative.parts[1])
        for root in capture_roots:
            if not self._analysis_retains_scratch(root) and not any(
                self._scratch_paths_overlap(path, root)
                for path in self._protected_sources | self._active_capture_scratch.keys()
            ):
                shutil.rmtree(root, ignore_errors=True)
                for key, entry in list(self.scratch_artifacts.items()):
                    if entry.path.is_relative_to(root):
                        del self.scratch_artifacts[key]

    def _analysis_retains_scratch(self, root: Path) -> bool:
        return any(
            self._scratch_paths_overlap(source.path, root)
            for cached in self.analyses.values()
            if cached.preserved is None
            for source in cached.sources
        )

    @staticmethod
    def _remove_scratch_artifact(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    def _retain_conversion(self, key: ConversionKey, path: Path, output: NativeSource) -> None:
        self.scratch_artifacts[key] = _CachedConversion(path, output)
        self.scratch_artifacts.move_to_end(key)
        try:
            self._prune_scratch(protected_root=path)
        except RuntimeFailure:
            self.scratch_artifacts.pop(key, None)
            self._remove_scratch_artifact(path)
            raise

    def _prune_scratch(
        self,
        *,
        protected_root: Path | None = None,
        reserved_bytes: int = 0,
        reserved_files: int = 0,
    ) -> None:
        commitments = self._pending_capture_reservations().values()
        if (
            reserved_bytes + sum(reservation.size_bytes for reservation in commitments)
            > MAX_SESSION_SCRATCH_BYTES
            or reserved_files + sum(reservation.file_count for reservation in commitments)
            > MAX_SESSION_SCRATCH_FILES
        ):
            raise RuntimeFailure(
                "LIMIT_EXCEEDED", "Reservations exceed the session scratch ceiling"
            )
        usage = self._scratch_commitment()
        protected = (
            self._protected_sources
            | self._active_capture_scratch.keys()
            | ({protected_root} if protected_root is not None else set())
        )
        while (
            usage.size_bytes + reserved_bytes > MAX_SESSION_SCRATCH_BYTES
            or usage.file_count + reserved_files > MAX_SESSION_SCRATCH_FILES
        ):
            if self._evict_oldest_analysis(protected_roots=tuple(protected)):
                usage = self._scratch_commitment()
                continue
            removable = next(
                (
                    key
                    for key, entry in self.scratch_artifacts.items()
                    if not any(self._scratch_paths_overlap(entry.path, root) for root in protected)
                ),
                None,
            )
            if removable is None:
                raise RuntimeFailure(
                    "LIMIT_EXCEEDED", "Request exceeded the session scratch ceiling"
                )
            self._remove_scratch_artifact(self.scratch_artifacts.pop(removable).path)
            usage = self._scratch_commitment()

    def analyze(
        self,
        operation: str,
        sources: Sequence[Source],
        arguments: Mapping[str, Any],
        *,
        limits: RequestLimits | None = None,
        continuation: str | None = None,
    ) -> dict[str, Any]:
        with self._analysis_scope():
            return self._analyze(
                operation, sources, arguments, limits=limits, continuation=continuation
            )

    @contextmanager
    def _analysis_scope(self) -> Iterator[None]:
        self._require_active_session()
        protected = self._protected_sources.copy()
        retained_artifacts = dict(self.scratch_artifacts)
        try:
            yield
        except BaseException as error:
            self._discard_unretained_scratch(retained_artifacts)
            if (
                isinstance(error, RuntimeFailure)
                and error.code in {"REPOSITORY_CORRUPTION", "UNSUPPORTED_REPOSITORY_FORMAT"}
                and "store_identifier" not in error.details
            ):
                # Deep replay reads raise plain failures; attach store recovery details once.
                enriched = self._repository_failure(RepositoryError(error.code, error.message))
                enriched.details = {**enriched.details, **error.details}
                enriched.retryable, enriched.remediation = error.retryable, error.remediation
                raise enriched from error
            raise
        finally:
            self._protected_sources = protected

    def _discard_unretained_scratch(self, previous: Mapping[_ScratchKey, _ScratchArtifact]) -> None:
        for key, entry in tuple(self.scratch_artifacts.items()):
            if previous.get(key) != entry and not self._analysis_retains_scratch(entry.path):
                self._remove_scratch_artifact(self.scratch_artifacts.pop(key).path)

    def _analyze(  # noqa: C901 - validation and bounded projection remain one transaction
        self,
        operation: str,
        sources: Sequence[Source],
        arguments: Mapping[str, Any],
        *,
        limits: RequestLimits | None = None,
        continuation: str | None = None,
        capture_request: dict[str, Any] | None = None,
        capture_reader: NsightComputeReader | None = None,
    ) -> dict[str, Any]:
        spec = OPERATION_BY_NAME.get(operation)
        if spec is None:
            raise RuntimeFailure(
                "UNKNOWN_OPERATION",
                f"Unknown operation: {operation}",
                details={
                    "requested_operation": operation,
                    "available_operations": sorted(OPERATION_BY_NAME),
                    "recovery": "Run `flameox mcp inspect` to select an operation.",
                },
            )
        spec.validate_source_count(
            len(sources),
            formats=(
                source.format
                for source in sources
                if isinstance(source, PathSource) and source.format is not None
            ),
        )
        selected_limits = limits.lowered_against(self.limits) if limits else self.limits
        options = dict(arguments) if isinstance(arguments, Mapping) else arguments
        validated = spec.model.model_validate(options, strict=True)
        for source_index, request_source in enumerate(sources):
            if isinstance(request_source, PathSource) and request_source.format not in (
                None,
                *spec.formats,
            ):
                raise RuntimeFailure(
                    "UNSUPPORTED_FORMAT",
                    f"{operation} does not accept artifact format {request_source.format!r}",
                    details={
                        "operation": operation,
                        "source_index": source_index,
                        "received_format": request_source.format,
                        "accepted_formats": list(spec.formats),
                        "recovery": (
                            "Select one accepted format or inspect the exact options "
                            f"with `flameox mcp inspect --tool {operation}`."
                        ),
                    },
                )
        resolved = self._resolve_sources(sources, selected_limits)
        spec.validate_source_count(len(resolved), formats=(item.format for item in resolved))
        text_fragment_chars = (
            validated.text_fragment_chars if isinstance(validated, PreviewArguments) else None
        )
        if text_fragment_chars is not None and any(
            source.format != "text" or source.is_directory for source in resolved
        ):
            raise RuntimeFailure(
                "INVALID_INPUT", "text_fragment_chars requires text file sources only."
            )
        if spec.name != "preview_artifact" and (
            bad := next((item.format for item in resolved if item.format not in spec.formats), None)
        ):
            raise RuntimeFailure(
                "UNSUPPORTED_FORMAT",
                f"{operation} does not accept artifact format {bad!r}",
                details={
                    "operation": operation,
                    "received_format": bad,
                    "accepted_formats": list(spec.formats),
                    "recovery": (
                        "Select one accepted format or inspect the exact options "
                        f"with `flameox mcp inspect --tool {operation}`."
                    ),
                },
            )
        if isinstance(validated, StaticArguments) and validated.source_root is None:
            validated = validated.model_copy(update={"source_root": str(resolved[0].path.parent)})
        if isinstance(validated, (BenchmarkSummaryArguments, CpuHotspotArguments)):
            validated.validate_formats(item.format for item in resolved)
        native_decoder = self._bind_native_decoder(operation, resolved)
        perfetto_reader = self._bind_perfetto_reader(operation, resolved)
        implementation = self._projection_runtime_identity(operation, resolved)
        if native_decoder is not None:
            implementation[native_decoder.decoder] = native_decoder.projection_identity
        if perfetto_reader is not None:
            implementation["perfetto"] = perfetto_reader.projection_identity
        nsight_reader = None
        if (
            len(resolved) == 1
            and resolved[0].format == "nsight-compute"
            and operation
            in {
                "inspect_gpu_kernel_metrics",
                "compare_kernel_validation",
            }
        ):
            if capture_reader is None and continuation is not None:
                capture_reader = next(
                    (
                        item.capture_reader
                        for item in reversed(self.analyses.values())
                        if item.capture_reader is not None
                        and item.result.get("continuation") == continuation
                    ),
                    None,
                )
            if capture_reader is not None:
                capture_reader = self._revalidate_nsight_reader(capture_reader)
            nsight_reader = capture_reader or self._bind_nsight_reader()
            implementation["nsight-compute"] = nsight_reader.identity
        identity: dict[str, Any] = {
            "operation": operation,
            "inputs": [
                {
                    "path": str(item.path),
                    "sha256": item.sha256,
                    "is_directory": item.is_directory,
                    "format": item.format,
                    "producer": item.producer,
                    "role": item.role,
                }
                for item in resolved
            ],
            "arguments": validated.model_dump(mode="json"),
            "limits": selected_limits.model_dump(mode="json"),
            "projection_implementation": implementation,
        }
        # SARIF resolves paths against the live workspace before its population can be bound.
        live_source_paths = isinstance(validated, StaticArguments)
        projection_key = (
            None if live_source_paths else hashlib.sha256(canonical_bytes(identity)).hexdigest()
        )

        def project() -> _Projection | None:
            if nsight_reader is not None:
                return self._provider_projection(
                    projection_key,
                    lambda: self._nsight_compute_projection(
                        resolved[0], nsight_reader, selected_limits
                    ),
                )
            return self._provider_projection(
                projection_key,
                lambda: self._provider_analysis(
                    operation,
                    resolved,
                    validated.model_dump(mode="python"),
                    max_rows=MAX_ROWS + 1,
                    limits=selected_limits,
                    native_decoder=native_decoder,
                    perfetto_reader=perfetto_reader,
                ),
            )

        projection = project() if live_source_paths else None
        if projection is not None:
            identity = {
                **identity,
                "projection_implementation": {
                    **implementation,
                    "candidate_population": projection.digest,
                },
            }
        default_offset = validated.offset if isinstance(validated, PreviewArguments) else 0
        bind_projection = spec.name != "preview_artifact"
        position = analysis_position(
            continuation, identity, default_offset, bind_projection=bind_projection
        )
        offset = position.offset
        analysis_request = {**identity, "offset": offset}
        replay_sources = [
            requested.model_dump(mode="json", exclude_none=True)
            if isinstance(requested, EvidenceSource)
            else {
                "kind": "path",
                "path": str(item.path),
                # Generic previews can infer a native reader outside the public format enum.
                "format": item.format if item.format in spec.formats else None,
                "producer": item.producer,
                "expected_sha256": item.sha256,
            }
            for requested, item in zip(sources, resolved, strict=True)
        ]
        analysis_key: list[object] = [analysis_request, replay_sources, capture_request]
        if position.projection_digest is not None:
            analysis_key.append(position.projection_digest)
        analysis_id = hashlib.sha256(
            self.session_id.encode() + canonical_bytes(analysis_key)
        ).hexdigest()
        if cached := self.analyses.get(analysis_id):
            self.analyses.move_to_end(analysis_id)
            return self._copy_result(cached.result)
        if projection is None:
            projection = project()
        if projection is None and bind_projection:
            raise RuntimeFailure(
                "UNSUPPORTED_FORMAT",
                f"No typed {operation} provider accepts the supplied inputs",
            )
        if projection is None:
            try:
                rows, observed, complete = self._read_rows(
                    resolved,
                    offset,
                    selected_limits.max_rows,
                    text_fragment_chars=text_fragment_chars,
                )
            except DomainError as error:
                raise RuntimeFailure(error.code.value, error.message) from error
            except OSError as error:
                raise NativeSourceIOError(
                    "Could not read the admitted input for preview."
                ) from error
            except (
                ijson.JSONError,
                InvalidOperation,
                csv.Error,
                ValueError,
                RecursionError,
                ProviderFailure,
            ) as error:
                raise RuntimeFailure(
                    "DECODE_FAILURE", "Artifact preview could not decode the input."
                ) from error
            if (continuation is not None or offset > 0) and offset >= observed:
                raise RuntimeFailure("INVALID_INPUT", "Offset is beyond the available evidence")
            continuation_available = not complete
            truncation_reason = "row_limit" if continuation_available else None
            blocks: list[dict[str, Any]] = [
                {
                    "type": "metrics",
                    "values": {"input_count": len(resolved), "row_count": len(rows)},
                },
                {"type": "table", "rows": rows},
            ]
            provider_identity = {"id": "flameox", "version": __version__}
            limitations = [spec.limitation]
            if text_fragment_chars is not None:
                limitations.append(
                    "Text fragments use UTF-8 replacement decoding and LF-delimited lines; "
                    "offsets count fragments, not bytes. "
                    "Native artifacts retain the original bytes."
                )
        else:
            provider_analysis = projection.analysis
            provider_rows = provider_analysis.blocks[-1]["rows"]
            if not isinstance(provider_rows, list):
                raise RuntimeFailure("DECODE_FAILURE", "Provider table block is invalid")
            rows = provider_rows[offset : offset + selected_limits.max_rows]
            observed = provider_analysis.rows_observed
            next_offset = offset + len(rows)
            continuation_available = next_offset < len(provider_rows)
            if bind_projection and (continuation_available or continuation is not None):
                position.verify_projection(projection.digest)
            if continuation is not None and offset >= len(provider_rows):
                raise RuntimeFailure(
                    "INVALID_INPUT", "Continuation offset is beyond the available evidence"
                )
            if continuation_available:
                truncation_reason = "row_limit"
            elif not provider_analysis.complete:
                truncation_reason = "provider_limit"
            else:
                truncation_reason = None
            complete = truncation_reason is None and provider_analysis.source_complete
            blocks = [*provider_analysis.blocks[:-1], {"type": "table", "rows": rows}]
            provider_identity = {
                "id": provider_analysis.provider_id,
                "version": provider_analysis.provider_version,
            }
            limitations = list(provider_analysis.limitations)
        for source in resolved:
            verify_source_identity(source)
        result: dict[str, Any] = {
            "analysis_id": analysis_id,
            "operation": operation,
            "provider": provider_identity,
            "inputs": [item.public() for item in resolved],
            "blocks": blocks,
            "coverage": {
                "rows_returned": len(rows),
                "rows_observed": observed,
                "complete": complete,
            },
            "truncation": None,
            "limitations": limitations,
            "continuation": None,
        }
        if continuation_available:
            result["continuation"] = analysis_continuation(
                identity,
                offset + len(rows),
                projection_digest=projection.digest
                if projection is not None and bind_projection
                else None,
            )
        if truncation_reason is not None:
            result["truncation"] = {
                "reason": truncation_reason,
                "next_offset": offset + len(rows),
            }
        body = {
            "evidence_kind": "capture" if capture_request is not None else "analysis",
            "operation": operation,
            "provider": result["provider"],
            "inputs": [
                {
                    "sha256": item.sha256,
                    "size_bytes": item.size_bytes,
                    "format": item.format,
                    "role": item.role,
                }
                for item in resolved
            ],
            "capture_request": capture_request,
            "analysis_request": analysis_request,
            "episode": {"created_at": datetime.now(UTC).isoformat()},
            "coverage": result["coverage"],
            "limitations": result["limitations"],
        }
        validated_result = AnalysisResult.model_validate(result).model_dump(
            mode="json", exclude_none=False
        )
        if (
            projection is not None
            and projection_key is not None
            and projection_key not in self._projections
        ):
            self._cache_projection(projection_key, projection)
        self._cache_analysis(
            analysis_id,
            CachedAnalysis(
                validated_result,
                resolved,
                body,
                replay_sources=replay_sources,
                analysis_source_indices=list(range(len(resolved))),
                capture_reader=capture_reader,
            ),
        )
        return self._copy_result(validated_result)

    def _nsight_compute_projection(
        self, source: NativeSource, reader: NsightComputeReader, limits: RequestLimits
    ) -> ProviderAnalysis:
        worker_bytes, worker_files = self.nsight_compute.worker_scratch_budget(
            limits.max_output_bytes
        )
        self._prune_scratch(
            reserved_bytes=source.size_bytes + worker_bytes, reserved_files=1 + worker_files
        )
        try:
            return self.nsight_compute.analyze(
                source,
                reader=reader,
                max_rows=MAX_ROWS + 1,
                timeout_seconds=limits.timeout_seconds,
                maximum_rss_bytes=limits.max_memory_bytes,
                maximum_output_bytes=limits.max_output_bytes,
            )
        except OSError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not stage or read the admitted Nsight Compute report."
            ) from error

    def _provider_projection(
        self,
        projection_key: str | None,
        decode: Callable[[], ProviderAnalysis | None],
    ) -> _Projection | None:
        if projection_key is not None and (cached := self._projections.get(projection_key)):
            self._projections.move_to_end(projection_key)
            return cached
        try:
            analysis = canonical_provider_projection(decode())
            return _Projection.from_analysis(analysis) if analysis is not None else None
        except ProviderFailure as error:
            raise RuntimeFailure(
                error.code,
                error.message,
                retryable=error.retryable,
                details=error.details,
                remediation=error.remediation,
            ) from error
        except DomainError as error:
            raise RuntimeFailure(
                error.code.value,
                error.message,
                retryable=error.retryable,
                remediation=error.remediation,
            ) from error

    def _bind_nsight_reader(self, executable: Path | None = None) -> NsightComputeReader:
        try:
            return self.nsight_compute.bind_reader(executable)
        except ProviderFailure as error:
            raise RuntimeFailure(
                error.code, error.message, details=error.details, remediation=error.remediation
            ) from error

    def _revalidate_nsight_reader(self, reader: NsightComputeReader) -> NsightComputeReader:
        try:
            return self.nsight_compute.revalidate_reader(reader)
        except ProviderFailure as error:
            raise RuntimeFailure(
                error.code, error.message, details=error.details, remediation=error.remediation
            ) from error

    def _bind_native_decoder(
        self, operation: str, sources: Sequence[NativeSource]
    ) -> BoundNativeDecoder | None:
        if len(sources) != 1:
            return None
        source = sources[0]
        decoder: TraceExport | Literal["perf"] | None
        if source.format == "perf-data" and operation == "rank_cpu_hotspots":
            decoder = "perf"
        else:
            decoder = TraceExport.for_projection(source.format, operation)
        if decoder is None:
            return None
        cwd = source.path.parent
        search_path = os.environ.get("PATH")
        executable = self._require_host_tool(
            decoder, cwd=cwd, environment={} if search_path is None else {"PATH": search_path}
        )
        return BoundNativeDecoder(decoder, executable, source, search_path)

    def _bind_perfetto_reader(
        self, operation: str, sources: Sequence[NativeSource]
    ) -> PerfettoReader | None:
        if len(sources) != 1 or not self.perfetto.supports(operation, sources[0].format):
            return None
        try:
            return self.perfetto.bind_reader()
        except ProviderFailure as error:
            raise RuntimeFailure(
                error.code, error.message, details=error.details, remediation=error.remediation
            ) from error
        except (OSError, RuntimeError, DomainError) as error:
            raise RuntimeFailure(
                "UNAVAILABLE_CAPABILITY", "Could not identify the selected external trace reader"
            ) from error

    def _projection_runtime_identity(
        self, operation: str, sources: Sequence[NativeSource]
    ) -> dict[str, str]:
        identity = {"flameox": __version__}
        if operation in NVBENCH_OPERATIONS and all(
            source.format == "nvbench" for source in sources
        ):
            identity["nvbench_state_label"] = "reserved-metadata-v1"
        if operation in {"preview_artifact", "inspect_triton_autotune"} and any(
            source.is_directory for source in sources
        ):
            identity["directory_order"] = "posix-parts-v1"
        if operation == "inspect_trace_window" and any(
            source.format == "otlp" for source in sources
        ):
            identity["otlp_window"] = "valid-interval-v1"
        if operation in NSYS_OPERATIONS and any(
            source.format in {"nsys-parquet", "nsys-rep"} for source in sources
        ):
            identity["nsys_table_order"] = "filename-v1"
        return identity

    async def capture_and_analyze(
        self,
        target: CaptureTarget,
        operation: str,
        *,
        experiment: ExperimentDesign | None = None,
        limits: RequestLimits | None = None,
        progress: Any | None = None,
        preserve: bool = False,
    ) -> dict[str, Any]:
        result, _ = await self._capture_analysis_page(
            target,
            operation,
            experiment=experiment,
            limits=limits,
            progress=progress,
            preserve=preserve,
            include_next_request=False,
        )
        return result

    async def capture_analysis_page(
        self,
        target: CaptureTarget,
        operation: str,
        *,
        experiment: ExperimentDesign | None = None,
        limits: RequestLimits | None = None,
        progress: Any | None = None,
        preserve: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Capture and derive any next-page request under the same runtime ownership."""

        return await self._capture_analysis_page(
            target,
            operation,
            experiment=experiment,
            limits=limits,
            progress=progress,
            preserve=preserve,
            include_next_request=True,
        )

    async def _capture_analysis_page(  # noqa: C901 - capture lifecycle keeps failure artifacts together
        self,
        target: CaptureTarget,
        operation: str,
        *,
        experiment: ExperimentDesign | None = None,
        limits: RequestLimits | None = None,
        progress: Any | None = None,
        preserve: bool = False,
        include_next_request: bool,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        self._require_active_session()
        # The caller can keep editing its models while this request awaits progress or I/O.
        target = CaptureTarget.model_validate(target.model_dump(mode="python"))
        if experiment is not None:
            experiment = ExperimentDesign.model_validate(experiment.model_dump(mode="python"))
        plan = plan_capture(
            target, operation, experiment=experiment, limits=limits, server_limits=self.limits
        )
        target = plan.target
        selected_limits = plan.limits
        capture_arguments = plan.capture_arguments
        sequence = plan.sequence
        mode = "experiment" if experiment is not None else "single"
        total = len(sequence)
        has_oracle = experiment is not None and experiment.semantic_oracle is not None
        full_output = (
            target.console_output == "full" or target.provider_id == "direct" or has_oracle
        )
        full_oracle_output = target.console_output == "full"
        cwd = self._resolve_capture_cwd(target.cwd)
        async with self._capture_scope() as request_scratch:

            def admit() -> AdmittedCapture:
                bound_captures: list[BoundCapture] = []
                probed_workloads: set[tuple[ResolvedExecutable, frozenset[tuple[str, str]]]] = set()
                for sequence_number, block, case in sequence:
                    argv = case.argv or target.argv
                    environment = plan.case_environments[case.name]
                    directory = request_scratch / f"case-{sequence_number:04d}"
                    workload_binding = self._require_host_tool(
                        argv[0], cwd=cwd, environment={**os.environ, **environment}
                    )
                    workload_key = (workload_binding, frozenset(environment.items()))
                    if target.provider_id == "nvbench" and workload_key not in probed_workloads:
                        self._require_nvbench(
                            workload_binding, environment, cwd, target.budget, selected_limits
                        )
                        probed_workloads.add(workload_key)
                    pinned_argv = [str(workload_binding.invocation_path), *argv[1:]]
                    invocation = build_capture_invocation(
                        target.provider_id,
                        pinned_argv,
                        environment,
                        capture_arguments,
                        directory,
                        self._require_managed_executable,
                    )
                    if workload_key not in probed_workloads:
                        self._require_workload_python_provider(
                            target.provider_id, argv, environment, cwd=cwd
                        )
                        probed_workloads.add(workload_key)
                    collector_binding = (
                        workload_binding
                        if target.provider_id == "nvbench"
                        else self._require_host_tool(
                            invocation.argv[0],
                            cwd=cwd,
                            environment={**os.environ, **invocation.environment},
                            provider_id=target.provider_id,
                        )
                    )
                    ncu_reader = (
                        self._bind_nsight_reader(collector_binding.invocation_path)
                        if target.provider_id == "nsight-compute"
                        else None
                    )
                    self.dependencies.verify_capture_binding(target.provider_id, collector_binding)
                    oracle_binding = None
                    if experiment is not None and experiment.semantic_oracle is not None:
                        oracle_binding = self._require_host_tool(
                            experiment.semantic_oracle[0],
                            cwd=cwd,
                            environment={**os.environ, **environment},
                        )
                    bound_captures.append(
                        BoundCapture(
                            sequence_number,
                            block,
                            case,
                            argv,
                            environment,
                            directory,
                            invocation,
                            collector_binding,
                            workload_binding,
                            oracle_binding,
                            ncu_reader,
                        )
                    )
                receipts = [
                    item.provenance(cwd)
                    | terminal_metadata_envelope(
                        full_output=full_output,
                        max_output_bytes=selected_limits.max_output_bytes,
                        artifact_role=artifact.role
                        if (artifact := item.invocation.artifact) is not None
                        else None,
                        workload_returncode=item.invocation.returncode_scope == "workload",
                        oracle_argv=experiment.semantic_oracle if experiment else None,
                        full_oracle_output=full_oracle_output,
                    )
                    for item in bound_captures
                ]
                request_bytes = len(
                    canonical_bytes(self._capture_request_body(target, mode, experiment, receipts))
                )
                remaining = selected_limits.max_provenance_bytes - request_bytes
                if remaining < 0:
                    raise RuntimeFailure(
                        "LIMIT_EXCEEDED", "Capture provenance exceeds max_provenance_bytes"
                    )
                diagnostic_streams = (
                    2 * total * (int(not full_output) + int(has_oracle and not full_oracle_output))
                )
                # JSON escaping expands each retained source byte by at most six bytes.
                diagnostic_bytes = (
                    min(MAX_CAPTURE_DIAGNOSTIC_BYTES, remaining // (6 * diagnostic_streams))
                    if diagnostic_streams
                    else 0
                )
                self._reserve_capture_capacity(
                    bound_captures,
                    request_scratch=request_scratch,
                    full_output=full_output,
                    full_oracle_output=has_oracle and full_oracle_output,
                    limits=selected_limits,
                )
                request_scratch.mkdir()
                for item in bound_captures:
                    item.directory.mkdir()
                    item.invocation.prepare_support()
                if isinstance(capture_arguments, PerfCaptureArguments) and sys.platform == "linux":
                    checked: set[tuple[ResolvedExecutable, frozenset[tuple[str, str]]]] = set()
                    for item in bound_captures:
                        key = (item.collector_binding, frozenset(item.environment.items()))
                        if key not in checked:
                            self._check_perf_access(
                                item, capture_arguments, cwd, target.budget, selected_limits
                            )
                            checked.add(key)
                return AdmittedCapture(tuple(bound_captures), diagnostic_bytes)

            admitted = await self.run_in_request(admit)
            captured: list[NativeSource] = []
            analysis_sources: list[NativeSource] = []
            executions: list[dict[str, Any]] = []
            for item in admitted.executions:
                sequence_number, block, case = item.sequence_number, item.block, item.case
                role_prefix = capture_role_prefix(sequence_number)
                if progress is not None and not await report_progress(
                    progress, sequence_number - 1, total, f"capture {case.name} block {block}"
                ):
                    progress = None
                environment, directory = item.environment, item.directory
                invocation = item.invocation
                binding = item.collector_binding
                try:
                    self._revalidate_executable(item.workload_binding)
                    request = ExecutionRequest(
                        argv=invocation.argv,
                        executable_binding=binding,
                        cwd=cwd,
                        environment_allowlist=("PATH",),
                        environment_overrides=invocation.environment,
                        allowed_working_roots=(cwd,),
                        timeout_seconds=target.budget.timeout_seconds,
                        max_output_bytes=selected_limits.max_output_bytes,
                        diagnostic_bytes=None if full_output else admitted.diagnostic_bytes,
                        output_directory=request_scratch / f"console-{sequence_number:04d}"
                        if full_output
                        else None,
                        output_root=request_scratch if full_output else None,
                        resource_policy=await self.run_in_request(
                            partial(
                                self._capture_resource_policy,
                                selected_limits,
                                budget=target.budget,
                                writable_root=directory,
                            )
                        ),
                    )
                    attempt = CaptureProcessAttempt(await self.broker.run(request))
                except ProcessExecutionError as error:
                    attempt = CaptureProcessAttempt(error)
                except (DomainError, RuntimeFailure) as error:
                    if not executions:
                        raise
                    attempt = CaptureProcessAttempt(error)
                output_sources: list[NativeSource] = []
                console_metadata: dict[str, Any] = {}
                if (receipt := attempt.receipt) is not None:
                    output_sources, console_metadata = await self.run_in_request(
                        partial(
                            self._capture_console_output,
                            receipt,
                            provider_id=target.provider_id,
                            role_prefix=role_prefix,
                        )
                    )
                captured.extend(output_sources)
                if target.provider_id == "direct":
                    analysis_sources.extend(output_sources)
                missing_artifact_roles: list[str] = []
                artifact_rejections: list[dict[str, str]] = []
                artifact_failure: ArtifactFailure | None = None
                if (artifact := invocation.artifact) is not None:
                    native_output = await self.run_in_request(
                        partial(
                            collect_capture_artifact,
                            artifact,
                            provider_id=target.provider_id,
                            max_bytes=MAX_SESSION_SCRATCH_BYTES,
                            max_files=MAX_SESSION_SCRATCH_FILES,
                        )
                    )
                    match native_output:
                        case CapturedNativeOutput(sources):
                            for native in sources:
                                captured_native = replace(native, role=role_prefix + native.role)
                                if native.format == "perf-data" and native.size_bytes == 0:
                                    # Even a sample-free profile has a header. Keep the
                                    # failed collector's placeholder out of the decoder.
                                    if attempt.returncode:
                                        captured.append(captured_native)
                                    else:
                                        artifact_failure = CaptureFailureReason.MISSING
                                        missing_artifact_roles.append(native.role)
                                    continue
                                captured.append(captured_native)
                                analysis_sources.append(captured_native)
                        case MissingNativeOutput(role):
                            artifact_failure = CaptureFailureReason.MISSING
                            missing_artifact_roles.append(role)
                        case RejectedNativeOutput(role, code):
                            artifact_failure = CaptureFailureReason.REJECTED
                            artifact_rejections.append(artifact_rejection(role, code))
                            await self.run_in_request(
                                partial(
                                    self._discard_rejected_capture_directory,
                                    directory,
                                    request_scratch,
                                )
                            )
                process = attempt.process
                returncode = attempt.returncode
                verdict = assess_capture(
                    returncode,
                    attempt.failure_code,
                    artifact_failure=artifact_failure,
                )
                oracle: dict[str, Any] | None = None
                if (
                    isinstance(verdict, CaptureSucceeded)
                    and experiment is not None
                    and experiment.semantic_oracle is not None
                ):
                    oracle_argv = experiment.semantic_oracle
                    sink = receipt.output_sink if receipt is not None else None
                    if sink is None:
                        raise RuntimeFailure(
                            "EXECUTION_FAILURE", "Semantic oracle requires disk-backed output."
                        )
                    oracle_environment = {
                        **environment,
                        SEMANTIC_ORACLE_STDOUT_ENV: str(sink.stdout_path),
                        SEMANTIC_ORACLE_STDERR_ENV: str(sink.stderr_path),
                    }
                    oracle_binding = item.oracle_binding
                    assert oracle_binding is not None
                    try:
                        oracle_request = ExecutionRequest(
                            argv=tuple(oracle_argv),
                            executable_binding=oracle_binding,
                            cwd=cwd,
                            environment_allowlist=("PATH",),
                            environment_overrides=oracle_environment,
                            allowed_working_roots=(cwd,),
                            timeout_seconds=target.budget.timeout_seconds,
                            max_output_bytes=selected_limits.max_output_bytes,
                            diagnostic_bytes=None
                            if full_oracle_output
                            else admitted.diagnostic_bytes,
                            output_directory=request_scratch
                            / f"oracle-console-{sequence_number:04d}"
                            if full_oracle_output
                            else None,
                            output_root=request_scratch if full_oracle_output else None,
                            resource_policy=await self.run_in_request(
                                partial(
                                    self._capture_resource_policy,
                                    selected_limits,
                                    budget=target.budget,
                                    writable_root=directory,
                                )
                            ),
                        )
                        oracle_attempt = CaptureProcessAttempt(
                            await self.broker.run(oracle_request)
                        )
                    except (DomainError, RuntimeFailure) as error:
                        oracle_attempt = CaptureProcessAttempt(error)
                    oracle_metadata: dict[str, Any] = {}
                    if (oracle_receipt := oracle_attempt.receipt) is not None:
                        oracle_sources, oracle_metadata = await self.run_in_request(
                            partial(
                                self._capture_console_output,
                                oracle_receipt,
                                provider_id=target.provider_id,
                                role_prefix=role_prefix + "oracle_",
                            )
                        )
                        captured.extend(oracle_sources)
                    oracle_process = oracle_attempt.process
                    oracle_returncode = oracle_attempt.returncode
                    oracle_verdict = oracle_status(oracle_returncode, oracle_attempt.failure_code)
                    verdict = verdict.after_oracle(oracle_verdict)
                    oracle = {
                        "argv": oracle_argv,
                        "returncode": oracle_returncode,
                        "status": oracle_verdict,
                        "failure_code": oracle_attempt.failure_code,
                        "limit": self._terminated_limit(
                            oracle_process, selected_limits, target.budget
                        )
                        if oracle_process is not None
                        else None,
                        **oracle_metadata,
                    }
                await self.run_in_request(
                    partial(self._prune_scratch, protected_root=request_scratch)
                )
                executions.append(
                    {
                        **item.provenance(cwd),
                        "returncode": returncode,
                        "workload_returncode": returncode
                        if invocation.returncode_scope == "workload"
                        else None,
                        "status": verdict.status,
                        "failure_code": verdict.failure_code,
                        **console_metadata,
                        "missing_artifact_roles": missing_artifact_roles,
                        "artifact_rejections": artifact_rejections,
                        "semantic_oracle": oracle,
                        "wall_time_ns": process.wall_time_ns if process else None,
                        "containment": attempt.containment,
                        "limit": self._terminated_limit(process, selected_limits, target.budget)
                        if process
                        else None,
                    }
                )
                self._check_capture_provenance_capacity(
                    target=target,
                    mode=mode,
                    experiment=experiment,
                    executions=executions,
                    limit=selected_limits.max_provenance_bytes,
                )
                if progress is not None and not await report_progress(
                    progress, sequence_number, total, f"captured {case.name} block {block}"
                ):
                    progress = None

            def finish_analysis() -> tuple[dict[str, Any], dict[str, Any] | None] | RuntimeFailure:
                self._active_capture_scratch[request_scratch] = _CaptureSettled()
                try:
                    if not analysis_sources:
                        raise RuntimeFailure(
                            "EXECUTION_FAILURE",
                            "Capture produced no native artifacts for the requested analysis.",
                            details={"provider_id": target.provider_id},
                        )
                    with self._analysis_scope():
                        result = self._analyze(
                            operation,
                            [
                                PathSource(
                                    path=str(item.path),
                                    format=item.format,
                                    producer=item.producer,
                                    expected_sha256=item.sha256,
                                )
                                for item in analysis_sources
                            ],
                            target.analysis_arguments,
                            limits=selected_limits,
                            capture_request=self._capture_request_body(
                                target, mode, experiment, executions
                            ),
                            capture_reader=(
                                admitted.executions[0].ncu_reader if admitted.executions else None
                            ),
                        )
                except RuntimeFailure as error:
                    if (not analysis_sources or target.provider_id == "perf") and (
                        diagnostic := capture_diagnostics.collector_denial(
                            target.provider_id,
                            (
                                (item["returncode"], item.get("console_diagnostics"))
                                for item in executions
                            ),
                            {source.role: source.path for source in captured},
                            request_scratch,
                        )
                    ):
                        guidance = capture_diagnostics.GUIDANCE[diagnostic]
                        error = RuntimeFailure(
                            error.code,
                            f"{error.message} {guidance}" if analysis_sources else guidance,
                            details={**error.details, "collector_diagnostic": diagnostic},
                            retryable=error.retryable,
                            remediation=error.remediation,
                        )
                    cached = self._failed_capture_analysis(
                        target=target,
                        operation=operation,
                        mode=mode,
                        experiment=experiment,
                        executions=executions,
                        captured=captured,
                        analysis_sources=analysis_sources,
                        limits=selected_limits,
                        failure=error,
                    )
                    result = cached.result
                else:
                    cached = self.analyses[str(result["analysis_id"])]
                    if target.provider_id == "py-spy":
                        py_spy_arguments = cast(PySpyCaptureArguments, capture_arguments)
                        process_scope = (
                            "the target and newly created Python subprocesses"
                            if py_spy_arguments.subprocesses
                            else "the target process only"
                        )
                        result["limitations"].append(
                            f"py-spy sampled {process_scope}; sampled stacks are not complete "
                            "process-tree execution evidence."
                        )
                    cached.sources = captured
                    cached.analysis_source_indices = self._captured_source_indices(
                        captured, analysis_sources
                    )
                    cached.manifest_body["capture_request"] = self._capture_request_body(
                        target, mode, experiment, executions
                    )
                result = self._finalize_capture_result(
                    result,
                    cached,
                    operation=operation,
                    mode=mode,
                    experiment=experiment,
                    executions=executions,
                )
                if preserve:
                    try:
                        result["preserved"] = self.preserve_evidence(str(result["analysis_id"]))
                    except RuntimeFailure as error:
                        # A native read failure while saving keeps IO_FAILURE, but the capture
                        # itself completed and must stay available for a publication retry.
                        if not isinstance(error, NativeSourceIOError) and error.code not in {
                            "REPOSITORY_CORRUPTION",
                            "UNSUPPORTED_REPOSITORY_FORMAT",
                            "REPOSITORY_IO_FAILURE",
                        }:
                            raise
                        error.details["analysis_id"] = result["analysis_id"]
                        error.remediation = (
                            *error.remediation,
                            "Capture completed and remains available under analysis_id. "
                            "If the configured store is unusable, call rescue_evidence with "
                            "that handle and a new evidence directory. Retry publication "
                            "without repeating the capture.",
                        )
                        return error
                self._prune_scratch(protected_root=request_scratch)
                next_request = self.next_analysis_request(result) if include_next_request else None
                return result, next_request

            completed = await self.run_in_request(finish_analysis)
        if isinstance(completed, RuntimeFailure):
            raise completed
        return completed

    @staticmethod
    def _capture_console_output(
        receipt: ExecutionOutcome | ProcessExecutionError, *, provider_id: str, role_prefix: str
    ) -> tuple[list[NativeSource], dict[str, Any]]:
        diagnostics = receipt.diagnostic_output
        if diagnostics is not None:
            metadata = ConsoleDiagnostics.model_validate(
                diagnostics.as_details()
                | {
                    "stdout": (receipt.stdout or b"").decode("utf-8", errors="replace"),
                    "stderr": (receipt.stderr or b"").decode("utf-8", errors="replace"),
                }
            )
            return [], {"console_diagnostics": metadata.model_dump(mode="json")}
        sink = receipt.output_sink
        if sink is None:
            if isinstance(receipt, ProcessExecutionError):
                return [], {}
            raise RuntimeFailure("EXECUTION_FAILURE", "Capture did not return disk-backed output.")
        sources, streams = AnalysisRuntime._capture_output_sources(
            sink, provider_id=provider_id, role_prefix=role_prefix
        )
        return sources, {"output_streams": streams.model_dump(mode="json")}

    @staticmethod
    def _capture_output_sources(
        sink: OutputSink, *, provider_id: str, role_prefix: str
    ) -> tuple[list[NativeSource], OutputStreams]:
        sources = []
        for role, path, expected_size in (
            ("stdout", sink.stdout_path, sink.stdout_bytes),
            ("stderr", sink.stderr_path, sink.stderr_bytes),
        ):
            try:
                digest, size = sha256_file(path, max_bytes=expected_size)
            except RuntimeFailure as error:
                if error.code != "LIMIT_EXCEEDED":
                    raise
                raise RuntimeFailure(
                    "MISSING_OR_CHANGED_INPUT", "Captured output changed after broker settlement."
                ) from error
            if size != expected_size:
                raise RuntimeFailure(
                    "MISSING_OR_CHANGED_INPUT", "Captured output changed after broker settlement."
                )
            sources.append(
                NativeSource(path, digest, size, "text", provider_id, role_prefix + role)
            )
        return sources, OutputStreams(
            stdout_bytes=sink.stdout_bytes,
            stderr_bytes=sink.stderr_bytes,
            stdout_complete=sink.stdout_complete,
            stderr_complete=sink.stderr_complete,
            io_error=sink.io_error,
        )

    def _failed_capture_analysis(
        self,
        *,
        target: CaptureTarget,
        operation: str,
        mode: str,
        experiment: ExperimentDesign | None,
        executions: list[dict[str, Any]],
        captured: list[NativeSource],
        analysis_sources: list[NativeSource],
        limits: RequestLimits,
        failure: RuntimeFailure,
    ) -> CachedAnalysis:
        capture_request = self._capture_request_body(target, mode, experiment, executions)
        failure_body = {
            "code": failure.code,
            "message": failure.message,
            "details": {**failure.details, "analysis_source_count": len(analysis_sources)},
        }
        analysis_request = {
            "operation": operation,
            "inputs": [
                {
                    "path": str(item.path),
                    "sha256": item.sha256,
                    "is_directory": item.is_directory,
                    "format": item.format,
                    "producer": item.producer,
                    "role": item.role,
                }
                for item in analysis_sources
            ],
            "arguments": target.analysis_arguments,
            "limits": limits.model_dump(mode="json"),
            "failure": failure_body,
        }
        analysis_id = hashlib.sha256(
            self.session_id.encode()
            + canonical_bytes(capture_request)
            + canonical_bytes(analysis_request)
            + canonical_bytes([item.sha256 for item in captured])
        ).hexdigest()
        result: dict[str, Any] = {
            "analysis_id": analysis_id,
            "operation": operation,
            "provider": {"id": "flameox-capture", "version": __version__},
            "inputs": [item.public() for item in captured],
            "blocks": [
                {
                    "type": "metrics",
                    "values": {
                        "captured_artifact_count": len(captured),
                        "analysis_succeeded": False,
                    },
                },
                {"type": "table", "rows": []},
            ],
            "coverage": {"rows_returned": 0, "rows_observed": 0, "complete": False},
            "truncation": None,
            "limitations": [
                "Requested analysis failed; inspect the capture outcome and retained diagnostics. "
                "Artifact analysis produced no claims."
            ],
            "continuation": None,
            "analysis_failure": failure_body,
        }
        manifest_body = {
            "evidence_kind": "capture",
            "operation": operation,
            "provider": result["provider"],
            "inputs": [
                {
                    "sha256": item.sha256,
                    "size_bytes": item.size_bytes,
                    "format": item.format,
                    "role": item.role,
                }
                for item in captured
            ],
            "capture_request": capture_request,
            "analysis_request": analysis_request,
            "episode": {"created_at": datetime.now(UTC).isoformat()},
            "coverage": result["coverage"],
            "limitations": result["limitations"],
        }
        analysis_source_indices = self._captured_source_indices(captured, analysis_sources)
        return CachedAnalysis(
            result,
            captured,
            manifest_body,
            replay_sources=[],
            analysis_source_indices=analysis_source_indices,
        )

    def _finalize_capture_result(
        self,
        result: dict[str, Any],
        cached: CachedAnalysis,
        *,
        operation: str,
        mode: str,
        experiment: ExperimentDesign | None,
        executions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        result["capture"] = {
            "mode": mode,
            "requested_operation": operation,
            "executions": executions,
            "outcome": self._capture_outcome(executions),
        }
        if experiment is not None:
            comparison_blocks, experiment_limitations = experiment_blocks(experiment, executions)
            result["blocks"].extend(canonical_result_value(comparison_blocks))
            result["limitations"].extend(experiment_limitations)
        validated_result = AnalysisResult.model_validate(result).model_dump(
            mode="json", exclude_none=False
        )
        cached.result = validated_result
        cached.manifest_body["coverage"] = self._copy_result(validated_result["coverage"])
        cached.manifest_body["limitations"] = list(validated_result["limitations"])
        self._cache_analysis(validated_result["analysis_id"], cached)
        return self._copy_result(validated_result)

    @staticmethod
    def _capture_request_body(
        target: CaptureTarget,
        mode: str,
        experiment: ExperimentDesign | None,
        executions: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return {
            "target": target.model_dump(mode="json"),
            "mode": mode,
            "experiment": experiment.model_dump(mode="json") if experiment else None,
            "executions": list(executions),
        }

    def _check_capture_provenance_capacity(
        self,
        *,
        target: CaptureTarget,
        mode: str,
        experiment: ExperimentDesign | None,
        executions: Sequence[Mapping[str, Any]],
        limit: int,
    ) -> None:
        if (
            len(canonical_bytes(self._capture_request_body(target, mode, experiment, executions)))
            > limit
        ):
            raise RuntimeFailure(
                "LIMIT_EXCEEDED",
                "Capture provenance exceeds max_provenance_bytes",
            )

    @staticmethod
    def _require_host_tool(
        executable: str,
        *,
        cwd: Path,
        environment: Mapping[str, str],
        provider_id: str | None = None,
    ) -> ResolvedExecutable:
        try:
            return ExecutableResolver().require_host_tool(
                executable, cwd=cwd, environment=dict(environment)
            )
        except DomainError as error:
            code = (
                "UNAVAILABLE_CAPABILITY"
                if error.code is ErrorCode.UNAVAILABLE_CAPABILITY
                else "EXECUTION_FAILURE"
            )
            details = {}
            remediation = error.remediation
            if provider_id in SYSTEM_PROVIDER_GUIDANCE:
                details = {"provider_id": provider_id}
                remediation = (*remediation, SYSTEM_PROVIDER_GUIDANCE[provider_id])
            raise RuntimeFailure(
                code,
                error.message,
                retryable=error.retryable,
                details=details,
                remediation=remediation,
            ) from error

    @staticmethod
    def _revalidate_executable(binding: ResolvedExecutable) -> None:
        try:
            ExecutableResolver().revalidate(binding)
        except DomainError as error:
            raise RuntimeFailure(
                error.code.value,
                error.message,
                retryable=error.retryable,
                details=error.details,
                remediation=error.remediation,
            ) from error

    @staticmethod
    def _managed_executable(name: str) -> str | None:
        candidate = Path(sys.executable).with_name(name)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None

    def _require_managed_executable(self, provider_id: str, name: str) -> str:
        executable = (
            self.dependencies.py_spy_executable() if provider_id == "py-spy" else None
        ) or self._managed_executable(name)
        if executable is None:
            raise RuntimeFailure(
                "UNAVAILABLE_CAPABILITY",
                (
                    f"Managed provider executable is unavailable: {name}. Call "
                    f"prepare_providers with provider_ids=[{provider_id!r}], then follow its "
                    "activation guidance and retry."
                ),
                retryable=True,
                details={"provider_id": provider_id},
                remediation=(
                    "Prepare the managed provider, reconnect if directed, then retry capture.",
                ),
            )
        return executable

    def _require_nvbench(
        self,
        binding: ResolvedExecutable,
        environment: dict[str, str],
        cwd: Path,
        budget: WorkloadBudget,
        limits: RequestLimits,
    ) -> None:
        """Qualify the direct executable without forwarding benchmark arguments."""
        try:
            probe = self.broker.run_sync(
                ExecutionRequest(
                    argv=(str(binding.invocation_path), "--version"),
                    executable_binding=binding,
                    cwd=cwd,
                    environment_overrides=environment,
                    allowed_working_roots=(cwd,),
                    timeout_seconds=min(10, budget.timeout_seconds or 10),
                    max_output_bytes=min(4096, limits.max_output_bytes),
                    resource_policy=ResourcePolicy(
                        filesystem_path=self.scratch,
                        minimum_free_bytes=MINIMUM_FREE_STORAGE_BYTES,
                        maximum_rss_bytes=budget.max_memory_bytes,
                    ),
                )
            )
        except (DomainError, OSError):
            pass
        else:
            self._revalidate_executable(binding)
            if process_exit_code(probe.process.termination) == 0 and re.fullmatch(
                rb"NVBench(?: version)? v?\d+\.\d+\.\d+(?: \([^\r\n]+\))?",
                probe.stdout.strip(),
            ):
                return
        raise RuntimeFailure(
            "UNAVAILABLE_CAPABILITY",
            "NVBench requires a linked benchmark executable whose --version reports NVBench.",
            details={"provider_id": "nvbench"},
            remediation=(
                "Pass the NVBench binary directly as argv[0] and check its --version output.",
            ),
        )

    def _require_workload_python_provider(
        self,
        provider_id: str,
        target_argv: list[str],
        environment: dict[str, str],
        *,
        cwd: Path,
    ) -> None:
        requirement = WORKLOAD_PYTHON_REQUIREMENTS.get(provider_id)
        if requirement is None:
            return
        module, distribution, supported_versions = requirement
        if len(target_argv) < 2:
            return
        try:
            binding = self._require_host_tool(
                target_argv[0],
                cwd=cwd,
                environment={**os.environ, **environment},
            )
            probe = self.broker.run_sync(
                ExecutionRequest(
                    argv=(
                        target_argv[0],
                        "-I",
                        "-c",
                        (
                            "import importlib.metadata as m,importlib.util as u;"
                            f"print(m.version({distribution!r}) "
                            f"if u.find_spec({module!r}) is not None else '')"
                        ),
                    ),
                    executable_binding=binding,
                    cwd=cwd,
                    environment_allowlist=("PATH",),
                    environment_overrides=environment,
                    allowed_working_roots=(cwd,),
                    timeout_seconds=10,
                    max_output_bytes=4_096,
                )
            )
            version = probe.stdout.decode("utf-8", errors="replace").strip()
        except (DomainError, OSError, UnicodeError):
            pass
        else:
            if process_exit_code(probe.process.termination) == 0 and version:
                try:
                    if Version(version) in SpecifierSet(supported_versions):
                        return
                except ValueError:
                    pass
        raise RuntimeFailure(
            "UNAVAILABLE_CAPABILITY",
            (
                f"{distribution} {supported_versions} is not available in the workload "
                f"interpreter {target_argv[0]!r}. Install it into that interpreter without "
                "changing the declared workload environment, then retry."
            ),
        )

    @staticmethod
    def _discard_rejected_capture_directory(directory: Path, request_scratch: Path) -> None:
        """Remove only a rejected, runtime-owned capture directory."""
        if directory.parent != request_scratch:
            return
        if directory.is_symlink():
            directory.unlink()
            return
        if not directory.is_dir():
            return
        shutil.rmtree(directory)

    @staticmethod
    def _captured_source_indices(
        captured: list[NativeSource], analysis_sources: list[NativeSource]
    ) -> list[int]:
        """Retain relational identity even when paths or content identities alias."""

        return [
            next(
                index
                for index, captured_source in enumerate(captured)
                if captured_source is analysis_source
            )
            for analysis_source in analysis_sources
        ]

    def _reserve_capture_capacity(
        self,
        captures: Sequence[BoundCapture],
        *,
        request_scratch: Path,
        full_output: bool,
        full_oracle_output: bool,
        limits: RequestLimits,
    ) -> None:
        stream_pairs = len(captures) * (int(full_output) + int(full_oracle_output))
        reserved_bytes = stream_pairs * limits.max_output_bytes
        reserved_files = 2 * stream_pairs
        for capture in captures:
            invocation = capture.invocation
            if invocation.artifact is not None:
                reserved_bytes += limits.max_output_bytes
                reserved_files += 1
            reserved_bytes += sum(len(content) for _, content in invocation.support_files)
            reserved_files += len(invocation.support_files)
        self._prune_scratch(reserved_bytes=reserved_bytes, reserved_files=reserved_files)
        self._active_capture_scratch[request_scratch] = ScratchReservation(
            reserved_bytes, reserved_files
        )

    def preserve_evidence(self, analysis_id: str) -> dict[str, Any]:
        self._require_active_session()
        cached = self.analyses.get(analysis_id)
        if cached is None:
            raise RuntimeFailure(
                "EXPIRED_SESSION_ANALYSIS",
                "The session analysis is missing or expired",
                remediation=_EXPIRED_ANALYSIS_REMEDIATION,
            )
        state = cached.preservation
        try:
            if state is not None:
                try:
                    if isinstance(state, _PreservationAwaitingSync):
                        state = self.repository.complete_preservation(state.evidence_id)
                    else:
                        self.repository.read(state.evidence_id)
                except RepositoryError as exc:
                    if exc.code != "MISSING_EVIDENCE":
                        raise
                    cached.preservation = state = None
            if state is None:
                state = self.repository.preserve(
                    manifest_body=cached.manifest_body,
                    sources=cached.sources,
                    analysis_source_indices=cached.analysis_source_indices,
                    analysis=self._durable_analysis(cached.result),
                )
        except PublishedEvidenceSyncError as exc:
            cached.preservation = _PreservationAwaitingSync(exc.evidence_id)
            raise self._repository_failure(exc) from exc
        except RepositoryError as exc:
            raise self._repository_failure(exc) from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "Evidence could not be preserved."
            ) from exc
        if cached.preserved is None:
            cached.preservation = state
            self._release_analysis_scratch(cached)
        self.analyses.move_to_end(analysis_id)
        return {"evidence_id": state.evidence_id, "artifact_count": state.artifact_count}

    def preserve_evidence_page(
        self, analysis_id: str
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Preserve an analysis and refresh its handoff after scratch is released."""

        preserved = self.preserve_evidence(analysis_id)
        cached = self.analyses[analysis_id]
        return preserved, self.next_analysis_request(cached.result)

    def analyze_page(
        self,
        operation: str,
        sources: Sequence[Source],
        arguments: Mapping[str, Any],
        *,
        limits: RequestLimits | None = None,
        continuation: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Analyze and derive any next-page request under the same runtime ownership."""

        result = self.analyze(
            operation,
            sources,
            arguments,
            limits=limits,
            continuation=continuation,
        )
        return result, self.next_analysis_request(result)

    def next_analysis_request(
        self,
        result: Mapping[str, Any],
        *,
        preserved_sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        """Return the complete replayable request for a result's next evidence page."""

        self._require_active_session()
        continuation = result.get("continuation")
        analysis_id = result.get("analysis_id")
        if not isinstance(continuation, str) or not isinstance(analysis_id, str):
            return None
        cached = self.analyses.get(analysis_id)
        if cached is None:
            return None
        preserved = cached.preserved
        if preserved_sources is not None:
            sources = preserved_sources
        elif preserved is not None:
            sources = [
                source.model_dump(mode="json")
                for source in self.evidence_replay_sources(preserved.evidence_id)
            ]
        else:
            sources = cached.replay_sources
        return self._page_request(cached.manifest_body, sources, continuation)

    @staticmethod
    def _page_request(
        body: Mapping[str, Any], sources: list[dict[str, Any]], continuation: str
    ) -> dict[str, Any]:
        request = body["analysis_request"]
        return deepcopy(
            {
                "operation": body["operation"],
                "sources": sources,
                "options": request["arguments"],
                "limits": request["limits"],
                "continuation": continuation,
            }
        )

    def preflight_rescue_destination(self, destination: str) -> str:
        """Validate a new rescue store before an expensive request begins."""
        self._require_active_session()
        try:
            selected = self._rescue_destination(destination)
            destination_exists = self._rescue_destination_exists(selected)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise RuntimeFailure("INVALID_INPUT", "Rescue destination parent must exist") from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "Rescue destination could not be validated."
            ) from exc
        if destination_exists:
            raise RuntimeFailure(
                "INVALID_INPUT", "Rescue destination must be a new path that does not exist"
            )
        return str(selected)

    def rescue_evidence(self, analysis_id: str, destination: str) -> dict[str, Any]:
        rescued, _ = self.rescue_evidence_page(analysis_id, destination)
        return rescued

    def rescue_evidence_page(
        self, analysis_id: str, destination: str
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        self._require_active_session()
        try:
            selected = self._rescue_destination(destination)
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "Session evidence could not be rescued."
            ) from exc
        rescue_key = (analysis_id, str(selected))
        previous = self.rescues.get(rescue_key)
        cached = self.analyses.get(analysis_id)
        alternate = EvidenceRepository(selected, f"{self.session_id}-rescue")
        protected = self._protected_sources.copy()
        retained_artifacts = dict(self.scratch_artifacts)
        try:
            exists = self._rescue_destination_exists(selected)
            if previous is not None and exists:
                continuation = previous.continuation
                result, body = self._verified_rescue(alternate, previous.evidence_id)
                if previous.state is _RescueState.AWAITING_SYNC:
                    fsync_directory(selected.parent, missing_ok=False)
            elif cached is None:
                raise RuntimeFailure(
                    "EXPIRED_SESSION_ANALYSIS",
                    "The session analysis is missing or expired",
                    remediation=_EXPIRED_ANALYSIS_REMEDIATION,
                )
            else:
                continuation = cached.result.get("continuation")
                if exists and not alternate.exists:
                    raise RuntimeFailure(
                        "INVALID_INPUT", "Rescue destination must be a new path that does not exist"
                    )
                durable = self._durable_analysis(cached.result)
                if exists:
                    evidence_id = (
                        cached.preserved.evidence_id
                        if cached.preserved is not None
                        else alternate.expected_evidence_id(
                            manifest_body=cached.manifest_body,
                            sources=cached.sources,
                            analysis_source_indices=cached.analysis_source_indices,
                            analysis=durable,
                        )
                    )
                    result, body = self._verified_rescue(alternate, evidence_id)
                else:
                    if cached.preserved is not None:
                        self._protected_sources.update(source.path for source in cached.sources)
                        cached = replace(cached, sources=self._preserved_rescue_sources(cached))
                    result, body = self._publish_rescue_stage(
                        selected=selected,
                        cached=cached,
                        durable=durable,
                        rescue_key=rescue_key,
                        previous_id=previous.evidence_id if previous else None,
                    )
        except RepositoryError as exc:
            raise self._repository_failure(
                exc,
                repository=alternate,
                configuration_source="rescue_destination",
            ) from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "Session evidence could not be rescued."
            ) from exc
        finally:
            self._protected_sources = protected
            self._discard_unretained_scratch(retained_artifacts)
        evidence_id = result["evidence_id"]
        if cached is not None:
            self.analyses.move_to_end(analysis_id)
        self._remember_rescue(
            rescue_key, _RescuePublication(evidence_id, continuation, _RescueState.VERIFIED)
        )
        if continuation is None:
            return result, None
        sources = [
            evidence_source(evidence_id, "logical", i)
            for i in body["source_layout"]["analysis_sources"]
        ]
        return result, self._page_request(body, sources, continuation)

    def _preserved_rescue_sources(self, cached: CachedAnalysis) -> list[NativeSource]:
        """Recover publication sources without imposing analysis-reader cardinality or limits."""
        assert cached.preserved is not None
        evidence_id = cached.preserved.evidence_id
        try:
            selections = self.repository.recover_sources(evidence_id)
            needed: dict[Path, EvidenceSelection] = {}
            for selection in selections:
                if selection.source.is_directory:
                    path = self._evidence_destination(selection)
                    self._protected_sources.add(path)
                    if not path.exists():
                        needed[path] = selection
            self._prune_scratch(
                reserved_bytes=sum(item.source.size_bytes for item in needed.values()),
                reserved_files=sum(len(item.members) for item in needed.values()),
            )
            return [
                self._materialize_evidence_bundle(selection)
                if selection.source.is_directory
                else selection.members[0][1]
                for selection in selections
            ]
        except RepositoryError as exc:
            raise self._repository_failure(exc) from exc

    def _rescue_destination(self, destination: str) -> Path:
        supplied = Path(destination)
        if not supplied.is_absolute():
            raise RuntimeFailure("INVALID_INPUT", "Rescue destination must be an absolute path")
        try:
            resolved_parent = resolve_directory(supplied.parent)
            # Leave the final component for the repository to validate on publication.
            selected = (
                resolved_parent.parent if supplied.name == ".." else resolved_parent / supplied.name
            )
            overlaps = self._paths_overlap(selected, self.repository.root) or self._paths_overlap(
                selected, self.scratch
            )
        except (OSError, ValueError, RuntimeError) as error:
            if isinstance(error, OSError) and error.errno not in {errno.ELOOP, errno.ENAMETOOLONG}:
                raise
            raise RuntimeFailure(
                "INVALID_INPUT", "Rescue destination cannot be resolved"
            ) from error
        if overlaps:
            raise RuntimeFailure(
                "INVALID_INPUT",
                "Rescue destination must be outside the configured repository and session scratch",
            )
        return selected

    @staticmethod
    def _rescue_destination_exists(path: Path) -> bool:
        try:
            os.lstat(path)
        except FileNotFoundError:
            return False
        return True

    @staticmethod
    def _scratch_paths_overlap(first: Path, second: Path) -> bool:
        # Caller-owned paths may disappear or become unresolvable before cache cleanup.
        try:
            return AnalysisRuntime._paths_overlap(first, second)
        except (OSError, ValueError, RuntimeError):
            return False

    @staticmethod
    def _paths_overlap(first: Path, second: Path) -> bool:
        if first == second or first.is_relative_to(second) or second.is_relative_to(first):
            return True
        physical_first = first.resolve(strict=False)
        physical_second = second.resolve(strict=False)
        return (
            physical_first == physical_second
            or physical_first.is_relative_to(physical_second)
            or physical_second.is_relative_to(physical_first)
        )

    def _remember_rescue(self, key: tuple[str, str], publication: _RescuePublication) -> None:
        self.rescues[key] = publication
        self.rescues.move_to_end(key)
        while len(self.rescues) > MAX_SESSION_RESCUES:
            self.rescues.popitem(last=False)

    def _publish_rescue_stage(
        self,
        *,
        selected: Path,
        cached: CachedAnalysis,
        durable: Mapping[str, Any],
        rescue_key: tuple[str, str],
        previous_id: str | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        stage_name = f".flameox-rescue-{secrets.token_hex(12)}"
        stage = selected.parent / stage_name
        stage.mkdir(mode=0o700)
        try:
            rescued = EvidenceRepository(stage, f"{self.session_id}-rescue").preserve(
                manifest_body=cached.manifest_body,
                sources=cached.sources,
                analysis_source_indices=cached.analysis_source_indices,
                analysis=durable,
            )
            evidence_id = rescued.evidence_id
            if previous_id is not None and evidence_id != previous_id:
                raise RuntimeFailure(
                    "EXPIRED_SESSION_ANALYSIS",
                    "The original rescued analysis episode is no longer available.",
                    remediation=_EXPIRED_ANALYSIS_REMEDIATION,
                )
            try:
                rename_exclusive(stage, selected)
            except FileExistsError as error:
                raise RuntimeFailure(
                    "INVALID_INPUT", "Rescue destination must be a new path that does not exist"
                ) from error
            self._remember_rescue(
                rescue_key,
                _RescuePublication(
                    evidence_id, cached.result.get("continuation"), _RescueState.AWAITING_SYNC
                ),
            )
            fsync_directory(selected.parent, missing_ok=False)
            alternate = EvidenceRepository(selected, f"{self.session_id}-rescue")
            return self._verified_rescue(alternate, evidence_id)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    @staticmethod
    def _verified_rescue(
        repository: EvidenceRepository, evidence_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        manifest = repository.read(evidence_id)
        destination = repository.root
        return {
            "evidence_id": evidence_id,
            "artifact_count": len(manifest["body"]["artifacts"]),
            "rescue_destination": str(destination),
            "next_action": {
                "kind": "restart_reconnect",
                "environment": {"FLAMEOX_DATA_DIR": str(destination)},
                "message": (
                    "Restart or reconnect Flameox with FLAMEOX_DATA_DIR set to the rescue "
                    "destination, then read the returned evidence_id."
                ),
            },
        }, manifest["body"]

    @staticmethod
    def _terminated_limit(
        process: ProcessResult, limits: RequestLimits, budget: WorkloadBudget
    ) -> dict[str, Any] | None:
        cause = process.cancellation_cause
        if cause is None:
            return None
        resources = process.resources
        configured: int | float | None = None
        observed: int | float | None = None
        if cause.value == "timeout":
            configured = budget.timeout_seconds
            observed = (
                process.wall_time_ns / 1_000_000_000 if process.wall_time_ns is not None else None
            )
        elif cause.value == "output_limit":
            configured = limits.max_output_bytes
            observed = process.observed_output_bytes
        elif cause.value == "memory_limit_exceeded":
            configured = budget.max_memory_bytes
            observed = process.peak_rss_bytes
        elif cause.value == "writable_file_limit_exceeded":
            if resources is None or resources.observed_file_limit is None:
                return None
            configured = resources.observed_file_limit
        elif cause.value == "writable_limit_exceeded":
            configured = limits.max_output_bytes
            if resources is not None:
                observed = resources.triggering_writable_growth_bytes
        elif cause.value == "storage_reserve_exceeded":
            configured = MINIMUM_FREE_STORAGE_BYTES
            observed = resources.minimum_free_bytes if resources is not None else None
        else:
            return None
        return limit_receipt(cause.value, configured, observed)

    @staticmethod
    def _durable_analysis(result: Mapping[str, Any]) -> dict[str, Any]:
        """Remove process-local handles from immutable evidence data."""

        durable = dict(result)
        durable.pop("analysis_id", None)
        durable.pop("continuation", None)
        durable["inputs"] = [
            {key: value for key, value in item.items() if key != "path"}
            for item in result["inputs"]
        ]
        return durable

    @staticmethod
    def _copy_result(result: Mapping[str, Any]) -> dict[str, Any]:
        return deepcopy(dict(result))

    def query_evidence(
        self,
        *,
        evidence_kind: str | None = None,
        operation: str | None = None,
        provider_id: str | None = None,
        input_sha256: str | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        self._require_active_session()
        try:
            return self.repository.query(
                evidence_kind=evidence_kind,
                operation=operation,
                provider_id=provider_id,
                input_sha256=input_sha256,
                created_after=created_after,
                created_before=created_before,
                limit=limit,
                cursor=cursor,
            )
        except RepositoryError as exc:
            raise self._repository_failure(exc) from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "The evidence repository could not be queried."
            ) from exc

    def read_evidence(self, evidence_id: str) -> dict[str, Any]:
        self._require_active_session()
        try:
            return self.repository.read(evidence_id)
        except RepositoryError as exc:
            raise self._repository_failure(exc) from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "The requested evidence could not be read."
            ) from exc

    def read_evidence_agent_projection(self, evidence_id: str) -> dict[str, Any]:
        self._require_active_session()
        try:
            return self.repository.read_agent_projection(evidence_id)
        except RepositoryError as exc:
            raise self._repository_failure(exc) from exc
        except OSError as exc:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "The requested evidence projection could not be read."
            ) from exc

    def evidence_replay_sources(self, evidence_id: str) -> list[EvidenceSource]:
        """Resolve a complete ordered handoff from the manifest before verifying payloads."""
        self._require_active_session()
        try:
            return self.repository.replay_sources(evidence_id)
        except RepositoryError as error:
            raise self._repository_failure(error) from error
        except OSError as error:
            raise RuntimeFailure(
                "REPOSITORY_IO_FAILURE", "The requested evidence replay sources could not be read."
            ) from error

    def _repository_failure(
        self,
        error: RepositoryError,
        *,
        repository: EvidenceRepository | None = None,
        configuration_source: str | None = None,
    ) -> RuntimeFailure:
        selected_repository = repository or self.repository
        details: dict[str, Any] = {}
        if error.code in {"REPOSITORY_CORRUPTION", "UNSUPPORTED_REPOSITORY_FORMAT"}:
            details = {
                "configuration_source": configuration_source or self._repository_configuration,
                "configuration_variable": "FLAMEOX_DATA_DIR",
                "store_identifier": hashlib.sha256(
                    str(selected_repository.root).encode()
                ).hexdigest(),
                "recovery": [
                    (
                        "Inspect or export this store with a Flameox release that supports its "
                        "format. Do not edit version fields or rewrite existing evidence."
                        if error.code == "UNSUPPORTED_REPOSITORY_FORMAT"
                        else "Restore the original repository from a known-good backup; do not "
                        "delete existing data or synthesize repository.json."
                    ),
                    "Alternatively set FLAMEOX_DATA_DIR to a distinct new directory and "
                    "restart or reconnect Flameox. Switching stores does not recover old evidence; "
                    "preserve any recoverable session evidence before ending the session.",
                ],
                **(
                    {"local_diagnostic": "flameox evidence location"}
                    if configuration_source != "rescue_destination"
                    else {}
                ),
            }
        return RuntimeFailure(error.code, error.message, details=details)

    def _resolve_sources(
        self, sources: Sequence[Source], limits: RequestLimits
    ) -> list[NativeSource]:
        if not 1 <= len(sources) <= MAX_INPUTS:
            raise RuntimeFailure("INVALID_INPUT", "sources must contain 1 to 32 entries")
        admitted: list[NativeSource | EvidenceSelection] = []
        total_size = total_files = 0
        for source_index, source in enumerate(sources):
            if isinstance(source, EvidenceSource):
                try:
                    selection = self.repository.select_source(
                        source.evidence_id,
                        selector=source.artifact_selector,
                    )
                except RepositoryError as error:
                    failure = self._repository_failure(error)
                    failure.details["evidence_id"] = source.evidence_id
                    raise failure from error
                total_size += selection.source.size_bytes
                total_files += len(selection.members)
                if total_size > limits.max_input_bytes or total_files > limits.max_input_files:
                    raise RuntimeFailure(
                        "LIMIT_EXCEEDED", "Evidence exceeds input byte or file limits"
                    )
                admitted.append(selection)
            else:
                path = resolve_native_source(Path(source.path))
                inventory = inventory_native_source(
                    path,
                    expected_sha256=source.expected_sha256,
                    max_bytes=limits.max_input_bytes - total_size,
                    max_files=limits.max_input_files - total_files,
                )
                total_size += inventory.size_bytes
                total_files += inventory.file_count
                if source.expected_sha256 and inventory.sha256 != source.expected_sha256:
                    raise RuntimeFailure(
                        "MISSING_OR_CHANGED_INPUT", f"SHA-256 mismatch: {source.path}"
                    )
                admitted.append(
                    NativeSource(
                        path,
                        inventory.sha256,
                        inventory.size_bytes,
                        source.format or self._infer_format(path, inventory.header),
                        source.producer,
                        "input" if len(sources) == 1 else f"input-{source_index + 1:04d}",
                        directory_members=inventory.directory_members,
                    )
                )
        # Admit the entire request before allocating any bundle. Pin every source so
        # acquiring a later input or conversion cannot evict an earlier input.
        needed: dict[Path, EvidenceSelection] = {}
        for item in admitted:
            if isinstance(item, EvidenceSelection):
                if item.source.is_directory:
                    path = self._evidence_destination(item)
                    self._protected_sources.add(path)
                    if not path.exists():
                        needed[path] = item
            elif item.path.resolve(strict=False).is_relative_to(self.scratch.resolve(strict=False)):
                self._protected_sources.add(item.path)
        self._prune_scratch(
            reserved_bytes=sum(item.source.size_bytes for item in needed.values()),
            reserved_files=sum(len(item.members) for item in needed.values()),
        )
        result = []
        for item in admitted:
            if isinstance(item, EvidenceSelection):
                try:
                    self.repository.verify_source(item)
                except RepositoryError as error:
                    raise self._repository_failure(error) from error
                if item.source.is_directory:
                    result.append(self._materialize_evidence_bundle(item))
                else:
                    result.append(item.members[0][1])
            else:
                result.append(item)
        return result

    @staticmethod
    def _infer_format(path: Path, header: bytes | None) -> str:
        if path.name.lower().endswith(".autotune.json"):
            return "triton-cache"
        known = {
            ".json": "json",
            ".jsonl": "jsonl",
            ".csv": "csv",
            ".parquet": "parquet",
            ".cpuprofile": "cpuprofile",
            ".heapprofile": "heapprofile",
            ".pftrace": "perfetto",
            ".perfetto-trace": "perfetto",
            ".trace": "xctrace",
            ".bin": "memray",
            ".nsys-rep": "nsys-rep",
            ".ncu-rep": "nsight-compute",
            ".ncu-repz": "nsight-compute",
            ".sarif": "sarif",
            ".pstats": "pstats",
        }
        if path.suffix.lower() in known:
            return known[path.suffix.lower()]
        if header is None:
            return "directory"
        header = header.lstrip()
        if path.name == ".coverage" and header.startswith(b"SQLite format 3"):
            return "coverage"
        if header.startswith(b"PAR1"):
            return "parquet"
        if header.startswith((b"{", b"[")):
            return "json"
        return "text"

    def _evidence_destination(self, selection: EvidenceSelection) -> Path:
        key = hashlib.sha256(
            f"{selection.evidence_id}:{selection.source.role}".encode()
        ).hexdigest()
        return self.scratch / "evidence-sources" / key

    def _materialize_evidence_bundle(self, selection: EvidenceSelection) -> NativeSource:
        destination = self._evidence_destination(selection)
        key = (selection.evidence_id, f"evidence:{selection.source.role}")
        source = selection.source
        try:
            if destination.exists():
                members = self._matching_bundle_members(destination, selection)
                if members is None:
                    raise RuntimeFailure(
                        "IO_FAILURE", "Cached evidence directory differs from its saved inventory."
                    )
            else:
                members = self._stage_evidence_bundle(selection, destination)
        except OSError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not materialize the preserved directory in session scratch."
            ) from error
        materialized = NativeSource(
            destination,
            source.sha256,
            source.size_bytes,
            source.format,
            source.producer,
            source.role,
            directory_members=members,
        )
        self.scratch_artifacts[key] = materialized
        self.scratch_artifacts.move_to_end(key)
        return materialized

    def _stage_evidence_bundle(
        self, selection: EvidenceSelection, destination: Path
    ) -> tuple[NativeMember, ...]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"{destination.name}.partial-", dir=destination.parent
        ) as directory:
            stage = Path(directory)
            for relative, artifact in selection.members:
                assert relative is not None
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    copy_verified_file(artifact, target)
                except RuntimeFailure as error:
                    raise self._repository_failure(
                        RepositoryError(error.code, error.message)
                    ) from error
            # A volume can silently coalesce distinct directory names.
            members = self._matching_bundle_members(stage, selection)
            if members is None:
                raise RuntimeFailure(
                    "IO_FAILURE", "Scratch cannot represent the preserved directory layout."
                )
            rename_exclusive(stage, destination)
            return members

    def _matching_bundle_members(
        self, path: Path, selection: EvidenceSelection
    ) -> tuple[NativeMember, ...] | None:
        source = selection.source
        try:
            inventory = inventory_native_source(
                path,
                max_bytes=source.size_bytes,
                max_files=len(selection.members),
                expected_sha256=source.sha256,
            )
        except NativeSourceIOError:
            raise
        except RuntimeFailure as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not verify the preserved directory in session scratch."
            ) from error
        if (
            (inventory.sha256, inventory.size_bytes) == (source.sha256, source.size_bytes)
            and inventory.directory_members is not None
            and inventory.file_count == len(selection.members)
        ):
            return inventory.directory_members
        return None

    @contextmanager
    def _preview_rows(
        self, source: NativeSource, *, text_fragment_chars: int | None
    ) -> Iterator[Iterator[dict[str, Any]]]:
        if source.directory_members is not None:
            yield (
                {"path": member.relative_path, "size_bytes": member.size_bytes}
                for member in source.directory_members
            )
        elif source.path.is_dir():
            raise RuntimeFailure(
                "MISSING_OR_CHANGED_INPUT", f"Input changed before preview: {source.path}"
            )
        elif source.format == "parquet":
            from flameox.adapters.parquet import open_parquet

            # The Arrow reader seeks, so give it a verified private snapshot.
            self._prune_scratch(reserved_bytes=source.size_bytes, reserved_files=1)
            with tempfile.TemporaryDirectory(prefix="parquet-preview-", dir=self.scratch) as job:
                snapshot = Path(job) / "input.parquet"
                copy_verified_file(source, snapshot)
                with open_parquet(snapshot, batch_size=256) as parquet:
                    yield parquet.rows
        else:
            with (
                source.open_verified() as stream,
                closing(
                    iter_preview_rows(
                        stream, source.format, text_fragment_chars=text_fragment_chars
                    )
                ) as rows,
            ):
                yield rows

    def _read_rows(
        self,
        sources: list[NativeSource],
        offset: int,
        limit: int,
        *,
        text_fragment_chars: int | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        rows: list[dict[str, Any]] = []
        observed = 0
        for source in sources:
            with self._preview_rows(source, text_fragment_chars=text_fragment_chars) as source_rows:
                for row in source_rows:
                    if observed >= offset and len(rows) < limit:
                        normalized = canonical_result_value(row)
                        if "input_sha256" in normalized:
                            normalized = {"value": normalized}
                        rows.append({**normalized, "input_sha256": source.sha256})
                    observed += 1
                    if observed >= offset + limit + 1:
                        return rows, observed, False
        return rows, observed, True

    def _provider_analysis(
        self,
        operation: str,
        sources: list[NativeSource],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        limits: RequestLimits,
        native_decoder: BoundNativeDecoder | None,
        perfetto_reader: PerfettoReader | None,
    ) -> ProviderAnalysis | None:
        try:
            if native_conversion := self._native_conversion_analysis(
                operation, sources, max_rows=max_rows, limits=limits, native_decoder=native_decoder
            ):
                return native_conversion
            if cpu_profile := self._cpu_profile(operation, sources, arguments, max_rows):
                return cpu_profile
            if kernel_evidence := self.kernel_evidence.analyze(
                operation,
                sources,
                arguments,
                max_rows=max_rows,
            ):
                return kernel_evidence
            if nvbench := self.nvbench.analyze(
                operation,
                sources,
                arguments,
                max_rows=max_rows,
            ):
                return nvbench
            if benchmark := self.benchmarks.analyze(
                operation,
                sources,
                arguments,
                max_rows=max_rows,
                timeout_seconds=limits.timeout_seconds,
                maximum_rss_bytes=limits.max_memory_bytes,
                maximum_output_bytes=limits.max_output_bytes,
            ):
                return benchmark
            if len(sources) == 1 and (
                reliability := self._reliability_analysis(
                    operation, sources[0], arguments, max_rows=max_rows, limits=limits
                )
            ):
                return reliability
            if operation == "inspect_distributed_steps":
                return inspect_distributed_steps(sources, max_rows=max_rows)
            if (
                len(sources) == 1
                and sources[0].format == "otlp"
                and operation
                in {
                    "summarize_trace",
                    "summarize_trace_operations",
                    "summarize_trace_lifecycle",
                    "inspect_trace_window",
                }
            ):
                return self.otlp.analyze(
                    sources[0],
                    operation,
                    arguments,
                    max_rows=max_rows,
                    timeout_seconds=limits.timeout_seconds,
                    maximum_rss_bytes=limits.max_memory_bytes,
                    maximum_output_bytes=limits.max_output_bytes,
                )
            if (
                len(sources) == 1
                and sources[0].format == "aiperf"
                and operation == "summarize_inference"
            ):
                return self.aiperf.analyze(
                    sources[0],
                    max_rows=max_rows,
                    timeout_seconds=limits.timeout_seconds,
                    maximum_rss_bytes=limits.max_memory_bytes,
                    maximum_output_bytes=limits.max_output_bytes,
                )
            if operation == "compare_inference" and all(
                source.format == "aiperf" for source in sources
            ):
                analyses = [
                    self.aiperf.analyze(
                        source,
                        max_rows=max_rows,
                        timeout_seconds=limits.timeout_seconds,
                        maximum_rss_bytes=limits.max_memory_bytes,
                        maximum_output_bytes=limits.max_output_bytes,
                    )
                    for source in sources
                ]
                return self.aiperf.compare(analyses, arguments, max_rows=max_rows)
            if inference_export := self.inference_exports.analyze(
                operation,
                sources,
                arguments,
                max_rows=max_rows,
            ):
                return inference_export
            if (
                len(sources) == 1
                and sources[0].format == "memray"
                and operation in {"rank_allocation_hotspots", "rank_retained_memory"}
            ):
                source = sources[0]
                worker_bytes, worker_files = self.memray.worker_scratch_budget(
                    limits.max_output_bytes
                )
                self._prune_scratch(
                    reserved_bytes=source.size_bytes + worker_bytes,
                    reserved_files=1 + worker_files,
                )
                return self.memray.analyze(
                    operation,
                    source,
                    max_rows=max_rows,
                    max_input_bytes=limits.max_input_bytes,
                    max_output_bytes=limits.max_output_bytes,
                    timeout_seconds=limits.timeout_seconds,
                    maximum_rss_bytes=limits.max_memory_bytes,
                )
            if (
                len(sources) == 1
                and sources[0].format == "nsight-compute"
                and operation in {"inspect_gpu_kernel_metrics", "compare_kernel_validation"}
            ):
                reader = self._bind_nsight_reader()
                return self._nsight_compute_projection(sources[0], reader, limits)
            if structured := self.structured_workers.analyze(
                operation,
                sources,
                dict(arguments),
                max_rows=max_rows,
                timeout_seconds=limits.timeout_seconds,
                maximum_rss_bytes=limits.max_memory_bytes,
                maximum_output_bytes=limits.max_output_bytes,
            ):
                return structured
            if perfetto_reader is None:
                return None
            return self.perfetto.analyze(
                operation,
                sources[0],
                arguments,
                reader=perfetto_reader,
                max_rows=max_rows,
                timeout_seconds=limits.timeout_seconds,
                maximum_rss_bytes=limits.max_memory_bytes,
                maximum_output_bytes=limits.max_output_bytes,
            )
        except OSError as error:
            raise NativeSourceIOError("Could not read the admitted native evidence.") from error
        except DomainError as error:
            code = (
                "UNAVAILABLE_CAPABILITY"
                if error.code is ErrorCode.UNAVAILABLE_CAPABILITY
                else "EXECUTION_FAILURE"
                if isinstance(error, ProcessExecutionError)
                else error.code.value
                if error.code
                in {
                    ErrorCode.EXECUTION_FAILURE,
                    ErrorCode.LIMIT_EXCEEDED,
                    ErrorCode.MISSING_OR_CHANGED_INPUT,
                    ErrorCode.IO_FAILURE,
                    ErrorCode.REPOSITORY_IO_FAILURE,
                    ErrorCode.REPOSITORY_CORRUPTION,
                }
                else "DECODE_FAILURE"
            )
            raise RuntimeFailure(
                code,
                error.message,
                retryable=error.retryable,
                # Worker/process details may contain stderr, argv, environment values, or paths.
                # The typed code and remediation are the safe public recovery contract.
                details={},
                remediation=error.remediation,
            ) from error

    def _reliability_analysis(
        self,
        operation: str,
        source: NativeSource,
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        limits: RequestLimits,
    ) -> ProviderAnalysis | None:
        if operation == "summarize_coverage" and source.format == "coverage":
            worker_bytes, worker_files = self.source_evidence.coverage_scratch_budget(
                limits.max_output_bytes
            )
            self._prune_scratch(
                reserved_bytes=source.size_bytes + worker_bytes,
                reserved_files=1 + worker_files,
            )
            return self.source_evidence.coverage(
                source,
                max_rows=max_rows,
                timeout_seconds=limits.timeout_seconds,
                maximum_rss_bytes=limits.max_memory_bytes,
                maximum_output_bytes=limits.max_output_bytes,
            )
        if operation == "inspect_performance_candidates" and source.format == "sarif":
            return self.source_evidence.sarif(source, arguments, max_rows=max_rows)
        if source.format in {"pytest", "observations"} and operation in {
            "summarize_failures",
            "inspect_pytest_fixtures",
            "summarize_coverage",
            "inspect_performance_candidates",
        }:
            return self.reliability.analyze(operation, source, max_rows=max_rows)
        return None

    def _native_conversion_analysis(
        self,
        operation: str,
        sources: list[NativeSource],
        *,
        max_rows: int,
        limits: RequestLimits,
        native_decoder: BoundNativeDecoder | None,
    ) -> ProviderAnalysis | None:
        if native_decoder is not None:
            if native_decoder.decoder == "perf":
                return self._perf_data_hotspots(native_decoder, limits, max_rows=max_rows)
            return self._export_trace(
                native_decoder.decoder,
                native_decoder,
                limits,
                operation=operation,
                max_rows=max_rows,
            )
        if len(sources) != 1:
            return None
        source = sources[0]
        if source.format == "nsys-parquet" and operation in NSYS_OPERATIONS:
            with self._native_snapshot(source, "input.parquetdir") as staged:
                return self.nsight_systems.analyze(staged, operation=operation, max_rows=max_rows)
        return None

    def _cpu_profile(
        self,
        operation: str,
        sources: list[NativeSource],
        arguments: Mapping[str, Any],
        max_rows: int,
    ) -> ProviderAnalysis | None:
        if len(sources) != 1 or operation not in {"rank_cpu_hotspots", "inspect_cpu_callers"}:
            return None
        source = sources[0]
        return self.cpu_profiles.analyze(operation, source, arguments, max_rows=max_rows)

    def _ensure_native_source_unchanged(
        self, source: NativeSource, path: Path | None = None
    ) -> None:
        try:
            verify_source_identity(source, path=path)
        except NativeSourceIOError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not verify the private native input."
            ) from error
        except RuntimeFailure as error:
            raise RuntimeFailure(
                "DECODE_FAILURE", "Reader modified its private native input."
            ) from error

    @contextmanager
    def _native_snapshot(
        self, source: NativeSource, input_name: str, *, output_bytes: int = 0
    ) -> Iterator[Path]:
        self._prune_scratch(
            protected_root=source.path,
            reserved_bytes=source.size_bytes + output_bytes,
            reserved_files=source.file_count + int(output_bytes > 0),
        )
        with ExitStack() as scope:
            try:
                if (
                    shutil.disk_usage(self.scratch).free - source.size_bytes
                    < MINIMUM_FREE_STORAGE_BYTES
                ):
                    raise RuntimeFailure(
                        "LIMIT_EXCEEDED", "Insufficient space to stage a native input."
                    )
                directory = scope.enter_context(
                    tempfile.TemporaryDirectory(prefix="native-input-", dir=self.scratch)
                )
                staged = Path(directory) / input_name
                copy_verified_source(source, staged)
            except OSError as error:
                raise RuntimeFailure(
                    "IO_FAILURE", "Could not stage the admitted native input."
                ) from error
            yield staged
            self._ensure_native_source_unchanged(source, staged)

    def _allocate_conversion_workspace(self, name: str, cleanup: ExitStack) -> Path:
        parent = self.scratch / "conversions"
        try:
            parent.mkdir(exist_ok=True)
            workspace = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=parent))
        except OSError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not allocate native converter output."
            ) from error
        cleanup.callback(shutil.rmtree, workspace, ignore_errors=True)
        return workspace

    def _conversion_resource_policy(self, root: Path, limits: RequestLimits) -> ResourcePolicy:
        file_budget = MAX_SESSION_SCRATCH_FILES - self._scratch_commitment().file_count
        if file_budget < 1:
            raise RuntimeFailure("LIMIT_EXCEEDED", "No scratch files are available for conversion.")
        return ResourcePolicy(
            filesystem_path=self.scratch,
            staging_root=self.scratch,
            writable_roots=(root,),
            minimum_free_bytes=MINIMUM_FREE_STORAGE_BYTES,
            maximum_rss_bytes=limits.max_memory_bytes,
            maximum_writable_growth_bytes=limits.max_output_bytes,
            max_observed_files=file_budget,
        )

    def _reuse_conversion(
        self, key: ConversionKey, project: Callable[[Path], ProviderAnalysis]
    ) -> ProviderAnalysis | None:
        cached = self.scratch_artifacts.get(key)
        if not isinstance(cached, _CachedConversion):
            return None
        with ExitStack() as snapshots:
            try:
                staged = snapshots.enter_context(self._native_snapshot(cached.output, "converted"))
            except RuntimeFailure as error:
                if error.code == "MISSING_OR_CHANGED_INPUT":
                    self._remove_scratch_artifact(self.scratch_artifacts.pop(key).path)
                    return None
                if error.code != "LIMIT_EXCEEDED":
                    raise
                # A pinned cache entry and its copy can exceed the file ceiling.
                # Confirm the owned output is still intact before reading it in place.
                try:
                    self._ensure_native_source_unchanged(cached.output)
                except RuntimeFailure as verify_error:
                    if verify_error.code == "IO_FAILURE":
                        raise
                    self._remove_scratch_artifact(self.scratch_artifacts.pop(key).path)
                    return None
                result = project(cached.output.path)
                try:
                    self._ensure_native_source_unchanged(cached.output)
                except RuntimeFailure:
                    self._remove_scratch_artifact(self.scratch_artifacts.pop(key).path)
                    raise
                self.scratch_artifacts.move_to_end(key)
                return result
            self.scratch_artifacts.move_to_end(key)
            return project(staged)

    def _perf_data_hotspots(
        self,
        decoder: BoundNativeDecoder,
        limits: RequestLimits,
        *,
        max_rows: int,
    ) -> ProviderAnalysis:
        binding = decoder.executable
        provider_version = binding.identity.sha256
        key = decoder.conversion_key(limits)

        def project(path: Path) -> ProviderAnalysis:
            with open_binary(path) as stream:
                return rank_script_output(stream, max_rows=max_rows, version=provider_version)

        if reused := self._reuse_conversion(key, project):
            return reused
        cwd = decoder.working_directory
        with ExitStack() as cleanup:
            writable = self._allocate_conversion_workspace("perf", cleanup)
            staged = cleanup.enter_context(
                self._native_snapshot(
                    decoder.source, "perf.data", output_bytes=limits.max_output_bytes
                )
            )
            request = ExecutionRequest(
                argv=(
                    str(binding.invocation_path),
                    "script",
                    "--fields",
                    PERF_SCRIPT_FIELDS,
                    "--input",
                    str(staged),
                ),
                executable_binding=binding,
                cwd=cwd,
                environment_allowlist=(),
                environment_overrides=decoder.environment,
                allowed_working_roots=(cwd,),
                timeout_seconds=limits.timeout_seconds,
                max_output_bytes=limits.max_output_bytes,
                resource_policy=self._conversion_resource_policy(writable, limits),
            )
            outcome = self.broker.run_sync(request)
        exit_code = process_exit_code(outcome.process.termination)
        if exit_code != 0:
            retained_stderr = outcome.stderr[:4096]
            raise RuntimeFailure(
                "DECODE_FAILURE",
                "perf script failed before producing trustworthy stack evidence",
                details={
                    "decoder_exit_code": exit_code,
                    "decoder_termination": outcome.process.termination.model_dump(mode="json"),
                    "stdout_bytes": len(outcome.stdout),
                    "stderr_bytes": len(outcome.stderr),
                    "stdout_complete": True,
                    "stderr_complete": True,
                    "decoder_stderr": retained_stderr.decode("utf-8", errors="replace"),
                    "decoder_stderr_retained_bytes": len(retained_stderr),
                    "decoder_stderr_omitted_bytes": len(outcome.stderr) - len(retained_stderr),
                },
            )
        result = rank_script_output(
            BytesIO(outcome.stdout), max_rows=max_rows, version=provider_version
        )
        # Only validated decoder output may become a reusable session artifact.
        try:
            descriptor, name = tempfile.mkstemp(dir=writable.parent, prefix="perf-")
        except OSError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not allocate a cached perf output."
            ) from error
        output = Path(name)
        try:
            with owned_binary_stream(descriptor, "wb") as saved:
                saved.write(outcome.stdout)
            converted = NativeSource(
                output,
                hashlib.sha256(outcome.stdout).hexdigest(),
                len(outcome.stdout),
                "perf-script",
                "perf",
                "converted",
            )
            self._retain_conversion(key, output, converted)
        except BaseException as error:
            with suppress(OSError):
                output.unlink(missing_ok=True)
            if isinstance(error, OSError):
                raise RuntimeFailure(
                    "IO_FAILURE", "Could not write the cached perf output."
                ) from error
            raise
        return result

    def _export_trace(
        self,
        exporter: TraceExport,
        decoder: BoundNativeDecoder,
        limits: RequestLimits,
        *,
        operation: str,
        max_rows: int,
    ) -> ProviderAnalysis:
        binding = decoder.executable
        version = binding.identity.sha256
        key = decoder.conversion_key(limits)
        project: Callable[[Path], ProviderAnalysis]
        if exporter is TraceExport.XCTRACE_TOC:
            project = partial(self.xctrace.analyze, max_rows=max_rows, provider_version=version)
        else:
            project = partial(
                self.nsight_systems.analyze,
                operation=operation,
                max_rows=max_rows,
                provider_version=version,
            )
        if reused := self._reuse_conversion(key, project):
            return reused
        cwd = decoder.working_directory

        with ExitStack() as cleanup:
            conversion_root = self._allocate_conversion_workspace(exporter.value, cleanup)
            with self._native_snapshot(
                decoder.source, exporter.input_name, output_bytes=limits.max_output_bytes
            ) as staged:
                request = ExecutionRequest(
                    argv=(
                        str(binding.invocation_path),
                        *exporter.arguments(staged, conversion_root),
                    ),
                    executable_binding=binding,
                    cwd=cwd,
                    environment_allowlist=(),
                    environment_overrides=decoder.environment,
                    allowed_working_roots=(cwd,),
                    timeout_seconds=limits.timeout_seconds,
                    max_output_bytes=min(limits.max_output_bytes, 1024 * 1024),
                    resource_policy=self._conversion_resource_policy(conversion_root, limits),
                )
                outcome = self.broker.run_sync(request)
            if process_exit_code(outcome.process.termination) != 0:
                raise RuntimeFailure("DECODE_FAILURE", f"{exporter.value} trace export failed")
            output = exporter.output(conversion_root)
            if output is None:
                raise RuntimeFailure(
                    "EXECUTION_FAILURE", f"{exporter.value} did not create its trace export"
                )
            try:
                inventory = inventory_native_source(
                    output, max_bytes=limits.max_output_bytes, max_files=MAX_SESSION_SCRATCH_FILES
                )
            except (NativeSourceIOError, OSError) as error:
                raise RuntimeFailure(
                    "IO_FAILURE", "Could not read the native converter output."
                ) from error
            converted = NativeSource(
                output,
                inventory.sha256,
                inventory.size_bytes,
                "trace-export",
                exporter.value,
                "converted",
                directory_members=inventory.directory_members,
            )
            # Fresh output is already session-owned; a second full copy can exceed
            # the file ceiling when a multi-file export fills more than half of it.
            try:
                result = project(output)
            except ProviderFailure as error:
                # Providers fold read errors into decode failures; a system error reading
                # session-owned output is storage, not a malformed export.
                storage = error.__cause__
                if isinstance(storage, OSError) and storage.errno is not None:
                    raise RuntimeFailure(
                        "IO_FAILURE", "Could not read the native converter output."
                    ) from error
                raise
            self._ensure_native_source_unchanged(converted)
            self._retain_conversion(key, conversion_root, converted)
            # The cache now owns the verified output directory.
            cleanup.pop_all()
            return result

    def _check_perf_access(
        self,
        item: BoundCapture,
        arguments: PerfCaptureArguments,
        cwd: Path,
        budget: WorkloadBudget,
        limits: RequestLimits,
    ) -> None:
        """Exercise the selected sampling mode without forwarding the user's workload."""
        try:
            with tempfile.TemporaryDirectory(dir=item.directory) as probe_dir:
                output = Path(probe_dir) / "probe.data"
                probe = self.broker.run_sync(
                    ExecutionRequest(
                        argv=(
                            *perf_record_command(arguments, output),
                            "--no-buildid-cache",
                            "--",
                            sys.executable,
                            "-I",
                            "-S",
                            "-c",
                            "pass",
                        ),
                        executable_binding=item.collector_binding,
                        cwd=cwd,
                        environment_overrides=item.environment,
                        allowed_working_roots=(cwd,),
                        timeout_seconds=min(5, budget.timeout_seconds or 5),
                        max_output_bytes=min(16_384, limits.max_output_bytes),
                        resource_policy=self._capture_resource_policy(
                            limits, budget=budget, writable_root=item.directory
                        ),
                    )
                )
        except DomainError as error:
            raise RuntimeFailure(
                error.code.value, "The perf sampling check could not complete."
            ) from error
        except OSError as error:
            raise RuntimeFailure(
                "IO_FAILURE", "Could not stage the perf sampling check."
            ) from error
        # Unrelated collector failures retain their normal capture receipts.
        if process_exit_code(probe.process.termination) and any(
            capture_diagnostics.perf_event_denied(line) for line in probe.stderr.splitlines()
        ):
            code = capture_diagnostics.PERF_DENIAL
            raise RuntimeFailure(
                "UNAVAILABLE_CAPABILITY",
                capture_diagnostics.GUIDANCE[code],
                details={"provider_id": "perf", "collector_diagnostic": code},
            )

    def _capture_resource_policy(
        self, limits: RequestLimits, *, budget: WorkloadBudget, writable_root: Path
    ) -> ResourcePolicy:
        usage = self._scratch_commitment(consuming_root=writable_root)
        remaining_files = MAX_SESSION_SCRATCH_FILES - usage.file_count - 4
        # The broker scans every regular file in the root, including those already charged.
        root_file_limit = usage.writable_root_files + remaining_files
        if remaining_files < 0 or root_file_limit < 1:
            raise RuntimeFailure(
                "LIMIT_EXCEEDED", "Capture would exceed the session scratch file ceiling"
            )
        return ResourcePolicy(
            filesystem_path=self.scratch,
            writable_roots=(writable_root,),
            minimum_free_bytes=MINIMUM_FREE_STORAGE_BYTES,
            maximum_rss_bytes=budget.max_memory_bytes,
            max_observed_files=root_file_limit,
            maximum_writable_growth_bytes=limits.max_output_bytes,
        )

    @staticmethod
    def _capture_outcome(executions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        succeeded = sum(item["status"] == "succeeded" for item in executions)
        failed = len(executions) - succeeded
        return {
            "status": "failed" if failed else "succeeded",
            "execution_count": len(executions),
            "succeeded_count": succeeded,
            "failed_count": failed,
        }

    @staticmethod
    def _resolve_capture_cwd(value: str) -> Path:
        try:
            return resolve_directory(Path(value))
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeFailure("INVALID_INPUT", "cwd must be an existing directory") from exc

    def _pending_capture_reservations(self) -> dict[Path, ScratchReservation]:
        return {
            path: state
            for path, state in self._active_capture_scratch.items()
            if isinstance(state, ScratchReservation)
        }

    def _scratch_commitment(self, *, consuming_root: Path | None = None) -> ScratchCommitment:
        try:
            return scratch_commitment(
                self.scratch, self._pending_capture_reservations(), consuming_root=consuming_root
            )
        except OSError as error:
            raise RuntimeFailure(
                "LIMIT_EXCEEDED", "Session scratch usage could not be measured"
            ) from error

    @asynccontextmanager
    async def _capture_scope(self) -> AsyncIterator[Path]:
        root = self.scratch / f"capture-{secrets.token_hex(12)}"
        failed = True
        try:
            yield root
            failed = False
        finally:

            async def settle() -> None:
                async with self._request_lock:
                    # Shutdown can own scratch if cancellation prevented capture admission.
                    if self._session_state is _SessionState.ACTIVE:
                        await run_joined_thread(partial(self._release_capture_scope, root, failed))

            await run_required_cleanup(settle)

    def _release_capture_scope(self, root: Path, failed: bool) -> None:
        if failed:
            for analysis_id, cached in list(self.analyses.items()):
                if any(self._scratch_paths_overlap(source.path, root) for source in cached.sources):
                    del self.analyses[analysis_id]
        self._active_capture_scratch.pop(root, None)
        if not self._analysis_retains_scratch(root):
            shutil.rmtree(root, ignore_errors=True)
