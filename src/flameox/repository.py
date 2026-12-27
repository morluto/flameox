"""Lazy, immutable evidence repository for the process-lifespan runtime."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum, auto
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil
from pydantic import BaseModel

from flameox import capture_diagnostics
from flameox.atomic import atomic_write_bytes, fsync_directory
from flameox.canonical import canonical_bytes, unique_json_object
from flameox.evidence_models import (
    ANALYSIS_DATA_PATH,
    EVIDENCE_MEDIA_TYPE,
    REPOSITORY_FORMAT,
    AnalysisRequest,
    ArtifactMetadata,
    CaptureExecution,
    EvidenceManifest,
    LogicalSource,
    RepositoryMetadata,
    SourceLayout,
    VersionHeader,
)
from flameox.evidence_query import EvidenceQueryFilters, creation_bounds_reversed
from flameox.experiments import experiment_blocks
from flameox.filesystem import BoundedFileSystem, rename_exclusive
from flameox.native_input import NativeInputOrigin
from flameox.pagination import decode_page_token, encode_page_token, page_offset
from flameox.paths import resolve_parent_traversal
from flameox.providers.contracts import canonical_result_value
from flameox.runtime_contracts import (
    LOWERCASE_SHA256_PATTERN,
    MAX_INPUTS,
    MAX_SAFE_JSON_INTEGER,
    EvidenceSource,
    RuntimeFailure,
)
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import (
    InvalidDirectoryMember,
    NativeSource,
    NativeSourceIOError,
    bundle_digest,
    copy_verified_file,
    directory_files,
    native_source_mode,
    sha256_file,
)

MAX_METADATA_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 64 * 1024 * 1024


class RepositoryError(RuntimeError):
    """A stable repository failure suitable for projection by a transport."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class EvidencePublication:
    evidence_id: str
    artifact_count: int


class PublishedEvidenceSyncError(RepositoryError):
    """The verified evidence directory is visible and still requires a parent sync."""

    def __init__(self, evidence_id: str) -> None:
        super().__init__(
            "REPOSITORY_IO_FAILURE", "The published evidence directory could not sync."
        )
        self.evidence_id = evidence_id


def _manifest_integer(token: str) -> int | float:
    number = int(token)
    if abs(number) <= MAX_SAFE_JSON_INTEGER:
        return number
    # RFC 8785 sometimes emits a wide binary64 measurement without an exponent.
    value = float(token)
    if math.isfinite(value) and Decimal(canonical_bytes(value).decode("ascii")) == number:
        return value
    return number


@contextmanager
def _verify_repository_component(invalid_message: str) -> Iterator[None]:
    try:
        yield
    except (
        FileNotFoundError,
        NotADirectoryError,
        DomainError,
        RuntimeFailure,
        ValueError,
        RecursionError,
    ) as error:
        raise RepositoryError("REPOSITORY_CORRUPTION", invalid_message) from error
    except OSError as error:
        raise RepositoryError(
            "REPOSITORY_IO_FAILURE", "Could not read the evidence repository."
        ) from error


def artifact_selector(evidence_id: str, collection: str, index: int) -> str:
    """Address an immutable public position, never a guessable private filename."""
    return hashlib.sha256(canonical_bytes([evidence_id, collection, index])).hexdigest()


def evidence_source(evidence_id: str, collection: str, index: int) -> dict[str, str]:
    return {
        "kind": "evidence",
        "evidence_id": evidence_id,
        "artifact_selector": artifact_selector(evidence_id, collection, index),
    }


@dataclass(frozen=True, slots=True)
class EvidenceSelection:
    evidence_id: str
    source: LogicalSource
    members: tuple[tuple[str | None, NativeSource], ...]


# Children present during first-use initialization, before repository.json is published.
# Independent publishers can have active work in their own staging directories.
_INITIAL_DIRECTORIES: dict[str, tuple[str, ...] | None] = {
    "": ("artifacts", "evidence", ".staging"),
    "artifacts": ("sha256",),
    "artifacts/sha256": (),
    "evidence": ("sha256",),
    "evidence/sha256": (),
    ".staging": None,
}


class _RepositoryState(Enum):
    UNINITIALIZED = auto()
    READY = auto()


class _BundlePlacement(Enum):
    INSTALLED = auto()
    CONCURRENT_BUNDLE = auto()


class EvidenceRepository:
    """Content-addressed repository with no mutable catalog or control plane."""

    def __init__(self, root: Path, session_id: str) -> None:
        self.root = root.expanduser().absolute()
        self.session_id = session_id
        self._traversal_failure: OSError | ValueError | RuntimeError | None = None
        try:
            self.root = resolve_parent_traversal(self.root)
        except (OSError, ValueError, RuntimeError) as error:
            # Session-only analysis can still run and rescue to a different store.
            self._traversal_failure = error

    def _require_resolved_root(self) -> None:
        if self._traversal_failure is not None:
            raise RepositoryError(
                "REPOSITORY_IO_FAILURE", "Evidence directory parent traversal is unavailable."
            ) from self._traversal_failure

    @property
    def exists(self) -> bool:
        with _verify_repository_component("Repository metadata path is invalid."):
            try:
                return stat.S_ISREG((self.root / "repository.json").stat().st_mode)
            except OSError as error:
                if error.errno not in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
                    raise
        return False

    def _metadata_missing_is_corruption(self) -> bool:
        if self.root.is_symlink():
            return True
        for relative, allowed in _INITIAL_DIRECTORIES.items():
            if allowed is None:
                continue
            try:
                with os.scandir(self.root / relative) as entries:
                    if any(
                        entry.name not in allowed or not entry.is_dir(follow_symlinks=False)
                        for entry in entries
                    ):
                        return True
            except FileNotFoundError:
                if not relative:
                    return False
            except NotADirectoryError:
                return True
        return False

    def _inspect_state(self) -> _RepositoryState:
        self._require_resolved_root()
        if not self.exists:
            if not self._metadata_missing_is_corruption():
                return _RepositoryState.UNINITIALIZED
            # A concurrent initializer can publish metadata during the directory scan.
            if not self.exists:
                raise RepositoryError(
                    "REPOSITORY_CORRUPTION",
                    "repository.json is missing from an existing evidence repository.",
                )
        self._validate_repository()
        return _RepositoryState.READY

    def initialize(self) -> None:
        directories = [self.root / relative for relative in _INITIAL_DIRECTORIES]
        directories.append(self.root / ".staging" / self.session_id)
        for path in directories:
            self._assert_no_symlink_path(path)
            if os.path.lexists(path) and not path.is_dir():
                raise RepositoryError(
                    "REPOSITORY_CORRUPTION", "Repository paths must be directories."
                )
        if self._inspect_state() is _RepositoryState.READY:
            fsync_directory(self.root, missing_ok=False)
            return
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for path in directories:
            self._assert_no_symlink_path(path)
            path.mkdir(exist_ok=True)
            self._assert_no_symlink_path(path)
        metadata = {
            "format_version": REPOSITORY_FORMAT,
            "created_at": datetime.now(UTC).isoformat(),
        }
        try:
            atomic_write_bytes(
                self.root / "repository.json",
                canonical_bytes(metadata),
                replace_existing=False,
                create_parent=False,
                staging_parent=self.root / ".staging" / self.session_id,
            )
        except FileExistsError:
            if not self.exists:
                raise
        fsync_directory(self.root, missing_ok=False)
        self._validate_repository()

    def preserve(
        self,
        *,
        manifest_body: Mapping[str, Any],
        sources: Sequence[NativeSource],
        analysis_source_indices: Sequence[int] | None,
        analysis: Mapping[str, Any],
    ) -> EvidencePublication:
        artifacts, _layout, artifact_refs, analysis_bytes, manifest = self._publication_plan(
            manifest_body, sources, analysis_source_indices, analysis
        )
        manifest_bytes = canonical_bytes(manifest)
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise RepositoryError("LIMIT_EXCEEDED", "Evidence manifest exceeds the byte limit.")
        self.initialize()
        published_refs = [self._publish_artifact(item) for item in artifacts]
        if published_refs != artifact_refs:
            raise RepositoryError("REPOSITORY_CORRUPTION", "Artifact publication changed identity.")
        evidence_id = str(manifest["evidence_id"])
        destination = self._evidence_path(evidence_id)
        if destination.exists():
            self._validate_evidence(destination, expected=manifest)
        else:
            stage = self._new_stage("evidence")
            try:
                (stage / "data").mkdir()
                atomic_write_bytes(
                    stage / ANALYSIS_DATA_PATH,
                    analysis_bytes,
                    replace_existing=False,
                    create_parent=False,
                )
                atomic_write_bytes(
                    stage / "manifest.json",
                    manifest_bytes,
                    replace_existing=False,
                    create_parent=False,
                )
                self._validate_evidence(stage, expected=manifest)
                placement = self._install_staged_bundle(stage, destination)
                if placement is _BundlePlacement.CONCURRENT_BUNDLE:
                    self._validate_evidence(destination, expected=manifest)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        self._sync_evidence_entry(destination)
        return EvidencePublication(evidence_id, len(artifact_refs))

    def complete_preservation(self, evidence_id: str) -> EvidencePublication:
        path = self._require_evidence_path(evidence_id)
        manifest = self._validate_evidence(path)
        self._sync_evidence_entry(path)
        return EvidencePublication(evidence_id, len(manifest.body.artifacts))

    @staticmethod
    def _sync_evidence_entry(path: Path) -> None:
        try:
            fsync_directory(path.parent, missing_ok=False)
        except OSError as error:
            raise PublishedEvidenceSyncError(path.name) from error

    def expected_evidence_id(
        self,
        *,
        manifest_body: Mapping[str, Any],
        sources: Sequence[NativeSource],
        analysis_source_indices: Sequence[int] | None,
        analysis: Mapping[str, Any],
    ) -> str:
        """Derive a publication identity without initializing or writing the repository."""
        return str(
            self._publication_plan(manifest_body, sources, analysis_source_indices, analysis)[4][
                "evidence_id"
            ]
        )

    def _publication_plan(
        self,
        manifest_body: Mapping[str, Any],
        sources: Sequence[NativeSource],
        analysis_source_indices: Sequence[int] | None,
        analysis: Mapping[str, Any],
    ) -> tuple[list[NativeSource], SourceLayout, list[dict[str, Any]], bytes, dict[str, Any]]:
        artifacts, layout = self._publication_layout(
            sources, manifest_body, analysis_source_indices
        )
        artifact_refs = [
            {
                "format_version": REPOSITORY_FORMAT,
                "sha256": artifact.sha256,
                "size_bytes": artifact.size_bytes,
                "role": artifact.role,
                "format": artifact.format,
                "producer": artifact.producer,
            }
            for artifact in artifacts
        ]
        analysis_bytes = canonical_bytes(analysis)
        body = dict(manifest_body)
        body["artifacts"] = artifact_refs
        body["source_layout"] = layout.model_dump(mode="json")
        body["data_files"] = [
            {
                "path": ANALYSIS_DATA_PATH,
                "sha256": hashlib.sha256(analysis_bytes).hexdigest(),
                "size_bytes": len(analysis_bytes),
                "media_type": EVIDENCE_MEDIA_TYPE,
            }
        ]
        evidence_id = hashlib.sha256(canonical_bytes(body)).hexdigest()
        manifest = {
            "format_version": REPOSITORY_FORMAT,
            "evidence_id": evidence_id,
            "body": body,
        }
        return artifacts, layout, artifact_refs, analysis_bytes, manifest

    @staticmethod
    def _publication_files(source: NativeSource) -> list[Path]:
        mode = native_source_mode(source.path)
        if not (stat.S_ISDIR(mode) if source.is_directory else stat.S_ISREG(mode)):
            raise RepositoryError(
                "MISSING_OR_CHANGED_INPUT", "Input kind changed before preservation."
            )
        if not source.is_directory:
            return [source.path]
        try:
            return directory_files(source.path, max_files=source.file_count)
        except InvalidDirectoryMember as error:
            raise RepositoryError(
                "MISSING_OR_CHANGED_INPUT", "Directory membership changed before preservation."
            ) from error
        except RuntimeFailure as error:
            if error.code != "LIMIT_EXCEEDED":
                raise
            raise RepositoryError(
                "MISSING_OR_CHANGED_INPUT", "Directory grew beyond its admitted file count."
            ) from error

    @staticmethod
    def _publication_layout(
        sources: Sequence[NativeSource],
        body: Mapping[str, Any],
        analysis_source_indices: Sequence[int] | None,
    ) -> tuple[list[NativeSource], SourceLayout]:
        groups: list[list[tuple[str | None, NativeSource]]] = []
        for source in sources:
            files = EvidenceRepository._publication_files(source)
            is_directory = source.is_directory
            members = []
            remaining = source.size_bytes
            for path in files:
                try:
                    digest, size = sha256_file(path, max_bytes=remaining)
                except OSError as error:
                    raise NativeSourceIOError(
                        "Could not read the native input for preservation."
                    ) from error
                except RuntimeFailure as error:
                    raise RepositoryError(
                        "MISSING_OR_CHANGED_INPUT", "Input changed before preservation."
                    ) from error
                remaining -= size
                relative = path.relative_to(source.path).as_posix() if is_directory else None
                role = source.role if relative is None else f"{source.role}:{relative}"
                members.append(
                    (
                        relative,
                        NativeSource(path, digest, size, source.format, source.producer, role),
                    )
                )
            digest = (
                bundle_digest(
                    (
                        (relative, member.sha256)
                        for relative, member in members
                        if relative is not None
                    ),
                    expected=source.sha256,
                )
                if is_directory
                else members[0][1].sha256
            )
            if (digest, sum(member.size_bytes for _, member in members)) != (
                source.sha256,
                source.size_bytes,
            ):
                raise RepositoryError(
                    "MISSING_OR_CHANGED_INPUT", "Input changed before preservation."
                )
            groups.append(members)
        expanded_roles = Counter(member.role for members in groups for _, member in members)
        namespace = len({source.role for source in sources}) != len(sources) or any(
            count > 1 for count in expanded_roles.values()
        )
        artifacts: list[NativeSource] = []
        logical: list[LogicalSource] = []
        for index, (source, members) in enumerate(zip(sources, groups, strict=True)):
            prefix = f"source-{index + 1:04d}/" if namespace else ""
            indices = list(range(len(artifacts), len(artifacts) + len(members)))
            artifacts.extend(
                replace(member, role=prefix + member.role) if namespace else member
                for _, member in members
            )
            logical.append(
                LogicalSource(
                    role=prefix + source.role,
                    sha256=source.sha256,
                    size_bytes=source.size_bytes,
                    format=source.format,
                    producer=source.producer,
                    is_directory=source.is_directory,
                    artifact_indices=indices,
                    relative_paths=[relative for relative, _ in members if relative is not None],
                )
            )
        request = AnalysisRequest.model_validate(body["analysis_request"])
        indices = list(
            analysis_source_indices if analysis_source_indices is not None else range(len(sources))
        )
        try:
            layout = SourceLayout(sources=logical, analysis_sources=indices)
            layout.bind_analysis_inputs(request.inputs)
        except ValueError as error:
            raise RepositoryError(
                "MISSING_OR_CHANGED_INPUT", "Analysis inputs could not bind to preserved sources."
            ) from error
        return artifacts, layout

    def read(self, evidence_id: str) -> dict[str, Any]:
        return self._read_manifest(evidence_id).model_dump(mode="json", exclude_unset=True)

    def _require_evidence_path(self, evidence_id: str) -> Path:
        with _verify_repository_component("Evidence inventory path is invalid."):
            self._validate_id(evidence_id)
            if self._inspect_state() is _RepositoryState.UNINITIALIZED:
                raise RepositoryError("MISSING_EVIDENCE", f"Evidence {evidence_id} does not exist.")
            path = self._evidence_path(evidence_id)
            for component in (path.parent, path):
                try:
                    mode = component.lstat().st_mode
                except FileNotFoundError as error:
                    raise RepositoryError(
                        "MISSING_EVIDENCE", f"Evidence {evidence_id} does not exist."
                    ) from error
                if not stat.S_ISDIR(mode):
                    raise RepositoryError(
                        "REPOSITORY_CORRUPTION", "Evidence inventory path must be a directory."
                    )
            return path

    def _read_manifest(self, evidence_id: str) -> EvidenceManifest:
        return self._validate_evidence(self._require_evidence_path(evidence_id))

    def replay_sources(self, evidence_id: str) -> list[EvidenceSource]:
        manifest = self._parse_evidence(self._require_evidence_path(evidence_id))
        return self._analysis_source_references(manifest)

    @staticmethod
    def _analysis_source_references(manifest: EvidenceManifest) -> list[EvidenceSource]:
        indices = manifest.body.source_layout.analysis_sources
        if len(indices) > MAX_INPUTS:
            return []
        evidence_id = manifest.evidence_id
        return [
            EvidenceSource(
                kind="evidence",
                evidence_id=evidence_id,
                artifact_selector=artifact_selector(evidence_id, "logical", index),
            )
            for index in indices
        ]

    def select_source(self, evidence_id: str, *, selector: str | None) -> EvidenceSelection:
        """Resolve validated metadata without reading payloads before runtime admission."""
        manifest = self._parse_evidence(self._require_evidence_path(evidence_id))
        layout = manifest.body.source_layout
        if selector is None:
            if len(layout.analysis_sources) != 1:
                raise RepositoryError(
                    "INVALID_INPUT",
                    "A selector is required unless evidence has one analysis source.",
                )
            return self._source_selection(manifest, layout.sources[layout.analysis_sources[0]])

        files = [
            LogicalSource(
                role=item.role,
                sha256=item.sha256,
                size_bytes=item.size_bytes,
                format=item.format,
                producer=item.producer,
                is_directory=False,
                artifact_indices=[index],
                relative_paths=[],
            )
            for index, item in enumerate(manifest.body.artifacts)
        ]
        selected = next(
            (
                item
                for collection, items in (("artifact", files), ("logical", layout.sources))
                for index, item in enumerate(items)
                if artifact_selector(evidence_id, collection, index) == selector
            ),
            None,
        )
        if selected is None:
            raise RepositoryError("MISSING_EVIDENCE", "The requested evidence source is absent.")
        return self._source_selection(manifest, selected)

    def recover_sources(self, evidence_id: str) -> list[EvidenceSelection]:
        """Verify a known preserved bundle for rescue without trusting store metadata.

        Only a live session's recorded publication ID uses this recovery path. The
        manifest, derived data, native artifacts, and symlink boundaries still validate.
        """
        self._validate_id(evidence_id)
        manifest = self._validate_evidence(self._evidence_path(evidence_id))
        return [
            self._source_selection(manifest, source)
            for source in manifest.body.source_layout.sources
        ]

    def _source_selection(
        self, manifest: EvidenceManifest, selected: LogicalSource
    ) -> EvidenceSelection:
        paths = selected.relative_paths
        members = []
        for position, index in enumerate(selected.artifact_indices):
            item = manifest.body.artifacts[index]
            relative = None
            if selected.is_directory:
                relative = paths[position]
            members.append(
                (
                    relative,
                    NativeSource(
                        self._artifact_path(item.sha256) / "payload",
                        item.sha256,
                        item.size_bytes,
                        item.format,
                        item.producer,
                        item.role,
                        origin=NativeInputOrigin.EVIDENCE,
                    ),
                )
            )
        return EvidenceSelection(manifest.evidence_id, selected, tuple(members))

    def verify_source(self, selection: EvidenceSelection) -> None:
        for _, source in selection.members:
            self._validate_artifact(
                source.path.parent,
                {
                    "format_version": REPOSITORY_FORMAT,
                    "sha256": source.sha256,
                    "size_bytes": source.size_bytes,
                },
            )

    def read_agent_projection(self, evidence_id: str) -> dict[str, Any]:
        """Return a bounded MCP-safe view without weakening canonical provenance."""

        manifest = self._read_manifest(evidence_id)
        body = manifest.body
        capture = body.capture_request
        safe_capture: dict[str, Any] | None = None
        if capture is not None:
            safe_capture = {
                "request_sha256": hashlib.sha256(
                    canonical_bytes(capture.model_dump(mode="json", exclude_unset=True))
                ).hexdigest(),
                "mode": capture.mode,
                "target": {
                    "provider_id": capture.target.provider_id,
                    **(
                        {"budget": capture.target.budget.model_dump(mode="json")}
                        if "budget" in capture.target.model_fields_set
                        else {}
                    ),
                    "argument_count": len(capture.target.argv),
                    "environment_override_count": len(capture.target.environment),
                },
                "experiment_present": capture.experiment is not None,
                "executions": [
                    self._safe_execution_projection(item) for item in capture.executions
                ],
            }
            if capture.experiment is not None:
                # Recompute from validated receipts. Use declaration order, never private labels.
                indices = {case.name: i for i, case in enumerate(capture.experiment.cases)}
                for projected, receipt in zip(
                    safe_capture["executions"], capture.executions, strict=True
                ):
                    projected["case_index"] = indices[receipt.case]
                blocks, _ = experiment_blocks(
                    capture.experiment,
                    [
                        item.model_dump(
                            include={"case", "block", "status", "returncode_scope", "wall_time_ns"}
                        )
                        for item in capture.executions
                    ],
                )
                rows = blocks[1]["rows"]
                for row in rows:
                    for key in ("baseline_case", "candidate_case"):
                        row[key] = indices[row[key]]
                safe_capture["paired_comparisons"] = canonical_result_value(rows)
        analysis = body.analysis_request
        failure = {"code": analysis.failure.code} if analysis.failure is not None else None
        # Reconstruct the allowlisted signal even for captures saved by older versions.
        if (
            failure is not None
            and capture is not None
            and (
                capture.target.provider_id == "perf"
                or (
                    failure["code"] == "EXECUTION_FAILURE"
                    and not body.source_layout.analysis_sources
                )
            )
            and (
                code := capture_diagnostics.collector_denial(
                    capture.target.provider_id,
                    (
                        (
                            item.returncode,
                            console.model_dump() if (console := item.console_diagnostics) else None,
                        )
                        for item in capture.executions
                    ),
                    {
                        source.role: self._artifact_path(source.sha256) / "payload"
                        for source in body.source_layout.sources
                    },
                    self.root,
                )
            )
        ):
            failure["collector_diagnostic"] = code
        safe_analysis = {
            "request_sha256": hashlib.sha256(
                canonical_bytes(analysis.model_dump(mode="json", exclude_unset=True))
            ).hexdigest(),
            "operation": analysis.operation,
            "inputs": [{"sha256": item.sha256, "format": item.format} for item in analysis.inputs],
            "offset": analysis.offset,
            "failure": failure,
        }
        return {
            "format_version": manifest.format_version,
            "evidence_id": manifest.evidence_id,
            "analysis_sources": [
                source.model_dump(mode="json")
                for source in self._analysis_source_references(manifest)
            ],
            "logical_sources": [
                {"sha256": item.sha256, "size_bytes": item.size_bytes, "format": item.format}
                | {"source": evidence_source(evidence_id, "logical", index)}
                for index, item in enumerate(body.source_layout.sources)
            ],
            "body": {
                "evidence_kind": body.evidence_kind,
                "operation": body.operation,
                "provider": body.provider.model_dump(mode="json"),
                "inputs": [
                    item.model_dump(include={"sha256", "size_bytes", "format"})
                    for item in body.inputs
                ],
                "capture_request": safe_capture,
                "analysis_request": safe_analysis,
                "episode": body.episode.model_dump(mode="json"),
                "coverage": body.coverage.model_dump(mode="json"),
                "limitations": {
                    "count": len(body.limitations),
                    "sha256": hashlib.sha256(canonical_bytes(body.limitations)).hexdigest(),
                },
                "artifacts": [
                    item.model_dump(include={"sha256", "size_bytes", "format"})
                    | {"source": evidence_source(evidence_id, "artifact", index)}
                    for index, item in enumerate(body.artifacts)
                ],
                "data_files": [
                    item.model_dump(include={"sha256", "size_bytes", "media_type"})
                    for item in body.data_files
                ],
            },
        }

    @staticmethod
    def _safe_execution_projection(execution: CaptureExecution) -> dict[str, Any]:
        diagnostic_counts = {
            "stdout_observed_bytes",
            "stderr_observed_bytes",
            "stdout_retained_bytes",
            "stderr_retained_bytes",
            "stdout_omitted_bytes",
            "stderr_omitted_bytes",
            "stdout_complete",
            "stderr_complete",
        }
        return execution.model_dump(
            mode="json",
            include={
                "block": True,
                "returncode": True,
                "returncode_scope": True,
                "collector_executable_sha256": True,
                "workload_executable_sha256": True,
                "workload_returncode": True,
                "status": True,
                "failure_code": True,
                "missing_artifact_roles": True,
                "artifact_rejections": True,
                "wall_time_ns": True,
                "limit": True,
                "containment": True,
                "output_streams": True,
                "console_diagnostics": diagnostic_counts,
                "semantic_oracle": {
                    "returncode": True,
                    "status": True,
                    "failure_code": True,
                    "limit": True,
                    "output_streams": True,
                    "console_diagnostics": diagnostic_counts,
                },
            },
        )

    def query(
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
        if type(limit) is not int or not 1 <= limit <= 200:
            raise RepositoryError("INVALID_INPUT", "limit must be an integer between 1 and 200")
        for name, text in (
            ("evidence_kind", evidence_kind),
            ("operation", operation),
            ("provider_id", provider_id),
        ):
            if text is None:
                continue
            if not isinstance(text, str):
                raise RepositoryError("INVALID_INPUT", f"{name} must be a string")
            try:
                text.encode("utf-8")
            except UnicodeEncodeError as error:
                raise RepositoryError("INVALID_INPUT", f"{name} must be valid UTF-8") from error
        if input_sha256 is not None and not _is_digest(input_sha256):
            raise RepositoryError(
                "INVALID_INPUT", "input_sha256 must be a lowercase SHA-256 digest"
            )
        for name, bound in (("created_after", created_after), ("created_before", created_before)):
            if bound is not None and (not isinstance(bound, datetime) or bound.utcoffset() is None):
                raise RepositoryError("INVALID_INPUT", f"{name} must include a timezone")
        if creation_bounds_reversed(created_after, created_before):
            raise RepositoryError("INVALID_INPUT", "created_after must not exceed created_before")
        if self._inspect_state() is _RepositoryState.UNINITIALIZED:
            if cursor is not None:
                raise RepositoryError(
                    "INVALID_INPUT", "Repository query continuation has no inventory."
                )
            return {
                "evidence": [],
                "continuation": None,
                "inventory_digest": _empty_digest(),
                "inventory_status": "absent",
                "inventory_size": 0,
                "match_status": "no_matches",
            }
        evidence_root = self.root / "evidence" / "sha256"
        inventory = self._validate_inventory_layout(evidence_root)
        # The validated shard is the first two hex digits, so ID order is also path order.
        inventory.sort()
        inventory_digest = hashlib.sha256("\n".join(inventory).encode()).hexdigest()
        filters = EvidenceQueryFilters(
            evidence_kind=evidence_kind,
            operation=operation,
            provider_id=provider_id,
            input_sha256=input_sha256,
            created_after=created_after,
            created_before=created_before,
        )
        query_digest = filters.digest()
        offset = self._decode_cursor(cursor, inventory_digest, query_digest)
        if cursor is not None and offset >= len(inventory):
            raise RepositoryError(
                "INVALID_INPUT", "Repository query continuation is beyond the inventory."
            )
        matches: list[dict[str, Any]] = []
        next_offset: int | None = None
        for index in range(offset, len(inventory)):
            manifest = self._validate_evidence(self._evidence_path(inventory[index]))
            if not filters.matches(manifest.body):
                continue
            if len(matches) == limit:
                next_offset = index
                break
            matches.append(self._summary(manifest))
        continuation = (
            encode_page_token(
                {"inventory": inventory_digest, "query": query_digest, "offset": next_offset}
            )
            if next_offset is not None
            else None
        )
        return {
            "evidence": matches,
            "continuation": continuation,
            "inventory_digest": inventory_digest,
            "inventory_status": "available" if inventory else "empty",
            "inventory_size": len(inventory),
            "match_status": "matched" if matches else "no_matches",
        }

    def cleanup_abandoned_staging(self) -> None:
        """Remove only staging owned by process identities proven dead."""

        self._validate_repository()
        staging = self.root / ".staging"
        for owner in staging.iterdir():
            if owner.name == self.session_id or owner.is_symlink() or not owner.is_dir():
                continue
            pid_text = owner.name.split("-", 1)[0]
            if not pid_text.isascii() or not pid_text.isdecimal():
                continue
            try:
                pid = int(pid_text)
                if pid == 0 or psutil.pid_exists(pid):
                    continue
            except (OSError, ValueError, OverflowError):
                continue
            # Claim the tree before traversing it. A later sweep can recover the
            # claim under our PID if this process exits before deletion finishes.
            claimed = staging / f"{self.session_id}-cleanup-{uuid4().hex}"
            try:
                rename_exclusive(owner, claimed)
            except (FileNotFoundError, FileExistsError):
                continue
            shutil.rmtree(claimed)

    def _publish_artifact(self, artifact: NativeSource) -> dict[str, Any]:
        if not stat.S_ISREG(native_source_mode(artifact.path)):
            raise RepositoryError(
                "MISSING_OR_CHANGED_INPUT", "Native input kind changed before artifact publication."
            )
        destination = self._artifact_path(artifact.sha256)
        metadata = {
            "format_version": REPOSITORY_FORMAT,
            "sha256": artifact.sha256,
            "size_bytes": artifact.size_bytes,
        }
        if destination.exists():
            self._validate_artifact(destination, metadata)
        else:
            stage = self._new_stage("artifact")
            try:
                try:
                    copy_verified_file(artifact, stage / "payload")
                except NativeSourceIOError:
                    # Keep the source-read identity so a completed capture stays retryable.
                    raise
                except RuntimeFailure as error:
                    raise RepositoryError(error.code, error.message) from error
                with (stage / "payload").open("rb") as stream:
                    os.fsync(stream.fileno())
                atomic_write_bytes(
                    stage / "artifact.json",
                    canonical_bytes(metadata),
                    replace_existing=False,
                    create_parent=False,
                )
                self._validate_artifact(stage, metadata)
                placement = self._install_staged_bundle(stage, destination)
                if placement is _BundlePlacement.CONCURRENT_BUNDLE:
                    self._validate_artifact(destination, metadata)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        fsync_directory(destination.parent, missing_ok=False)
        return {
            **metadata,
            "role": artifact.role,
            "format": artifact.format,
            "producer": artifact.producer,
        }

    def _install_staged_bundle(self, stage: Path, destination: Path) -> _BundlePlacement:
        """Place a validated stage or report that another publisher installed the bundle."""
        try:
            with self._store_directory(destination.parent) as parent_fd:
                if parent_fd is None:
                    parent_identity = destination.parent.lstat()
                    bound: dict[str, int] = {}
                else:
                    parent_identity = os.fstat(parent_fd)
                    bound = {"destination_parent_fd": parent_fd}
                fsync_directory(stage, missing_ok=False)
                rename_exclusive(
                    stage, destination, expected_destination_parent=parent_identity, **bound
                )
        except OSError as error:
            if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            return _BundlePlacement.CONCURRENT_BUNDLE
        return _BundlePlacement.INSTALLED

    @contextmanager
    def _store_directory(self, path: Path) -> Iterator[int | None]:
        """Create and open a store directory one checked component at a time.

        Each component is opened relative to the already-checked descriptor without
        following symlinks, so a replaced intermediate directory cannot redirect publication
        outside the store. Windows keeps the path-based symlink checks.
        """
        self._assert_no_symlink_path(path)
        if os.name == "nt":
            path.mkdir(parents=True, exist_ok=True)
            self._assert_no_symlink_path(path)
            yield None
            return
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open(self.root, flags)
        try:
            for part in path.relative_to(self.root).parts:
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=descriptor)
                try:
                    child = os.open(part, flags, dir_fd=descriptor)
                except OSError as error:
                    if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise RepositoryError(
                            "REPOSITORY_CORRUPTION", "Repository paths must not contain symlinks."
                        ) from error
                    raise
                os.close(descriptor)
                descriptor = child
            yield descriptor
        finally:
            os.close(descriptor)

    def _new_stage(self, kind: str) -> Path:
        root = self.root / ".staging" / self.session_id
        self._assert_no_symlink_path(root)
        root.mkdir(parents=True, exist_ok=True)
        self._assert_no_symlink_path(root)
        return Path(tempfile.mkdtemp(prefix=f"{kind}-{uuid4().hex}-", dir=root))

    def _read_document[M: BaseModel](self, path: Path, model: type[M]) -> M:
        with _verify_repository_component("Evidence metadata is invalid."):
            self._assert_no_symlink_path(path)
            limit = MAX_MANIFEST_BYTES if model is EvidenceManifest else MAX_METADATA_BYTES
            try:
                payload = BoundedFileSystem((self.root,)).read_bytes(path, max_bytes=limit)
            except DomainError as error:
                if error.code == ErrorCode.LIMIT_EXCEEDED:
                    raise RepositoryError(
                        "LIMIT_EXCEEDED", f"Evidence metadata exceeds {limit} bytes."
                    ) from error
                raise
            value = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=unique_json_object,
                parse_int=_manifest_integer if model is EvidenceManifest else int,
            )
            header = VersionHeader.model_validate(value)
            if header.format_version != REPOSITORY_FORMAT:
                raise RepositoryError(
                    "UNSUPPORTED_REPOSITORY_FORMAT", "The evidence format is unsupported."
                )
            return model.model_validate(value)

    def _validate_repository(self) -> None:
        self._read_document(self.root / "repository.json", RepositoryMetadata)
        self._validate_repository_layout()

    def _validate_artifact(self, path: Path, expected: Mapping[str, Any]) -> None:
        with _verify_repository_component("Artifact bundle is incomplete."):
            self._assert_no_symlink_path(path)
            entries = {item.name for item in path.iterdir()}
            if entries != {"artifact.json", "payload"} or any(
                item.is_symlink() for item in path.iterdir()
            ):
                raise RepositoryError("REPOSITORY_CORRUPTION", "Artifact bundle layout is invalid.")
            metadata = self._read_document(path / "artifact.json", ArtifactMetadata).model_dump(
                mode="json"
            )
            digest, size = sha256_file(path / "payload", max_bytes=expected["size_bytes"])
        if metadata != expected or digest != expected["sha256"] or size != expected["size_bytes"]:
            raise RepositoryError("REPOSITORY_CORRUPTION", "Artifact bundle digest mismatch.")

    def _parse_evidence(
        self, path: Path, expected: Mapping[str, Any] | None = None
    ) -> EvidenceManifest:
        manifest = self._read_document(path / "manifest.json", EvidenceManifest)
        serialized = manifest.model_dump(mode="json", exclude_unset=True)
        try:
            evidence_id = hashlib.sha256(canonical_bytes(serialized["body"])).hexdigest()
        except ValueError as exc:
            raise RepositoryError(
                "REPOSITORY_CORRUPTION", "Evidence is not canonical JSON."
            ) from exc
        if evidence_id != manifest.evidence_id or (expected is None and evidence_id != path.name):
            raise RepositoryError(
                "REPOSITORY_CORRUPTION", "Evidence identity does not match its body."
            )
        if expected is not None and serialized != expected:
            raise RepositoryError("REPOSITORY_CORRUPTION", "Existing evidence bundle differs.")
        return manifest

    def _validate_evidence(
        self, path: Path, expected: Mapping[str, Any] | None = None
    ) -> EvidenceManifest:
        manifest = self._parse_evidence(path, expected)
        for item in manifest.body.data_files:
            with _verify_repository_component("Evidence data is missing or invalid."):
                data_path = path / item.path
                self._assert_no_symlink_path(data_path)
                digest, size = sha256_file(data_path, max_bytes=item.size_bytes)
            if (digest, size) != (item.sha256, item.size_bytes):
                raise RepositoryError("REPOSITORY_CORRUPTION", "Evidence data digest mismatch.")
        for artifact in manifest.body.artifacts:
            self._validate_artifact(
                self._artifact_path(artifact.sha256),
                {
                    "format_version": REPOSITORY_FORMAT,
                    "sha256": artifact.sha256,
                    "size_bytes": artifact.size_bytes,
                },
            )
        return manifest

    def _validate_repository_layout(self) -> None:
        with _verify_repository_component("Evidence repository layout is incomplete."):
            for relative in _INITIAL_DIRECTORIES:
                path = self.root / relative
                self._assert_no_symlink_path(path)
                if not stat.S_ISDIR(path.stat().st_mode):
                    raise RepositoryError(
                        "REPOSITORY_CORRUPTION", "Evidence repository layout is incomplete."
                    )

    def _validate_inventory_layout(self, evidence_root: Path) -> list[str]:
        ids: list[str] = []
        with _verify_repository_component("Evidence inventory is incomplete."):
            for prefix in evidence_root.iterdir():
                self._assert_no_symlink_path(prefix)
                if (
                    not stat.S_ISDIR(prefix.stat().st_mode)
                    or len(prefix.name) != 2
                    or any(character not in "0123456789abcdef" for character in prefix.name)
                ):
                    raise RepositoryError(
                        "REPOSITORY_CORRUPTION", "Evidence inventory prefix is invalid."
                    )
                for bundle in prefix.iterdir():
                    self._assert_no_symlink_path(bundle)
                    manifest = bundle / "manifest.json"
                    if (
                        not stat.S_ISDIR(bundle.stat().st_mode)
                        or not _is_digest(bundle.name)
                        or bundle.name[:2] != prefix.name
                        or not stat.S_ISREG(manifest.stat().st_mode)
                    ):
                        raise RepositoryError(
                            "REPOSITORY_CORRUPTION", "Evidence inventory bundle is invalid."
                        )
                    ids.append(bundle.name)
        return ids

    def _assert_no_symlink_path(self, path: Path) -> None:
        self._require_resolved_root()
        try:
            relative = path.relative_to(self.root)
        except ValueError as exc:
            raise RepositoryError(
                "REPOSITORY_CORRUPTION", "Repository path escapes the evidence data directory."
            ) from exc
        current = str(self.root)
        for part in ("", *relative.parts):
            if part:
                current = os.path.join(current, part)
            try:
                is_symlink = stat.S_ISLNK(os.lstat(current).st_mode)
            except OSError as error:
                if error.errno not in {errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP}:
                    raise
                continue
            except ValueError:
                continue
            if is_symlink:
                raise RepositoryError(
                    "REPOSITORY_CORRUPTION", "Repository paths must not contain symlinks."
                )

    @staticmethod
    def _summary(manifest: EvidenceManifest) -> dict[str, Any]:
        body = manifest.body
        return {
            "evidence_id": manifest.evidence_id,
            "evidence_kind": body.evidence_kind,
            "operation": body.operation,
            "provider": body.provider.model_dump(mode="json"),
            "created_at": body.episode.created_at,
            "coverage": body.coverage.model_dump(mode="json"),
            "limitations": body.limitations,
        }

    @staticmethod
    def _decode_cursor(cursor: str | None, inventory_digest: str, query_digest: str) -> int:
        if cursor is None:
            return 0
        try:
            value = decode_page_token(cursor)
            if value["inventory"] != inventory_digest:
                raise RepositoryError("INVALID_INPUT", "Repository query continuation is stale.")
            if value["query"] != query_digest:
                raise RepositoryError(
                    "INVALID_INPUT", "Repository query continuation does not match its filters."
                )
            return page_offset(value["offset"])
        except RepositoryError:
            raise
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise RepositoryError(
                "INVALID_INPUT", "Repository query continuation is invalid."
            ) from exc

    def _artifact_path(self, digest: str) -> Path:
        return self.root / "artifacts" / "sha256" / digest[:2] / digest

    def _evidence_path(self, evidence_id: str) -> Path:
        return self.root / "evidence" / "sha256" / evidence_id[:2] / evidence_id

    @staticmethod
    def _validate_id(value: str) -> None:
        if not _is_digest(value):
            raise RepositoryError(
                "INVALID_INPUT", "evidence_id must be a lowercase SHA-256 digest."
            )


def _empty_digest() -> str:
    return hashlib.sha256(b"").hexdigest()


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(LOWERCASE_SHA256_PATTERN, value) is not None
