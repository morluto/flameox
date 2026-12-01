from __future__ import annotations

import hashlib
import os
import shutil
import stat
from pathlib import Path

from flameox.canonical import sha256_id
from flameox.executable_models import (
    ExecutableIdentity,
    ExecutablePolicyDecision,
    ExecutableResolutionOrigin,
    ExecutableResolutionRequest,
    ExecutableTrustPolicy,
    ResolvedExecutable,
)
from flameox.filesystem import owned_binary_stream, resolve_directory
from flameox.runtime_errors import DomainError, ErrorCode


class ExecutableResolver:
    """Resolve, authorize, and identify the exact executable selected for a request."""

    def resolve(self, request: ExecutableResolutionRequest) -> ResolvedExecutable:
        try:
            cwd = resolve_directory(request.cwd)
        except (OSError, RuntimeError, ValueError) as error:
            raise self._refused(
                request.token, "Executable working directory cannot be resolved."
            ) from error

        matched_path_entry: Path | None = None
        if os.path.dirname(request.token):
            candidate = Path(request.token)
            invocation_path = candidate if candidate.is_absolute() else cwd / candidate
            invocation_path = invocation_path.absolute()
            origin = ExecutableResolutionOrigin.EXPLICIT_PATH
        else:
            for entry in _search_directories(request.environment.get("PATH"), cwd):
                located = shutil.which(str(entry / request.token))
                if located is not None:
                    invocation_path = Path(located)
                    matched_path_entry = entry
                    break
            else:
                raise DomainError(
                    ErrorCode.UNAVAILABLE_CAPABILITY,
                    f"Executable {request.token!r} was not found in the request PATH.",
                    details={"executable": request.token},
                )
            origin = ExecutableResolutionOrigin.PATH_SEARCH

        try:
            canonical_target = invocation_path.resolve(strict=True)
            target_stat = canonical_target.stat()
        except (OSError, RuntimeError) as exc:
            raise self._refused(
                request.token,
                "Executable target is missing or cannot be resolved.",
            ) from exc
        if not canonical_target.is_file() or not os.access(invocation_path, os.X_OK):
            raise self._refused(request.token, "Executable target is not a runnable regular file.")

        decision = self._authorize(request, canonical_target)
        try:
            identity = _identity(canonical_target, target_stat)
        except OSError as error:
            raise self._refused(request.token, "Executable target cannot be read.") from error
        return ResolvedExecutable(
            requested_token=request.token,
            invocation_path=invocation_path,
            canonical_target=canonical_target,
            origin=origin,
            matched_path_entry=matched_path_entry,
            identity=identity,
            policy_decision=decision,
        )

    def resolve_host_tool(
        self,
        token: str,
        *,
        cwd: Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> ResolvedExecutable | None:
        """Resolve an optional host tool through the same authoritative binding path."""
        working_directory = cwd or Path.cwd()
        selected_environment = dict(os.environ if environment is None else environment)
        try:
            return self.resolve(
                ExecutableResolutionRequest(
                    token=token,
                    cwd=working_directory,
                    environment=selected_environment,
                    policy=ExecutableTrustPolicy.TRUSTED_HOST_TOOL,
                )
            )
        except DomainError as error:
            if error.code is ErrorCode.UNAVAILABLE_CAPABILITY:
                return None
            raise

    def require_host_tool(
        self,
        token: str,
        *,
        cwd: Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> ResolvedExecutable:
        """Resolve a required host tool or raise the resolver's typed unavailable error."""

        binding = self.resolve_host_tool(token, cwd=cwd, environment=environment)
        if binding is None:
            raise DomainError(
                ErrorCode.UNAVAILABLE_CAPABILITY,
                f"Executable {token!r} was not found in the request PATH.",
                details={"executable": token},
            )
        return binding

    def revalidate(self, resolved: ResolvedExecutable) -> ResolvedExecutable:
        """Recheck that a previously bound invocation still selects the same file bytes."""

        try:
            canonical_target = resolved.invocation_path.resolve(strict=True)
            target_stat = canonical_target.stat()
        except (OSError, RuntimeError) as exc:
            raise self._changed(resolved, "The bound executable is no longer available.") from exc
        if canonical_target != resolved.canonical_target:
            raise self._changed(
                resolved,
                "The bound executable now resolves to a different target.",
            )
        if not stat.S_ISREG(target_stat.st_mode):
            raise self._changed(resolved, "The bound executable is no longer a regular file.")
        try:
            current_identity = _identity(canonical_target, target_stat)
        except OSError as error:
            raise self._changed(resolved, "The bound executable cannot be read.") from error
        if current_identity != resolved.identity:
            raise self._changed(resolved, "The bound executable changed after planning.")
        return resolved

    def _authorize(
        self,
        request: ExecutableResolutionRequest,
        canonical_target: Path,
    ) -> ExecutablePolicyDecision:
        if request.policy is ExecutableTrustPolicy.TRUSTED_HOST_TOOL:
            return ExecutablePolicyDecision(policy=request.policy, allowed=True)

        try:
            roots = tuple(root.resolve(strict=True) for root in request.allowed_roots)
        except (OSError, RuntimeError) as error:
            raise self._refused(
                request.token, "Executable authorization roots cannot be resolved."
            ) from error
        for root in roots:
            try:
                canonical_target.relative_to(root)
            except ValueError:
                continue
            return ExecutablePolicyDecision(
                policy=request.policy,
                allowed=True,
                matched_root=root,
            )
        raise self._refused(
            request.token,
            f"Executable target is not authorized by {request.policy.value!r} policy.",
        )

    @staticmethod
    def _refused(token: str, message: str) -> DomainError:
        return DomainError(
            ErrorCode.EXECUTION_FAILURE,
            message,
            details={"executable": token},
        )

    @staticmethod
    def _changed(resolved: ResolvedExecutable, message: str) -> DomainError:
        return DomainError(
            ErrorCode.MISSING_OR_CHANGED_INPUT,
            message,
            details={"executable": resolved.requested_token},
        )


def _search_directories(value: str | None, cwd: Path) -> tuple[Path, ...]:
    if value is None:
        raise DomainError(
            ErrorCode.UNAVAILABLE_CAPABILITY,
            "A bare executable name requires PATH in the request environment.",
        )
    return tuple((cwd / item).absolute() for item in value.split(os.pathsep))


def _fingerprint_metadata(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _identity(path: Path, admitted: os.stat_result) -> ExecutableIdentity:
    digest = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with owned_binary_stream(descriptor, "rb") as stream:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise DomainError(
                ErrorCode.MISSING_OR_CHANGED_INPUT, "Executable target is not a regular file."
            )
        fingerprint = _fingerprint_metadata(opened)
        if fingerprint != _fingerprint_metadata(admitted):
            raise OSError("Executable target changed before fingerprinting.")
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if (
            _fingerprint_metadata(os.fstat(descriptor)) != fingerprint
            or _fingerprint_metadata(path.stat()) != fingerprint
        ):
            raise OSError("Executable target changed during fingerprinting.")
    return ExecutableIdentity(
        sha256=sha256_id(digest.hexdigest()),
        size=opened.st_size,
        mode=stat.S_IMODE(opened.st_mode),
        device=opened.st_dev,
        inode=opened.st_ino,
        modified_ns=opened.st_mtime_ns,
    )
