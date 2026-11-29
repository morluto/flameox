"""Native input identity and bounded filesystem traversal shared by runtime and storage."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO

from flameox.filesystem import BoundedFileSystem
from flameox.native_input import open_verified_file
from flameox.paths import normalized_relative_path
from flameox.runtime_contracts import RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode


class DirectoryReadFailure(RuntimeFailure):
    """Filesystem I/O failed while enumerating directory members."""


class InvalidDirectoryMember(RuntimeFailure):
    """A readable directory contains a member outside the native input contract."""


@dataclass(frozen=True, slots=True)
class NativeMember:
    relative_path: str
    sha256: str
    size_bytes: int

    def open_verified(self, root: Path) -> AbstractContextManager[BinaryIO]:
        return open_verified_file(
            root / self.relative_path, root=root, size_bytes=self.size_bytes, sha256=self.sha256
        )

    def read_verified(self, root: Path) -> bytes:
        """Read a bounded snapshot of this admitted directory member."""
        with self.open_verified(root) as stream:
            return stream.read()


@dataclass(frozen=True, slots=True)
class NativeSource:
    path: Path
    sha256: str
    size_bytes: int
    format: str
    producer: str | None
    role: str
    directory_file_count: int | None = None
    directory_members: tuple[NativeMember, ...] | None = None

    @property
    def is_directory(self) -> bool:
        return self.directory_file_count is not None or self.directory_members is not None

    def open_verified(
        self, *, verify_on_error: tuple[type[Exception], ...] = ()
    ) -> AbstractContextManager[BinaryIO]:
        if self.is_directory:
            raise DomainError(ErrorCode.DECODE_FAILURE, "The reader requires a native file.")
        return open_verified_file(
            self.path,
            root=self.path.parent,
            size_bytes=self.size_bytes,
            sha256=self.sha256,
            verify_on_error=verify_on_error,
        )

    def read_verified(self) -> bytes:
        with self.open_verified() as stream:
            return stream.read()

    def public(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "format": self.format,
            "producer": self.producer,
            "role": self.role,
        }


def bundle_digest(members: Iterable[tuple[str, str]], *, expected: str | None = None) -> str:
    ordered = sorted(members, key=lambda item: PurePosixPath(item[0]))
    digest = _ordered_digest(ordered)
    if expected is not None and digest != expected:
        # Format 4 originally used host Path ordering. Keep those Windows identities readable.
        ordered.sort(key=lambda item: PureWindowsPath(item[0]))
        if _ordered_digest(ordered) == expected:
            return expected
    return digest


def _ordered_digest(members: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for relative, sha256 in members:
        digest.update(relative.encode() + bytes.fromhex(sha256))
    return digest.hexdigest()


def sha256_file(path: Path, *, max_bytes: int | None = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    try:
        with (
            BoundedFileSystem((path.parent,)).open_regular(path, max_bytes=max_bytes) as descriptor,
            os.fdopen(descriptor, "rb", closefd=False) as stream,
        ):
            while chunk := stream.read(
                1024 * 1024 if max_bytes is None else min(1024 * 1024, max_bytes - size + 1)
            ):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_bytes")
                digest.update(chunk)
    except DomainError as error:
        if error.code is ErrorCode.LIMIT_EXCEEDED:
            raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_bytes") from error
        raise RuntimeFailure("INVALID_INPUT", "Source must be a regular file") from error
    return digest.hexdigest(), size


def copy_verified_file(source: NativeSource, target: Path) -> None:
    """Copy only the admitted bytes of a regular file."""
    _copy_admitted_input(source.open_verified(), target)


def copy_verified_source(source: NativeSource, target: Path) -> None:
    """Materialize the admitted file or exact directory member inventory."""
    if source.directory_members is None:
        copy_verified_file(source, target)
        return
    target.mkdir()
    for member in source.directory_members:
        destination = target / member.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        _copy_admitted_input(member.open_verified(source.path), destination)


def _copy_admitted_input(opened: AbstractContextManager[BinaryIO], target: Path) -> None:
    try:
        with opened as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
    except DomainError as error:
        if error.code is not ErrorCode.MISSING_OR_CHANGED_INPUT:
            raise
        raise RuntimeFailure("MISSING_OR_CHANGED_INPUT", "Input changed during copying") from error


def directory_files(path: Path, *, max_files: int | None = None) -> list[Path]:
    files: list[Path] = []
    pending = [path]
    try:
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    item = Path(entry.path)
                    if entry.is_symlink():
                        raise InvalidDirectoryMember(
                            "INVALID_INPUT", f"Directory sources cannot contain symlinks: {item}"
                        )
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(item)
                    elif entry.is_file(follow_symlinks=False):
                        normalized_relative_path(item.relative_to(path).as_posix())
                        files.append(item)
                        if max_files is not None and len(files) > max_files:
                            raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_files")
                    else:
                        raise InvalidDirectoryMember(
                            "INVALID_INPUT",
                            f"Directory sources cannot contain special files: {item}",
                        )
    except ValueError as error:
        raise InvalidDirectoryMember(
            "INVALID_INPUT", "Directory members must have normalized relative POSIX paths"
        ) from error
    except (FileNotFoundError, NotADirectoryError) as error:
        raise RuntimeFailure(
            "INVALID_INPUT", "Could not enumerate the complete source directory"
        ) from error
    except OSError as error:
        raise DirectoryReadFailure(
            "INVALID_INPUT", "Could not enumerate the complete source directory"
        ) from error
    return sorted(files, key=lambda member: PurePosixPath(member.relative_to(path).as_posix()))


def hash_path(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, int, int | None]:
    """Return the digest, size, and directory member count (None for a regular file)."""
    digest, size, members = hash_path_members(
        path, max_bytes=max_bytes, max_files=max_files, expected_sha256=expected_sha256
    )
    return digest, size, None if members is None else len(members)


def hash_path_members(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, int, tuple[NativeMember, ...] | None]:
    """Return the digest, size, and admitted member identities (None for a regular file)."""
    if path.is_file():
        if max_files is not None and max_files < 1:
            raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_files")
        digest, size = sha256_file(path, max_bytes=max_bytes)
        return digest, size, None
    if not path.is_dir():
        raise RuntimeFailure("INVALID_INPUT", f"Source is not a regular file or directory: {path}")
    members: list[NativeMember] = []
    size = 0
    files = directory_files(path, max_files=max_files)
    for item in files:
        digest, item_size = sha256_file(
            item, max_bytes=None if max_bytes is None else max_bytes - size
        )
        members.append(NativeMember(item.relative_to(path).as_posix(), digest, item_size))
        size += item_size
    digest = bundle_digest(
        ((member.relative_path, member.sha256) for member in members),
        expected=expected_sha256,
    )
    return digest, size, tuple(members)


def verify_source_identity(source: NativeSource) -> None:
    """Recheck an admitted input within its original byte and member bounds."""
    changed = f"Input changed during analysis: {source.path}"
    member_limit = source.directory_file_count if source.directory_file_count is not None else 1
    try:
        current = hash_path(
            source.path,
            max_bytes=source.size_bytes,
            max_files=member_limit,
            expected_sha256=source.sha256,
        )
    except RuntimeFailure as error:
        raise RuntimeFailure("MISSING_OR_CHANGED_INPUT", changed) from error
    except OSError as error:
        raise RuntimeFailure("IO_FAILURE", "Could not verify the admitted input.") from error
    if current != (source.sha256, source.size_bytes, source.directory_file_count):
        raise RuntimeFailure("MISSING_OR_CHANGED_INPUT", changed)
