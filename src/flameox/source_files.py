"""Native input identity and bounded filesystem traversal shared by runtime and storage."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import stat
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO, ClassVar, Never

from flameox.filesystem import BoundedFileSystem, UnavailablePath
from flameox.native_input import NativeInputOrigin, open_verified_file
from flameox.paths import normalized_relative_path
from flameox.runtime_contracts import RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode


class NativeSourceIOError(RuntimeFailure):
    """A filesystem failure prevented reading native input."""

    def __init__(self, message: str) -> None:
        super().__init__("IO_FAILURE", message)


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
class NativeFileInventory:
    sha256: str
    size_bytes: int
    header: bytes
    directory_members: ClassVar[None] = None
    file_count: ClassVar[int] = 1


@dataclass(frozen=True, slots=True)
class NativeDirectoryInventory:
    sha256: str
    size_bytes: int
    directory_members: tuple[NativeMember, ...]
    header: ClassVar[None] = None

    @property
    def file_count(self) -> int:
        return len(self.directory_members)


@dataclass(frozen=True, slots=True)
class NativeSource:
    path: Path
    sha256: str
    size_bytes: int
    format: str
    producer: str | None
    role: str
    directory_members: tuple[NativeMember, ...] | None = None
    origin: NativeInputOrigin = NativeInputOrigin.REQUEST

    @property
    def directory_file_count(self) -> int | None:
        return None if self.directory_members is None else len(self.directory_members)

    @property
    def is_directory(self) -> bool:
        return self.directory_members is not None

    @property
    def file_count(self) -> int:
        members = self.directory_members
        return 1 if members is None else len(members)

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
            origin=self.origin,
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
    inventory = _inventory_file(path, max_bytes=max_bytes)
    return inventory.sha256, inventory.size_bytes


def _inventory_file(path: Path, *, max_bytes: int | None) -> NativeFileInventory:
    digest = hashlib.sha256()
    size = 0
    header = b""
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
                if len(header) < 16:
                    header += chunk[: 16 - len(header)]
                digest.update(chunk)
    except UnavailablePath as error:
        raise RuntimeFailure(
            "MISSING_OR_CHANGED_INPUT", "Native input is no longer available."
        ) from error
    except DomainError as error:
        if error.code is ErrorCode.LIMIT_EXCEEDED:
            raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_bytes") from error
        raise RuntimeFailure("INVALID_INPUT", "Source must be a regular file") from error
    return NativeFileInventory(digest.hexdigest(), size, header)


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
        if error.code is ErrorCode.IO_FAILURE:
            raise NativeSourceIOError(error.message) from error
        if error.code in {ErrorCode.REPOSITORY_IO_FAILURE, ErrorCode.REPOSITORY_CORRUPTION}:
            raise RuntimeFailure(error.code.value, error.message) from error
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
                    # lstat the member: DirEntry.is_* report False for a member that vanished
                    # while its type was unknown, which would misreport it as a special file.
                    mode = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISLNK(mode):
                        raise InvalidDirectoryMember(
                            "INVALID_INPUT", f"Directory sources cannot contain symlinks: {item}"
                        )
                    if stat.S_ISDIR(mode):
                        pending.append(item)
                    elif stat.S_ISREG(mode):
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
    except OSError as error:
        _raise_native_lookup_error(error, "Could not read the source directory.")
    return sorted(files, key=lambda member: PurePosixPath(member.relative_to(path).as_posix()))


def _raise_native_lookup_error(error: OSError, message: str) -> Never:
    if error.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
        raise RuntimeFailure(
            "MISSING_OR_CHANGED_INPUT", "Native input is no longer available."
        ) from error
    raise NativeSourceIOError(message) from error


def resolve_native_source(path: Path) -> Path:
    if not path.is_absolute():
        raise RuntimeFailure("INVALID_INPUT", f"Source path must be absolute: {path}")
    try:
        return path.resolve(strict=True)
    except RuntimeError as error:
        raise RuntimeFailure(
            "MISSING_OR_CHANGED_INPUT", "Native input is no longer available."
        ) from error
    except OSError as error:
        _raise_native_lookup_error(error, "Could not resolve the native input path.")


def native_source_mode(path: Path) -> int:
    try:
        return path.stat().st_mode
    except OSError as error:
        _raise_native_lookup_error(error, "Could not inspect the native input.")


def inventory_native_source(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
    expected_sha256: str | None = None,
) -> NativeFileInventory | NativeDirectoryInventory:
    """Describe the admitted bytes and members of a regular file or directory."""
    mode = native_source_mode(path)
    try:
        if stat.S_ISREG(mode):
            if max_files is not None and max_files < 1:
                raise RuntimeFailure("LIMIT_EXCEEDED", "Input exceeds max_input_files")
            return _inventory_file(path, max_bytes=max_bytes)
        if not stat.S_ISDIR(mode):
            raise RuntimeFailure("INVALID_INPUT", "Source must be a regular file or directory.")
        members: list[NativeMember] = []
        size = 0
        for item in directory_files(path, max_files=max_files):
            digest, item_size = sha256_file(
                item, max_bytes=None if max_bytes is None else max_bytes - size
            )
            members.append(NativeMember(item.relative_to(path).as_posix(), digest, item_size))
            size += item_size
        digest = bundle_digest(
            ((member.relative_path, member.sha256) for member in members),
            expected=expected_sha256,
        )
        return NativeDirectoryInventory(digest, size, tuple(members))
    except OSError as error:
        raise NativeSourceIOError("Could not hash the native input.") from error


def verify_source_identity(source: NativeSource, *, path: Path | None = None) -> None:
    """Recheck an admitted input within its original byte and member bounds."""
    origin = source.origin if path is None else NativeInputOrigin.REQUEST
    changed = (
        "Preserved native input changed during analysis."
        if origin is NativeInputOrigin.EVIDENCE
        else f"Input changed during analysis: {source.path}"
    )
    try:
        inventory = inventory_native_source(
            source.path if path is None else path,
            max_bytes=source.size_bytes,
            max_files=source.file_count,
            expected_sha256=source.sha256,
        )
    except NativeSourceIOError as error:
        if origin is NativeInputOrigin.EVIDENCE:
            raise RuntimeFailure(origin.unreadable_code.value, error.message) from error
        raise
    except RuntimeFailure as error:
        raise RuntimeFailure(origin.changed_code.value, changed) from error
    except OSError as error:
        raise RuntimeFailure(
            origin.unreadable_code.value, "Could not verify the admitted input."
        ) from error
    if (inventory.sha256, inventory.size_bytes, inventory.directory_members) != (
        source.sha256,
        source.size_bytes,
        source.directory_members,
    ):
        raise RuntimeFailure(origin.changed_code.value, changed)
