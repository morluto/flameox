from __future__ import annotations

import errno
import io
import json
import os
import secrets
import stat
import tempfile
from collections.abc import Buffer, Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, BinaryIO

from flameox.filesystem import owned_binary_stream, owned_descriptor

__all__ = [
    "AtomicWriter",
    "PublicationBusy",
    "PublicationDirectory",
    "PublicationDirectoryChanged",
    "PublicationLimitExceeded",
    "PublicationStagingChanged",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_stream",
    "atomic_write_text",
    "fsync_directory",
    "lock_publication_directory",
    "open_windows_publication_lock",
    "publication_lock_path",
    "windows_publication_lock_unavailable",
]


class PublicationBusy(OSError):
    """Another cooperating writer holds the directory's publication lock."""


class PublicationDirectoryChanged(OSError):
    """The destination path no longer names the admitted directory."""


class PublicationStagingChanged(OSError):
    """The staged publication file disappeared or no longer holds the intended data."""


class PublicationLimitExceeded(OSError):
    """A write would exceed the admitted length of a publication."""


@dataclass(frozen=True)
class PublicationDirectory:
    path: Path
    metadata: os.stat_result
    descriptor: int | None = None
    follow_symlinks: bool = False

    def require_current(self) -> None:
        try:
            current = self.path.stat(follow_symlinks=self.follow_symlinks)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise PublicationDirectoryChanged(self.path) from error
        if not os.path.samestat(current, self.metadata):
            raise PublicationDirectoryChanged(self.path)


_PUBLICATION_LOCK_NAME = ".flameox-publication.lock"
_WINDOWS_ERROR_SHARING_VIOLATION = 32
_WINDOWS_GENERIC_READ_WRITE = 0xC0000000
_WINDOWS_OPEN_ALWAYS = 4
_WINDOWS_FILE_ATTRIBUTE_NORMAL = 0x80


def publication_lock_path(directory: Path) -> Path:
    """Return the Windows publication lock file path inside ``directory``."""
    return directory / _PUBLICATION_LOCK_NAME


def windows_publication_lock_unavailable(last_error: int) -> bool:
    """True when exclusive CreateFile access is already held."""
    return last_error == _WINDOWS_ERROR_SHARING_VIOLATION


@contextmanager
def lock_publication_directory(directory: Path) -> Iterator[PublicationDirectory]:
    """Serialize publication on this host.

    POSIX locks the directory itself. Windows opens an exclusive lock file inside
    the directory so another local user cannot reserve the lock without write
    access to that directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        with _windows_publication_lock(directory):
            publication = PublicationDirectory(directory, directory.stat())
            publication.require_current()
            yield publication
        return

    import fcntl

    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PublicationBusy from error
        publication = PublicationDirectory(directory, os.fstat(descriptor), descriptor)
        publication.require_current()
        yield publication
    finally:
        os.close(descriptor)


def open_windows_publication_lock(
    directory: Path,
    *,
    create_file: Callable[..., object],
    get_last_error: Callable[[], int],
    invalid_handle: object,
) -> object:
    """Open an exclusive lock file inside ``directory`` using Windows CreateFile."""
    handle = create_file(
        str(publication_lock_path(directory)),
        _WINDOWS_GENERIC_READ_WRITE,
        0,
        None,
        _WINDOWS_OPEN_ALWAYS,
        _WINDOWS_FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == invalid_handle:
        last_error = get_last_error()
        if windows_publication_lock_unavailable(last_error):
            raise PublicationBusy
        raise OSError(last_error, "Could not lock the publication directory")
    return handle


@contextmanager
def _windows_publication_lock(directory: Path) -> Iterator[None]:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    create, close = kernel.CreateFileW, kernel.CloseHandle
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = open_windows_publication_lock(
        directory,
        create_file=create,
        get_last_error=ctypes.get_last_error,  # type: ignore[attr-defined]
        invalid_handle=wintypes.HANDLE(-1).value,
    )
    try:
        yield
    finally:
        close(handle)


def fsync_directory(path: Path, *, missing_ok: bool = True) -> None:
    """Best-effort fsync of a directory entry for crash durability.

    On POSIX this opens the directory read-only and fsyncs it. On platforms
    without ``O_DIRECTORY`` (e.g. Windows) directory fsync is not available
    and the call is a no-op; the file contents themselves are still fsynced
    by the caller. Pass missing_ok=False when a missing directory invalidates
    publication. Permission and I/O errors propagate in both modes.
    """
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    else:
        return
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        if missing_ok:
            return
        raise
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class AtomicWriter(io.BufferedIOBase):
    """Record the exact bytes written to a stage without keeping them in memory."""

    def __init__(self, stream: BinaryIO, maximum_bytes: int | None) -> None:
        super().__init__()
        self._stream = stream
        self._digest = sha256()
        self._byte_length = 0
        self._maximum_bytes = maximum_bytes

    @property
    def byte_length(self) -> int:
        return self._byte_length

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()

    @property
    def closed(self) -> bool:
        return super().closed or self._stream.closed

    def writable(self) -> bool:
        return not self.closed

    def tell(self) -> int:
        return self._byte_length

    def write(self, data: Buffer) -> int:
        if self.closed:
            raise ValueError("Cannot write to a closed publication stage")
        chunk = memoryview(data)
        total = self._byte_length + chunk.nbytes
        if self._maximum_bytes is not None and total > self._maximum_bytes:
            raise PublicationLimitExceeded("The staged payload exceeds its byte budget")
        if self._stream.write(chunk) != chunk.nbytes:
            raise OSError("Could not write the complete staged payload")
        self._digest.update(chunk)
        self._byte_length = total
        return chunk.nbytes


@contextmanager
def atomic_write_stream(
    path: Path,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    create_parent: bool = True,
    maximum_bytes: int | None = None,
    before_publish: Callable[[], None] | None = None,
    publication: PublicationDirectory | None = None,
    staging_parent: Path | None = None,
) -> Iterator[AtomicWriter]:
    """Publish the written stream after a normal exit and bounded readback.

    A before_publish guard validates external state and may run more than once.
    Recheck both stage bytes and external state after the first guard returns.
    An explicit staging parent must already exist on the destination filesystem.
    """
    with (
        _admit_publication_directory(path.parent, publication, create_parent) as owner,
        (
            nullcontext(owner)
            if staging_parent is None
            else _admit_publication_directory(staging_parent, None, False)
        ) as staging,
        _staging_location(staging.path / path.name, staging.descriptor) as (
            temporary_path,
            stage_fd,
        ),
    ):
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        descriptor = os.open(temporary_path, flags, 0o600, dir_fd=stage_fd)
        stage = None
        try:
            with owned_descriptor(descriptor):
                stage = _PublicationStage(temporary_path, stage_fd, os.fstat(descriptor))
                if os.name != "nt":
                    os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "wb", closefd=False) as stream:
                    writer = AtomicWriter(stream, maximum_bytes)
                    yield writer
                    stream.flush()
                    os.fsync(descriptor)
            owner.require_current()
            verified = stage.verify(writer, mode)
            if before_publish is not None:
                before_publish()
                owner.require_current()
                # Metadata alone can miss a rewrite when filesystem timestamps are coarse.
                verified = stage.verify(writer, mode)
                before_publish()
            if staging is not owner:
                staging.require_current()
            owner.require_current()
            stage.require_unchanged(verified)
            _publish_staged_file(stage, path, owner.descriptor, replace_existing=replace_existing)
        except BaseException:
            with suppress(OSError):
                if stage is None:
                    # The failed descriptor belongs to the private staging namespace.
                    os.unlink(temporary_path, dir_fd=stage_fd)
                else:
                    stage.discard()
            raise
        stage.discard()


@contextmanager
def _admit_publication_directory(
    parent: Path, publication: PublicationDirectory | None, create_parent: bool
) -> Iterator[PublicationDirectory]:
    if publication is not None:
        if publication.path != parent:
            raise ValueError("The publication directory must be the destination's parent")
        publication.require_current()
        yield publication
        if publication.descriptor is None:
            fsync_directory(parent)
        else:
            os.fsync(publication.descriptor)
        return

    if create_parent:
        parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        yield PublicationDirectory(parent, parent.stat(), follow_symlinks=True)
        return

    descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    with owned_descriptor(descriptor):
        owner = PublicationDirectory(parent, os.fstat(descriptor), descriptor, follow_symlinks=True)
        owner.require_current()
        yield owner
        os.fsync(descriptor)


@dataclass(frozen=True, slots=True)
class _PublicationStage:
    name: str
    directory_fd: int | None
    identity: os.stat_result

    def _stat(self) -> os.stat_result:
        return os.stat(self.name, dir_fd=self.directory_fd, follow_symlinks=False)

    def _require_identity(self, metadata: os.stat_result) -> None:
        if not stat.S_ISREG(metadata.st_mode) or not os.path.samestat(metadata, self.identity):
            raise PublicationStagingChanged("The staged publication file was replaced")

    def verify(self, intended: AtomicWriter, mode: int) -> os.stat_result:
        flags = (
            (os.O_RDONLY if os.name == "nt" else os.O_RDWR)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            self._require_identity(self._stat())
            descriptor = os.open(self.name, flags, dir_fd=self.directory_fd)
            with owned_binary_stream(descriptor, "rb") as stream:
                opened = os.fstat(descriptor)
                self._require_identity(opened)
                if opened.st_size != intended.byte_length:
                    raise PublicationStagingChanged("The staged publication file changed size")
                digest = sha256()
                remaining = intended.byte_length
                while remaining and (chunk := stream.read(min(1024 * 1024, remaining))):
                    digest.update(chunk)
                    remaining -= len(chunk)
                if remaining or stream.read(1) or digest.hexdigest() != intended.sha256:
                    raise PublicationStagingChanged("The staged publication bytes changed")
                current = os.fstat(descriptor)
                if (current.st_mtime_ns, current.st_ctime_ns) != (
                    opened.st_mtime_ns,
                    opened.st_ctime_ns,
                ):
                    raise PublicationStagingChanged(
                        "The staged publication changed during verification"
                    )
                if os.name != "nt" and stat.S_IMODE(opened.st_mode) != mode:
                    os.fchmod(descriptor, mode)
                    os.fsync(descriptor)
            named = self._stat()
            self._require_identity(named)
            if (named.st_size, named.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
                raise PublicationStagingChanged("The staged publication changed before publication")
            if os.name == "nt":
                os.chmod(self.name, mode)
                named = self._stat()
                self._require_identity(named)
                if (named.st_size, named.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
                    raise PublicationStagingChanged(
                        "The staged publication changed before publishing"
                    )
            return named
        except FileNotFoundError as error:
            raise PublicationStagingChanged("The staged publication file disappeared") from error

    def require_unchanged(self, verified: os.stat_result) -> None:
        try:
            current = self._stat()
        except FileNotFoundError as error:
            raise PublicationStagingChanged("The staged publication file disappeared") from error
        self._require_identity(current)
        if (current.st_size, current.st_mtime_ns, current.st_ctime_ns, current.st_mode) != (
            verified.st_size,
            verified.st_mtime_ns,
            verified.st_ctime_ns,
            verified.st_mode,
        ):
            raise PublicationStagingChanged("The verified stage changed before publication")

    def discard(self) -> None:
        with suppress(FileNotFoundError):
            if os.path.samestat(self._stat(), self.identity):
                os.unlink(self.name, dir_fd=self.directory_fd)


def _create_staging_directory(path: Path, directory_fd: int | None) -> str:
    destination_name = path.name.casefold()
    for _ in range(tempfile.TMP_MAX):
        # A stage uses 13 ASCII bytes even when the destination uses the full name limit.
        name = f".{secrets.token_hex(4)}.tmp"
        if name == destination_name:
            continue
        location = str(path.parent / name) if directory_fd is None else name
        try:
            os.mkdir(location, 0o700, dir_fd=directory_fd)
        except FileExistsError:
            continue
        return location
    raise FileExistsError("Could not allocate a private staging directory")


def _discard_staging_directory(
    name: str, directory_fd: int | None, identity: os.stat_result
) -> None:
    try:
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if os.path.samestat(current, identity):
            os.rmdir(name, dir_fd=directory_fd)
    except OSError as error:
        if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
            raise


@contextmanager
def _staging_location(path: Path, directory_fd: int | None) -> Iterator[tuple[str, int | None]]:
    name = _create_staging_directory(path, directory_fd)
    identity = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    try:
        if os.name == "nt":
            yield str(Path(name) / "payload"), None
        else:
            descriptor = os.open(
                name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory_fd
            )
            with owned_descriptor(descriptor):
                if not os.path.samestat(os.fstat(descriptor), identity):
                    raise PublicationStagingChanged("The private staging directory changed")
                # Tighten the checked directory itself; a path-based chmod would follow a
                # symlink swapped in after the identity read.
                if stat.S_IMODE(identity.st_mode) != 0o700:
                    os.fchmod(descriptor, 0o700)
                yield "payload", descriptor
    except BaseException:
        with suppress(OSError):
            _discard_staging_directory(name, directory_fd, identity)
        raise
    _discard_staging_directory(name, directory_fd, identity)


def _publish_staged_file(
    stage: _PublicationStage, path: Path, directory_fd: int | None, *, replace_existing: bool
) -> None:
    target = path if directory_fd is None else path.name
    if replace_existing:
        os.replace(stage.name, target, src_dir_fd=stage.directory_fd, dst_dir_fd=directory_fd)
    elif os.name == "nt":
        os.rename(stage.name, path)
    else:
        os.link(stage.name, target, src_dir_fd=stage.directory_fd, dst_dir_fd=directory_fd)


def atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    create_parent: bool = True,
    before_publish: Callable[[], None] | None = None,
    publication: PublicationDirectory | None = None,
    staging_parent: Path | None = None,
) -> None:
    with atomic_write_stream(
        path,
        mode=mode,
        replace_existing=replace_existing,
        create_parent=create_parent,
        before_publish=before_publish,
        publication=publication,
        staging_parent=staging_parent,
    ) as writer:
        writer.write(payload)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    before_publish: Callable[[], None] | None = None,
    publication: PublicationDirectory | None = None,
) -> None:
    atomic_write_bytes(
        path,
        text.encode(),
        mode=mode,
        replace_existing=replace_existing,
        before_publish=before_publish,
        publication=publication,
    )


def atomic_write_json(
    path: Path,
    value: Any,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    before_publish: Callable[[], None] | None = None,
    publication: PublicationDirectory | None = None,
) -> None:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    atomic_write_text(
        path,
        f"{payload}\n",
        mode=mode,
        replace_existing=replace_existing,
        before_publish=before_publish,
        publication=publication,
    )
