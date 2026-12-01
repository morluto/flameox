from __future__ import annotations

import json
import os
import secrets
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flameox.filesystem import owned_binary_stream

__all__ = [
    "PublicationBusy",
    "PublicationDirectory",
    "PublicationDirectoryChanged",
    "atomic_write_bytes",
    "atomic_write_json",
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
    """The destination path no longer names the locked directory."""


@dataclass(frozen=True)
class PublicationDirectory:
    path: Path
    metadata: os.stat_result
    descriptor: int | None = None

    def require_current(self) -> None:
        try:
            current = self.path.lstat()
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


def atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    before_publish: Callable[[], None] | None = None,
    publication: PublicationDirectory | None = None,
) -> None:
    if publication is None:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif publication.path != path.parent:
        raise ValueError("The publication directory must be the destination's parent")
    directory_fd = publication.descriptor if publication is not None else None
    descriptor, temporary_path = _open_staged_file(path, directory_fd)
    try:
        with owned_binary_stream(descriptor, "wb") as stream:
            if directory_fd is None:
                os.chmod(temporary_path, mode)
            else:
                os.fchmod(stream.fileno(), mode)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if publication is not None:
            publication.require_current()
        if before_publish is not None:
            before_publish()
        if publication is not None:
            publication.require_current()
        _publish_staged_file(temporary_path, path, directory_fd, replace_existing=replace_existing)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary_path, dir_fd=directory_fd)


def _open_staged_file(path: Path, directory_fd: int | None) -> tuple[int, str]:
    prefix = f".{path.name}."
    if directory_fd is None:
        return tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    for _ in range(tempfile.TMP_MAX):
        name = f"{prefix}{secrets.token_hex(8)}.tmp"
        try:
            return os.open(name, flags, 0o600, dir_fd=directory_fd), name
        except FileExistsError:
            continue
    raise FileExistsError("Could not allocate a temporary sibling for publication")


def _publish_staged_file(
    temporary_path: str, path: Path, directory_fd: int | None, *, replace_existing: bool
) -> None:
    target = path if directory_fd is None else path.name
    if replace_existing:
        os.replace(temporary_path, target, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    elif os.name == "nt":
        os.rename(temporary_path, path)
    else:
        os.link(temporary_path, target, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.unlink(temporary_path, dir_fd=directory_fd)
    if directory_fd is None:
        fsync_directory(path.parent)
    else:
        os.fsync(directory_fd)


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


def atomic_write_json(path: Path, value: Any, *, mode: int = 0o600) -> None:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    atomic_write_text(path, f"{payload}\n", mode=mode)
