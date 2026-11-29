from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

__all__ = [
    "PublicationBusy",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "fsync_directory",
    "lock_publication_directory",
]


class PublicationBusy(OSError):
    """Another cooperating writer holds the directory's publication lock."""


@contextmanager
def lock_publication_directory(directory: Path) -> Iterator[None]:
    """Serialize publication on this host without creating a lock file."""
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        with _windows_publication_lock(directory):
            yield
        return

    import fcntl

    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PublicationBusy from error
        yield
    finally:
        os.close(descriptor)


@contextmanager
def _windows_publication_lock(directory: Path) -> Iterator[None]:
    import ctypes
    from ctypes import wintypes

    metadata = directory.stat()
    name = f"Global\\Flameox.ClientPublication.{metadata.st_dev:x}.{metadata.st_ino:x}"
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    create, wait = kernel.CreateMutexW, kernel.WaitForSingleObject
    release, close = kernel.ReleaseMutex, kernel.CloseHandle
    create.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    wait.restype = wintypes.DWORD
    release.argtypes = close.argtypes = [wintypes.HANDLE]
    release.restype = close.restype = wintypes.BOOL
    handle = create(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
    try:
        result = wait(handle, 0)
        if result == 0x102:  # WAIT_TIMEOUT
            raise PublicationBusy
        if result not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
            raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
        try:
            yield
        finally:
            if not release(handle):
                raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            os.chmod(temporary_path, mode)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if before_publish is not None:
            before_publish()
        if replace_existing:
            os.replace(temporary_path, path)
        elif os.name == "nt":
            os.rename(temporary_path, path)
        else:
            os.link(temporary_path, path)
            temporary_path.unlink()
        fsync_directory(path.parent)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    mode: int = 0o600,
    replace_existing: bool = True,
    before_publish: Callable[[], None] | None = None,
) -> None:
    atomic_write_bytes(
        path,
        text.encode(),
        mode=mode,
        replace_existing=replace_existing,
        before_publish=before_publish,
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
