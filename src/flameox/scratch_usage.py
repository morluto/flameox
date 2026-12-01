"""Sample regular-file sizes in request-owned directories for resource accounting."""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Generator, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path


def _raise_walk_error(error: OSError) -> None:
    if not isinstance(error, FileNotFoundError):
        raise error


def regular_file_sizes(
    root: Path, *, exclude: tuple[Path, ...] = ()
) -> Generator[tuple[Path, int], None, None]:
    with closing(_regular_files(root, exclude)) as entries:
        for path, metadata in entries:
            yield path, metadata.st_size


def _regular_files(
    root: Path, exclude: tuple[Path, ...]
) -> Generator[tuple[Path, os.stat_result], None, None]:
    if any(root.is_relative_to(other) for other in exclude) or root.is_symlink():
        return
    if os.name == "posix":
        yield from _descriptor_file_sizes(root, exclude)
        return
    for directory, subdirs, files in root.walk(on_error=_raise_walk_error):
        subdirs[:] = [name for name in subdirs if directory / name not in exclude]
        for name in files:
            path = directory / name
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue  # A live workload may remove temporary files during a sample.
            if stat.S_ISREG(metadata.st_mode):
                yield path, metadata


_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW if os.name == "posix" else 0


@dataclass(frozen=True, slots=True)
class _QueuedDirectory:
    path: Path
    identity: os.stat_result
    parent: _QueuedDirectory | None


def _open_matching(directory: _QueuedDirectory, name: str, relative_to: int) -> int | None:
    try:
        descriptor = os.open(name, _DIRECTORY_OPEN_FLAGS, dir_fd=relative_to)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None  # The queued name vanished or became a non-directory or symlink.
        raise
    matches = False
    try:
        matches = os.path.samestat(os.fstat(descriptor), directory.identity)
        return descriptor if matches else None
    finally:
        if not matches:
            os.close(descriptor)


def _reopen_directory(directory: _QueuedDirectory, root_fd: int) -> int | None:
    lineage: list[_QueuedDirectory] = []
    while directory.parent is not None:
        lineage.append(directory)
        directory = directory.parent

    descriptor = os.dup(root_fd)
    keep_open = False
    try:
        for child in reversed(lineage):
            next_fd = _open_matching(child, child.path.name, descriptor)
            if next_fd is None:
                return None
            os.close(descriptor)
            descriptor = next_fd
        keep_open = True
        return descriptor
    finally:
        if not keep_open:
            os.close(descriptor)


def _descriptor_file_sizes(
    root: Path, exclude: tuple[Path, ...]
) -> Iterator[tuple[Path, os.stat_result]]:
    try:
        root_fd = os.open(root, _DIRECTORY_OPEN_FLAGS)
    except FileNotFoundError:
        return
    descriptor: int | None = None
    try:
        current = _QueuedDirectory(root, os.fstat(root_fd), None)
        pending = [current]
        while pending:
            directory = pending.pop()
            parent = directory.parent
            if parent is None:
                descriptor = os.dup(root_fd)
            else:
                # Walk back to the parent of the next pending directory. If
                # a live rename breaks that lineage, retry from the root.
                while (
                    descriptor is not None and current is not parent and current.parent is not None
                ):
                    ancestor = current.parent
                    try:
                        ancestor_fd = _open_matching(ancestor, "..", descriptor)
                    except OSError:
                        ancestor_fd = None
                    os.close(descriptor)
                    descriptor = ancestor_fd
                    current = ancestor
                if current is not parent or descriptor is None:
                    if descriptor is not None:
                        os.close(descriptor)
                        descriptor = None
                    descriptor = _reopen_directory(parent, root_fd)
                    current = parent
                if descriptor is None:
                    continue
                next_fd = _open_matching(directory, directory.path.name, descriptor)
                if next_fd is None:
                    continue
                os.close(descriptor)
                descriptor = next_fd
            current = directory
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    path = directory.path / entry.name
                    try:
                        metadata = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(metadata.st_mode):
                        yield path, metadata
                    elif stat.S_ISDIR(metadata.st_mode) and path not in exclude:
                        pending.append(_QueuedDirectory(path, metadata, directory))
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(root_fd)


class TreeScanFailure(Enum):
    FILE_LIMIT = auto()
    UNAVAILABLE = auto()


def bounded_tree_size(
    root: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
) -> int | TreeScanFailure:
    size = count = 0
    # An atomic publication briefly gives one staged file two names; charge each inode once.
    linked: set[tuple[int, int]] = set()
    try:
        with closing(_regular_files(root, exclude)) as entries:
            for _, metadata in entries:
                if metadata.st_nlink > 1:
                    identity = (metadata.st_dev, metadata.st_ino)
                    if identity in linked:
                        continue
                    linked.add(identity)
                count += 1
                if count > max_files:
                    return TreeScanFailure.FILE_LIMIT
                size += metadata.st_size
    except OSError:
        return TreeScanFailure.UNAVAILABLE
    return size


@dataclass(frozen=True, slots=True)
class ScratchReservation:
    """Capacity committed while a capture is still growing."""

    size_bytes: int
    file_count: int


@dataclass(frozen=True, slots=True)
class ScratchCommitment:
    size_bytes: int
    file_count: int
    writable_root_files: int


def scratch_commitment(
    root: Path,
    reservations: Mapping[Path, ScratchReservation],
    *,
    consuming_root: Path | None = None,
) -> ScratchCommitment:
    """Charge observed files and the unconsumed share of other captures' reservations."""
    remaining = {
        path: reservation
        for path, reservation in reservations.items()
        if consuming_root is None or not consuming_root.is_relative_to(path)
    }
    used_bytes = used_files = writable_root_files = 0
    with closing(regular_file_sizes(root)) as entries:
        for path, size in entries:
            used_bytes += size
            used_files += 1
            if consuming_root is not None and path.is_relative_to(consuming_root):
                writable_root_files += 1
            for owner, reservation in remaining.items():
                if path.is_relative_to(owner):
                    remaining[owner] = ScratchReservation(
                        max(0, reservation.size_bytes - size),
                        max(0, reservation.file_count - 1),
                    )

    return ScratchCommitment(
        used_bytes + sum(reservation.size_bytes for reservation in remaining.values()),
        used_files + sum(reservation.file_count for reservation in remaining.values()),
        writable_root_files,
    )
