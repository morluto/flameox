"""Sample regular-file sizes in request-owned directories for resource accounting."""

from __future__ import annotations

import os
import stat
from collections.abc import Generator, Iterator
from contextlib import closing
from enum import Enum, auto
from pathlib import Path
from typing import cast


def _raise_walk_error(error: OSError) -> None:
    if not isinstance(error, FileNotFoundError):
        raise error


def regular_file_sizes(
    root: Path, *, exclude: tuple[Path, ...] = ()
) -> Generator[tuple[Path, int], None, None]:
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
                yield path, metadata.st_size


def _descriptor_file_sizes(root: Path, exclude: tuple[Path, ...]) -> Iterator[tuple[Path, int]]:
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return
    try:
        # fwalk yields from a descriptor-owning generator. Close it even when
        # the consumer stops at the first file beyond its scan limit.
        walk = cast(
            Generator[tuple[str, list[str], list[str], int], None, None],
            os.fwalk(".", dir_fd=root_fd, onerror=_raise_walk_error, follow_symlinks=False),
        )
        with closing(walk) as tree:
            for name, subdirs, files, descriptor in tree:
                directory = root / name
                subdirs[:] = [name for name in subdirs if directory / name not in exclude]
                for entry in files:
                    try:
                        metadata = os.stat(entry, dir_fd=descriptor, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(metadata.st_mode):
                        yield directory / entry, metadata.st_size
    finally:
        os.close(root_fd)


class TreeScanFailure(Enum):
    FILE_LIMIT = auto()
    UNAVAILABLE = auto()


def bounded_tree_size(
    root: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
) -> int | TreeScanFailure:
    size = 0
    try:
        with closing(regular_file_sizes(root, exclude=exclude)) as entries:
            for count, (_, length) in enumerate(entries, 1):
                if count > max_files:
                    return TreeScanFailure.FILE_LIMIT
                size += length
    except OSError:
        return TreeScanFailure.UNAVAILABLE
    return size
