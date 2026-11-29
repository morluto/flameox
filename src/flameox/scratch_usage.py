"""Sample regular-file sizes in request-owned directories for resource accounting."""

from __future__ import annotations

import stat
from collections.abc import Iterator
from enum import Enum, auto
from pathlib import Path


def _raise_walk_error(error: OSError) -> None:
    if not isinstance(error, FileNotFoundError):
        raise error


def regular_file_sizes(root: Path, *, exclude: tuple[Path, ...] = ()) -> Iterator[tuple[Path, int]]:
    if any(root.is_relative_to(other) for other in exclude) or root.is_symlink():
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


class TreeScanFailure(Enum):
    FILE_LIMIT = auto()
    UNAVAILABLE = auto()


def bounded_tree_size(
    root: Path, *, max_files: int, exclude: tuple[Path, ...] = ()
) -> int | TreeScanFailure:
    size = 0
    try:
        for count, (_, length) in enumerate(regular_file_sizes(root, exclude=exclude), 1):
            if count > max_files:
                return TreeScanFailure.FILE_LIMIT
            size += length
    except OSError:
        return TreeScanFailure.UNAVAILABLE
    return size
