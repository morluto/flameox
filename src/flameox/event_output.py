"""Append one native event to a regular file with only standard-library dependencies."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path


def append_event(destination: Path, encoded: bytes, *, creation_mode: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_APPEND
    for flag in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, flag, 0)
    try:
        previous = destination.lstat()
    except FileNotFoundError:
        # Multiple workload processes can legitimately create the stream at once.
        previous = None
        flags |= os.O_CREAT
    if previous is not None and not stat.S_ISREG(previous.st_mode):
        raise OSError(errno.EINVAL, "Flameox event output requires a regular file")

    descriptor = os.open(destination, flags, creation_mode)
    try:
        opened = os.fstat(descriptor)
        current = destination.lstat()
        if (
            not stat.S_ISREG(opened.st_mode)
            or not stat.S_ISREG(current.st_mode)
            or not os.path.samestat(opened, current)
            or (previous is not None and not os.path.samestat(previous, opened))
        ):
            raise OSError(errno.EAGAIN, "Flameox event output changed during open")
        # Keep each event in one append. Retrying a short write could insert bytes from
        # another producer in the middle of the event.
        if os.write(descriptor, encoded) != len(encoded):
            raise OSError(errno.EIO, "Flameox event was only partially written")
    finally:
        os.close(descriptor)
