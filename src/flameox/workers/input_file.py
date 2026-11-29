from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from pydantic import Field

from flameox.models import ContractModel
from flameox.native_input import open_verified_file


class WorkerInputFile(ContractModel):
    path: str = Field(min_length=1, max_length=4096)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(strict=True, ge=0)


@contextmanager
def open_verified_worker_input(
    source: WorkerInputFile, *, verify_on_error: tuple[type[Exception], ...] = ()
) -> Iterator[BinaryIO]:
    """Verify unread bytes at normal exit or before reporting a selected decoder error."""
    path = Path(source.path)
    with open_verified_file(
        path,
        root=path.parent,
        size_bytes=source.byte_length,
        sha256=source.sha256,
        subject="worker input",
        verify_on_error=verify_on_error,
    ) as stream:
        yield stream
