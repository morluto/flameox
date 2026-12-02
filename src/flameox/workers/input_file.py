from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Self

from pydantic import Field

from flameox.models import ContractModel
from flameox.native_input import NativeInputOrigin, open_verified_file

if TYPE_CHECKING:
    from flameox.source_files import NativeSource


class WorkerInputFile(ContractModel):
    path: str = Field(min_length=1, max_length=4096)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(strict=True, ge=0)
    origin: NativeInputOrigin = NativeInputOrigin.REQUEST

    @classmethod
    def from_native_source(cls, source: NativeSource) -> Self:
        return cls(
            path=str(source.path),
            sha256=source.sha256,
            byte_length=source.size_bytes,
            origin=source.origin,
        )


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
        origin=source.origin,
        verify_on_error=verify_on_error,
    ) as stream:
        yield stream
