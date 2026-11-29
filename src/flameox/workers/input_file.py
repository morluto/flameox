from __future__ import annotations

import hashlib
import io
from collections.abc import Buffer, Iterator
from contextlib import ExitStack, contextmanager
from enum import Enum, auto
from pathlib import Path
from typing import BinaryIO, Never

from pydantic import Field

from flameox.filesystem import BoundedFileSystem
from flameox.models import ContractModel
from flameox.runtime_errors import DomainError, ErrorCode


class WorkerInputFile(ContractModel):
    path: str = Field(min_length=1, max_length=4096)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(strict=True, ge=0)


def _input_changed() -> DomainError:
    return DomainError(
        ErrorCode.MISSING_OR_CHANGED_INPUT, "The worker input changed after admission."
    )


class _InputState(Enum):
    READING = auto()
    VERIFIED = auto()
    REJECTED = auto()


class _VerifyingRawInput(io.RawIOBase):
    def __init__(self, file: io.FileIO, source: WorkerInputFile) -> None:
        super().__init__()
        self._file = file
        self._remaining = source.byte_length
        self._expected_sha256 = source.sha256
        self._digest = hashlib.sha256()
        self._state = _InputState.READING

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer) -> int:
        with memoryview(buffer).cast("B") as view:
            if not view or self._state is _InputState.VERIFIED:
                return 0
            if self._state is _InputState.REJECTED:
                raise _input_changed()
            try:
                if self._remaining == 0:
                    if self._file.read(1) or self._digest.hexdigest() != self._expected_sha256:
                        self._reject()
                    self._state = _InputState.VERIFIED
                    return 0
                destination = view[: self._remaining]
                count = self._file.readinto(destination)
            except OSError as error:
                self._reject(error)
            if not count:
                self._reject()
            self._digest.update(destination[:count])
            self._remaining -= count
            return count

    def _reject(self, cause: OSError | None = None) -> Never:
        self._state = _InputState.REJECTED
        raise _input_changed() from cause


def _verify_remaining_input(stream: BinaryIO) -> None:
    while stream.read(1024 * 1024):
        pass


@contextmanager
def open_verified_worker_input(
    source: WorkerInputFile, *, verify_on_error: tuple[type[Exception], ...] = ()
) -> Iterator[BinaryIO]:
    """Verify unread bytes at normal exit or before reporting a selected decoder error."""
    path = Path(source.path)
    with ExitStack() as opened:
        try:
            descriptor = opened.enter_context(
                BoundedFileSystem((path.parent,)).open_regular(path, max_bytes=source.byte_length)
            )
            file = opened.enter_context(io.FileIO(descriptor, "rb", closefd=False))
        except (DomainError, OSError) as error:
            raise _input_changed() from error
        with io.BufferedReader(_VerifyingRawInput(file, source)) as stream:
            try:
                yield stream
            except verify_on_error:
                _verify_remaining_input(stream)
                raise
            _verify_remaining_input(stream)
