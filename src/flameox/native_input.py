from __future__ import annotations

import hashlib
import io
from collections.abc import Buffer, Iterator
from contextlib import ExitStack, contextmanager
from enum import Enum, auto
from pathlib import Path
from typing import BinaryIO, Never

from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError, ErrorCode


def _input_changed(subject: str) -> DomainError:
    return DomainError(
        ErrorCode.MISSING_OR_CHANGED_INPUT, f"The {subject} changed after admission."
    )


class _InputState(Enum):
    READING = auto()
    VERIFIED = auto()
    REJECTED = auto()


class _VerifyingRawInput(io.RawIOBase):
    def __init__(self, file: io.FileIO, size_bytes: int, sha256: str, subject: str) -> None:
        super().__init__()
        self._file = file
        self._remaining = size_bytes
        self._expected_sha256 = sha256
        self._digest = hashlib.sha256()
        self._subject = subject
        self._state = _InputState.READING

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer) -> int:
        with memoryview(buffer).cast("B") as view:
            if not view or self._state is _InputState.VERIFIED:
                return 0
            if self._state is _InputState.REJECTED:
                raise _input_changed(self._subject)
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
        raise _input_changed(self._subject) from cause


def _verify_remaining_input(stream: BinaryIO) -> None:
    while stream.read(1024 * 1024):
        pass


@contextmanager
def open_verified_file(
    path: Path,
    *,
    root: Path,
    size_bytes: int,
    sha256: str,
    subject: str = "native input",
    verify_on_error: tuple[type[Exception], ...] = (),
) -> Iterator[BinaryIO]:
    """Allow a successful read only after checking the admitted length and digest."""
    with ExitStack() as opened:
        try:
            descriptor = opened.enter_context(
                BoundedFileSystem((root,)).open_regular(path, max_bytes=size_bytes)
            )
            file = opened.enter_context(io.FileIO(descriptor, "rb", closefd=False))
        except (DomainError, OSError) as error:
            raise _input_changed(subject) from error
        with io.BufferedReader(_VerifyingRawInput(file, size_bytes, sha256, subject)) as stream:
            try:
                yield stream
            except verify_on_error:
                _verify_remaining_input(stream)
                raise
            _verify_remaining_input(stream)
