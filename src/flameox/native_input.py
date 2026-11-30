from __future__ import annotations

import errno
import hashlib
import io
from collections.abc import Buffer, Iterator
from contextlib import ExitStack, contextmanager
from enum import Enum, auto
from pathlib import Path
from typing import BinaryIO, Never

from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError, ErrorCode

_MISSING_OR_CHANGED_ERRNOS = {errno.ENOENT, errno.ENOTDIR, errno.EISDIR}


def _input_changed(subject: str) -> DomainError:
    return DomainError(
        ErrorCode.MISSING_OR_CHANGED_INPUT, f"The {subject} changed after admission."
    )


def _input_unreadable(subject: str) -> DomainError:
    return DomainError(ErrorCode.IO_FAILURE, f"Could not read the admitted {subject}.")


def _is_missing_or_changed_io(error: OSError) -> bool:
    """Return True when the path disappeared or changed type after admission."""
    if isinstance(error, (FileNotFoundError, NotADirectoryError, IsADirectoryError)):
        return True
    return error.errno in _MISSING_OR_CHANGED_ERRNOS


class _InputState(Enum):
    READING = auto()
    VERIFIED = auto()
    REJECTED = auto()
    UNREADABLE = auto()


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
            if self._state is _InputState.UNREADABLE:
                raise _input_unreadable(self._subject)
            try:
                if self._remaining == 0:
                    if self._file.read(1) or self._digest.hexdigest() != self._expected_sha256:
                        self._reject()
                    self._state = _InputState.VERIFIED
                    return 0
                destination = view[: self._remaining]
                count = self._file.readinto(destination)
            except OSError as error:
                if _is_missing_or_changed_io(error):
                    self._reject(error)
                self._state = _InputState.UNREADABLE
                raise _input_unreadable(self._subject) from error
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
        except DomainError as error:
            raise _input_changed(subject) from error
        except OSError as error:
            if _is_missing_or_changed_io(error):
                raise _input_changed(subject) from error
            raise _input_unreadable(subject) from error
        with io.BufferedReader(_VerifyingRawInput(file, size_bytes, sha256, subject)) as stream:
            try:
                yield stream
            except verify_on_error:
                _verify_remaining_input(stream)
                raise
            _verify_remaining_input(stream)
