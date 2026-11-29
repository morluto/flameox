from __future__ import annotations

import hashlib
import io
from collections.abc import Buffer, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError, ErrorCode


def _input_changed(subject: str) -> DomainError:
    return DomainError(
        ErrorCode.MISSING_OR_CHANGED_INPUT, f"The {subject} changed after admission."
    )


class _VerifyingRawInput(io.RawIOBase):
    def __init__(self, file: io.FileIO, size_bytes: int, sha256: str, subject: str) -> None:
        super().__init__()
        self._file = file
        # None means the admitted bytes and EOF have both been verified.
        self._remaining: int | None = size_bytes
        self._expected_sha256 = sha256
        self._digest = hashlib.sha256()
        self._subject = subject

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer) -> int:
        with memoryview(buffer).cast("B") as view:
            if not view or self._remaining is None:
                return 0
            try:
                if self._remaining == 0:
                    if self._file.read(1) or self._digest.hexdigest() != self._expected_sha256:
                        raise _input_changed(self._subject)
                    self._remaining = None
                    return 0
                destination = view[: self._remaining]
                count = self._file.readinto(destination)
            except OSError as error:
                raise _input_changed(self._subject) from error
            if not count:
                raise _input_changed(self._subject)
            self._digest.update(destination[:count])
            self._remaining -= count
            return count


@contextmanager
def open_verified_file(
    path: Path,
    *,
    root: Path,
    size_bytes: int,
    sha256: str,
    subject: str = "native input",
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
            yield stream
            # A row limit may leave an unparsed tail. Verify its bytes before returning.
            while stream.read(1024 * 1024):
                pass
