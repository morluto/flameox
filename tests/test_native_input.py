from __future__ import annotations

import errno
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox import native_input
from flameox.runtime_errors import DomainError, ErrorCode


@pytest.mark.parametrize("phase", ["payload", "eof"])
@settings(max_examples=5, deadline=None)
@given(payload=st.binary(min_size=1, max_size=128))
def test_verified_read_stays_failed_after_a_native_io_error(phase: str, payload: bytes) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        path = root / "native"
        path.write_bytes(payload)
        attempted = 0

        class InterruptedFile(io.FileIO):
            def readinto(self, buffer: Any, /) -> int | None:
                if phase == "payload":
                    self.fail_once()
                return super().readinto(buffer)

            def read(self, size: int | None = -1, /) -> bytes:
                if phase == "eof":
                    self.fail_once()
                result = super().read(size)
                assert result is not None
                return result

            def fail_once(self) -> None:
                nonlocal attempted
                attempted += 1
                if attempted == 1:
                    raise OSError(errno.EIO, "interrupted native read")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(io, "FileIO", InterruptedFile)
            with (
                pytest.raises(DomainError) as exit_error,
                native_input.open_verified_file(
                    path,
                    root=root,
                    size_bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                ) as stream,
            ):
                for _ in range(2):
                    with pytest.raises(DomainError) as read_error:
                        stream.read()
                    assert read_error.value.code is ErrorCode.IO_FAILURE
            assert exit_error.value.code is ErrorCode.IO_FAILURE
        assert attempted == 1
