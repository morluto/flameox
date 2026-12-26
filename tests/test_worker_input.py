from __future__ import annotations

from hashlib import sha256
from io import DEFAULT_BUFFER_SIZE
from pathlib import Path

import pytest

from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.input_file import WorkerInputFile, open_verified_worker_input


@pytest.mark.parametrize("size", [1, DEFAULT_BUFFER_SIZE, DEFAULT_BUFFER_SIZE + 1])
@pytest.mark.parametrize("extra", [b"+", bytes(8)])
def test_retries_cannot_clear_rejection(tmp_path: Path, size: int, extra: bytes) -> None:
    native = b"x" * size
    path = tmp_path / "trace"
    path.write_bytes(native)
    source = WorkerInputFile(
        path=str(path.resolve()), sha256=sha256(native).hexdigest(), byte_length=size
    )
    with pytest.raises(DomainError) as finish, open_verified_worker_input(source) as stream:
        assert stream.read(size) == native
        with path.open("ab") as writer:
            writer.write(extra)
        for _ in range(len(extra) + 1):
            with pytest.raises(DomainError) as attempt:
                stream.read(1)
            assert attempt.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
    assert finish.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
    assert path.read_bytes() == native + extra
