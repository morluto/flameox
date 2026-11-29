from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.input_file import WorkerInputFile, open_verified_worker_input


@given(native=st.binary(min_size=1, max_size=512), extra=st.binary(min_size=1, max_size=8))
@example(native=b"admitted", extra=b"+")
def test_worker_input_rejection_survives_consumer_read_retries(native: bytes, extra: bytes) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trace"
        path.write_bytes(native)
        source = WorkerInputFile(
            path=str(path.resolve()), sha256=sha256(native).hexdigest(), byte_length=len(native)
        )
        with pytest.raises(DomainError) as finish, open_verified_worker_input(source) as stream:
            assert stream.read(len(native)) == native
            with path.open("ab") as writer:
                writer.write(extra)
            for _ in range(len(extra) + 1):
                with pytest.raises(DomainError) as attempt:
                    stream.read(1)
                assert attempt.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
        assert finish.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
        assert path.read_bytes() == native + extra
