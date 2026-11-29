from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import BinaryIO

from pydantic import Field

from flameox.models import ContractModel
from flameox.native_input import open_verified_file


class WorkerInputFile(ContractModel):
    path: str = Field(min_length=1, max_length=4096)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(strict=True, ge=0)


def open_verified_worker_input(source: WorkerInputFile) -> AbstractContextManager[BinaryIO]:
    path = Path(source.path)
    return open_verified_file(
        path,
        root=path.parent,
        size_bytes=source.byte_length,
        sha256=source.sha256,
        subject="worker input",
    )
