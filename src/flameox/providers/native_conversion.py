"""Admitted invocation context for subprocess-backed native decoders."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from flameox.canonical import digest_model
from flameox.executable_models import ResolvedExecutable
from flameox.providers.trace_export import TraceExport
from flameox.runtime_contracts import RequestLimits
from flameox.source_files import NativeSource


@dataclass(frozen=True, slots=True)
class ConversionKey:
    source_sha256: str
    source_is_directory: bool
    working_directory: str
    decoder_identity: str
    timeout_seconds: float
    max_memory_bytes: int
    max_output_bytes: int


@dataclass(frozen=True, slots=True)
class BoundNativeDecoder:
    decoder: TraceExport | Literal["perf"]
    executable: ResolvedExecutable
    source: NativeSource
    search_path: str | None

    @property
    def working_directory(self) -> Path:
        return self.source.path.parent

    @property
    def projection_identity(self) -> str:
        # Encode filesystem bytes so PATH can include non-UTF-8 filenames.
        return digest_model(
            {
                "tool": self.decoder,
                "executable_sha256": self.executable.identity.sha256,
                "invocation_path": os.fsencode(self.executable.invocation_path).hex(),
                "canonical_target": os.fsencode(self.executable.canonical_target).hex(),
                "search_path": (
                    None if self.search_path is None else os.fsencode(self.search_path).hex()
                ),
            },
            projection="flameox.native-decoder-invocation/v1",
        )

    @property
    def environment(self) -> dict[str, str]:
        return {} if self.search_path is None else {"PATH": self.search_path}

    def conversion_key(self, limits: RequestLimits) -> ConversionKey:
        return ConversionKey(
            source_sha256=self.source.sha256,
            source_is_directory=self.source.is_directory,
            working_directory=str(self.working_directory),
            decoder_identity=self.projection_identity,
            timeout_seconds=limits.timeout_seconds,
            max_memory_bytes=limits.max_memory_bytes,
            max_output_bytes=limits.max_output_bytes,
        )
