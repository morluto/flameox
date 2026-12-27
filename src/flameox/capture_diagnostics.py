"""Recognize specific collector messages without exposing console text."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from flameox.evidence_models import capture_role_prefix
from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError

PERF_DENIAL = "PERF_EVENT_ACCESS_DENIED"
COUNTER_PERMISSION = "ERR_NVGPUCTRPERM"
GUIDANCE = {
    COUNTER_PERMISSION: (
        "Nsight Compute reported ERR_NVGPUCTRPERM. Check access to GPU performance counters "
        "on the target device before capturing again."
    ),
    PERF_DENIAL: (
        "perf reported denied access to sampling events. Check kernel.perf_event_paranoid "
        "and CAP_PERFMON with the host administrator before retrying."
    ),
}


def perf_event_denied(line: bytes) -> bool:
    line = line.rstrip(b"\r\n")
    return line == b"Access to performance monitoring and observability operations is limited." or (
        line.startswith(b"No permission to enable ") and line.endswith(b" event.")
    )


def collector_denial(
    provider: str,
    executions: Iterable[tuple[int | None, Mapping[str, str] | None]],
    files: Mapping[str, Path],
    root: Path,
) -> str | None:
    """Match failed collector output only, excluding semantic oracle output."""
    keys: tuple[str, ...]
    if provider == "perf":
        code, keys = PERF_DENIAL, ("stderr",)
        matches = perf_event_denied
    elif provider == "nsight-compute":
        code, keys = COUNTER_PERMISSION, ("stdout", "stderr")

        def matches(line: bytes) -> bool:
            return line.startswith(b"==ERROR== ERR_NVGPUCTRPERM - ")
    else:
        return None
    for number, (returncode, console) in enumerate(executions, 1):
        if not returncode:
            continue
        for key in keys:
            if console is not None:
                if any(matches(line.encode()) for line in console[key].splitlines()):
                    return code
            elif path := files.get(capture_role_prefix(number) + key):
                # A full console file may contain very long lines. Keep only a bounded
                # fragment and never treat the middle of a line as a new diagnostic.
                try:
                    with (
                        BoundedFileSystem((root,)).open_regular(path) as fd,
                        os.fdopen(fd, "rb", closefd=False) as stream,
                    ):
                        remaining = os.fstat(fd).st_size
                        at_start = True
                        while remaining and (part := stream.readline(min(8192, remaining))):
                            if at_start and matches(part):
                                return code
                            remaining -= len(part)
                            at_start = part.endswith(b"\n")
                except (OSError, DomainError):
                    # Never replace the original capture failure with a diagnostic failure.
                    continue
    return None
