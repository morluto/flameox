"""Small typed facts shared by Nsight Compute extraction and analysis."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from flameox.evidence_models import capture_role_prefix
from flameox.filesystem import BoundedFileSystem
from flameox.models import ContractModel
from flameox.runtime_errors import DomainError

COUNTER_PERMISSION = "ERR_NVGPUCTRPERM"
COUNTER_GUIDANCE = (
    "Nsight Compute reported ERR_NVGPUCTRPERM. Check access to GPU performance counters "
    "on the target device before capturing again."
)


def reports_counter_denial(
    executions: Iterable[tuple[int | None, Mapping[str, str] | None]],
    files: Mapping[str, Path],
    root: Path,
) -> bool:
    """Match only the collector error prefix in failed executions, excluding oracle output."""
    marker = f"==ERROR== {COUNTER_PERMISSION} - "
    for number, (returncode, console) in enumerate(executions, 1):
        if not returncode:
            continue
        for key in ("stdout", "stderr"):
            if console is not None:
                if any(line.startswith(marker) for line in console[key].splitlines()):
                    return True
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
                            if at_start and part.startswith(marker.encode()):
                                return True
                            remaining -= len(part)
                            at_start = part.endswith(b"\n")
                except (OSError, DomainError):
                    # Never replace the original capture failure with a diagnostic failure.
                    continue
    return False


class NsightComputeReportLocation(ContractModel):
    """One provider-report location, relative to its immutable report artifact."""

    range_index: Annotated[int, Field(ge=0)]
    action_index: Annotated[int, Field(ge=0)]
    action_name: str = Field(min_length=1, max_length=500)


class NsightComputeRuleMessage(ContractModel):
    title: str | None = Field(default=None, max_length=2_000)
    message: str = Field(min_length=1, max_length=8_000)
    provider_type: str | None = Field(default=None, max_length=100)


type NsightComputeSpeedupMeaning = Literal[
    "global_runtime_reduction",
    "local_hardware_efficiency_increase",
    "unknown",
]


class NsightComputeSpeedupEstimation(ContractModel):
    """A provider-reported guided-analysis estimate with its documented meaning."""

    estimated_speedup: Annotated[float, Field(ge=0)]
    meaning: NsightComputeSpeedupMeaning
    provider_type: str | None = Field(default=None, max_length=100)


class NsightComputeFocusMetric(ContractModel):
    name: str = Field(min_length=1, max_length=500)
    value: int | float | None = None
    severity: str | None = Field(default=None, max_length=100)
    info: str | None = Field(default=None, max_length=2_000)


class NsightComputeProviderRuleFact(ContractModel):
    """Bounded guided-analysis facts from the official report interface."""

    location: NsightComputeReportLocation
    rule_identifier: str = Field(min_length=1, max_length=500)
    section_identifier: str = Field(min_length=1, max_length=500)
    rule_message: NsightComputeRuleMessage | None = None
    speedup_estimation: NsightComputeSpeedupEstimation | None = None
    focus_metrics: tuple[NsightComputeFocusMetric, ...] = Field(default=(), max_length=32)
