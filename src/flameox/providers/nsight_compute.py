from __future__ import annotations

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from flameox.canonical import digest_model
from flameox.filesystem import BoundedFileSystem
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.runtime_errors import DomainError
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.nsight_compute_contract import (
    NSIGHT_COMPUTE_WORKER,
    NsightComputeWorkerRequest,
)

_INSTALL_ROOTS = (
    Path("/opt/nvidia/nsight-compute"),
    Path("/usr/local/NVIDIA-Nsight-Compute"),
)


def find_report_interface(executable: Path | None = None) -> Path | None:
    """Locate the vendor-shipped reader; third-party binary decoders are not accepted."""
    if executable is not None:
        for parent in executable.resolve().parents:
            candidate = parent / "extras" / "python" / "ncu_report.py"
            if candidate.is_file():
                return candidate
    candidates: set[Path] = set()
    for root in _INSTALL_ROOTS:
        direct = root / "extras" / "python" / "ncu_report.py"
        if direct.is_file():
            candidates.add(direct)
        if root.is_dir():
            candidates.update(
                candidate
                for candidate in root.glob("*/extras/python/ncu_report.py")
                if candidate.is_file()
            )
    return max(candidates, key=_interface_key) if candidates else None


def _interface_key(path: Path) -> tuple[Version, str]:
    match = re.search(r"\d+(?:\.\d+)+", path.as_posix())
    try:
        version = Version(match.group()) if match else Version("0")
    except InvalidVersion:
        version = Version("0")
    return version, path.as_posix()


@dataclass(frozen=True, slots=True)
class NsightComputeReader:
    interface_path: Path
    interface_sha256: str
    interface_size: int
    identity: str


class NsightComputeProvider:
    """Read an explicit native Nsight Compute report with NVIDIA's typed interface."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    @staticmethod
    def bind_reader(executable: Path | None = None) -> NsightComputeReader:
        if executable is None and (ambient := shutil.which("ncu")):
            executable = Path(ambient)
        try:
            interface = find_report_interface(executable)
            if interface is None:
                raise FileNotFoundError
            interface = interface.absolute()
            canonical = interface.resolve(strict=True)
            with (
                BoundedFileSystem((canonical.parent,)).open_regular(canonical) as descriptor,
                os.fdopen(descriptor, "rb", closefd=False) as stream,
            ):
                size = os.fstat(descriptor).st_size
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except (DomainError, OSError, RuntimeError, ValueError) as error:
            raise ProviderFailure(
                "UNAVAILABLE_CAPABILITY",
                "The official Nsight Compute ncu_report.py interface is missing or unreadable.",
                details={"provider_id": "nsight-compute"},
                remediation=(
                    "Install Nsight Compute with its extras/python interface outside Flameox.",
                ),
            ) from error
        return NsightComputeReader(
            interface,
            digest,
            size,
            digest_model(
                [str(interface), str(canonical), digest],
                projection="flameox.nsight-compute.reader/v1",
            ),
        )

    def analyze(
        self,
        path: Path,
        *,
        reader: NsightComputeReader,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        metric_limit = max(1, (max_rows + 1) // 2)
        observation_limit = max(1, max_rows - metric_limit)
        response = self.harness.run_typed_sync(
            NSIGHT_COMPUTE_WORKER,
            NsightComputeWorkerRequest(
                artifact_path=str(path),
                interface_path=str(reader.interface_path),
                interface_sha256=reader.interface_sha256,
                interface_size=reader.interface_size,
                max_ranges=min(1_000, observation_limit),
                max_actions=min(10_000, observation_limit),
                max_metrics=metric_limit,
                max_observations=observation_limit,
            ),
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_output_bytes,
        )
        rows: list[dict[str, Any]] = [
            {"evidence_kind": "measurement", **dict(item)} for item in response.measurements
        ]
        rows.extend(
            {"evidence_kind": "observation", **dict(item)} for item in response.observations
        )
        rows = rows[:max_rows]
        observed = len(response.measurements) + len(response.observations)
        return ProviderAnalysis(
            provider_id="nsight-compute",
            provider_version=response.report_version,
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "range_count": response.range_count,
                        "action_count": response.action_count,
                        "metric_count": len(response.measurements),
                        "observation_count": len(response.observations),
                        "metric_ids": list(response.metric_ids),
                        "section_ids": list(response.section_ids),
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=not response.truncated and observed <= len(rows),
            limitations=list(response.limitations),
        )
