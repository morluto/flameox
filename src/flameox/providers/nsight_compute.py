from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from flameox.canonical import digest_model
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.runtime_errors import DomainError
from flameox.source_files import (
    NativeSource,
    NativeSourceIOError,
    resolve_native_source,
    sha256_file,
)
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.nsight_compute_contract import (
    NSIGHT_COMPRESSED_REPORT_SUFFIX,
    NSIGHT_COMPUTE_WORKER,
    NSIGHT_REPORT_SUFFIX,
    NsightComputeWorkerRequest,
)

# Up to 4,096 interface path characters can require six JSON bytes each.
_NSIGHT_REQUEST_BYTES = 32 * 1024
_ZSTD_FRAME_MAGIC = bytes.fromhex("28b52ffd")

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


def _report_suffix(path: Path) -> str:
    with path.open("rb") as stream:
        header = stream.read(4)
    # The compressed container has its own magic. Preserved payload paths are unnamed.
    return NSIGHT_COMPRESSED_REPORT_SUFFIX if header == _ZSTD_FRAME_MAGIC else NSIGHT_REPORT_SUFFIX


class NsightComputeProvider:
    """Read an explicit native Nsight Compute report with NVIDIA's typed interface."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    @staticmethod
    def _reader_from_interface(
        interface: Path, *, max_bytes: int | None = None
    ) -> NsightComputeReader:
        interface = interface.absolute()
        canonical = resolve_native_source(interface)
        digest, size = sha256_file(canonical, max_bytes=max_bytes)
        return NsightComputeReader(
            interface,
            digest,
            size,
            digest_model(
                [str(interface), str(canonical), digest],
                projection="flameox.nsight-compute.reader/v1",
            ),
        )

    @staticmethod
    def bind_reader(executable: Path | None = None) -> NsightComputeReader:
        if executable is None and (ambient := shutil.which("ncu")):
            executable = Path(ambient)
        try:
            interface = find_report_interface(executable)
            if interface is None:
                raise FileNotFoundError
            return NsightComputeProvider._reader_from_interface(interface)
        except (DomainError, OSError, RuntimeError, ValueError) as error:
            raise ProviderFailure(
                "UNAVAILABLE_CAPABILITY",
                "The official Nsight Compute ncu_report.py interface is missing or unreadable.",
                details={"provider_id": "nsight-compute"},
                remediation=(
                    "Install Nsight Compute with its extras/python interface outside Flameox.",
                ),
            ) from error

    @staticmethod
    def revalidate_reader(reader: NsightComputeReader) -> NsightComputeReader:
        """Reject a previously admitted reader when its interface bytes have changed."""
        try:
            current = NsightComputeProvider._reader_from_interface(
                reader.interface_path, max_bytes=reader.interface_size
            )
        except (NativeSourceIOError, OSError) as error:
            raise ProviderFailure(
                "IO_FAILURE",
                "Could not read the admitted Nsight Compute reader.",
                details={"provider_id": "nsight-compute"},
            ) from error
        except (DomainError, RuntimeError, ValueError) as error:
            raise ProviderFailure(
                "MISSING_OR_CHANGED_INPUT",
                "The admitted Nsight Compute reader is missing or changed.",
                details={"provider_id": "nsight-compute"},
            ) from error
        if (
            current.identity != reader.identity
            or current.interface_sha256 != reader.interface_sha256
            or current.interface_size != reader.interface_size
        ):
            raise ProviderFailure(
                "MISSING_OR_CHANGED_INPUT",
                "The admitted Nsight Compute reader changed after admission.",
                details={"provider_id": "nsight-compute"},
            )
        return current

    @staticmethod
    def worker_scratch_budget(max_output_bytes: int) -> tuple[int, int]:
        return _NSIGHT_REQUEST_BYTES + max_output_bytes, 2

    def analyze(
        self,
        source: NativeSource,
        *,
        reader: NsightComputeReader,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        metric_limit = max(1, (max_rows + 1) // 2)
        observation_limit = max(1, max_rows - metric_limit)
        with self.harness.run_staged_input_session(
            NSIGHT_COMPUTE_WORKER,
            NsightComputeWorkerRequest(
                interface_path=str(reader.interface_path),
                interface_sha256=reader.interface_sha256,
                interface_size=reader.interface_size,
                max_ranges=min(1_000, observation_limit),
                max_actions=min(10_000, observation_limit),
                max_metrics=metric_limit,
                max_observations=observation_limit,
            ),
            source,
            staged_suffix=_report_suffix,
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_output_bytes,
        ) as (response, _job_root):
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
