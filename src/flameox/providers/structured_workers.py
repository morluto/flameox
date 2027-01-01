from __future__ import annotations

from collections.abc import Sequence
from time import monotonic
from typing import Any, Literal, cast

from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.runtime_contracts import PstatsMetric
from flameox.source_files import NativeSource
from flameox.workers.compute_sanitizer_contract import (
    COMPUTE_SANITIZER_WORKER,
    ComputeSanitizerWorkerRequest,
)
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.pstats_contract import PSTATS_WORKER, PstatsWorkerRequest
from flameox.workers.v8_profiles_contract import (
    V8_PROFILE_WORKER,
    V8ProfileRequest,
)

_V8_MAX_NODES = 100_000
_V8_MAX_SAMPLES = 1_000_000


class StructuredWorkerProviders:
    """Explicit adapters for workers whose result is already bounded structured evidence."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def analyze(
        self,
        operation: str,
        sources: Sequence[NativeSource],
        arguments: dict[str, object],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis | None:
        if len(sources) == 1:
            source = sources[0]
            return self._analyze_source(
                operation,
                source,
                arguments,
                max_rows=max_rows,
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_output_bytes=maximum_output_bytes,
            )
        format_name = {
            "rank_cpu_hotspots": "cpuprofile",
            "rank_allocation_hotspots": "heapprofile",
        }.get(operation)
        if not sources or format_name is None or any(s.format != format_name for s in sources):
            return None
        metrics: dict[str, int] = {"profile_count": len(sources)}
        rows: list[dict[str, Any]] = []
        limitations: list[str] = []
        rows_observed = 0
        complete = True
        source_complete = True
        deadline = monotonic() + timeout_seconds
        for source in sources:
            remaining_seconds = deadline - monotonic()
            if remaining_seconds <= 0:
                raise ProviderFailure("LIMIT_EXCEEDED", "V8 profile analysis exceeded its timeout.")
            analysis = self._analyze_source(
                operation,
                source,
                arguments,
                max_rows=max_rows,
                timeout_seconds=remaining_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_output_bytes=maximum_output_bytes,
            )
            assert analysis is not None
            for name, value in analysis.blocks[0]["values"].items():
                metrics[name] = metrics.get(name, 0) + cast(int, value)
            rows.extend(analysis.blocks[1]["rows"])
            rows.sort(
                key=lambda row: (
                    -cast(int, row["self_value"]),
                    -cast(int, row["inclusive_value"]),
                    str(row["artifact_id"]),
                    str(row["frame_id"]),
                )
            )
            source_complete = source_complete and analysis.source_complete
            complete = complete and analysis.complete and len(rows) <= max_rows
            del rows[max_rows:]
            rows_observed += analysis.rows_observed
            limitations.extend(analysis.limitations)
        limitations.append(
            "Hotspots are ranked across separate V8 profiles without merging frame weights "
            "between artifacts. Profiles cover only processes and threads that emitted files "
            "with inherited profiling flags; other descendants are not established."
        )
        assert analysis is not None
        return ProviderAnalysis(
            provider_id=analysis.provider_id,
            provider_version=analysis.provider_version,
            blocks=[{"type": "metrics", "values": metrics}, {"type": "table", "rows": rows}],
            rows_observed=rows_observed,
            complete=complete,
            source_complete=source_complete,
            limitations=list(dict.fromkeys(limitations)),
        )

    def _analyze_source(
        self,
        operation: str,
        source: NativeSource,
        arguments: dict[str, object],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis | None:
        format_name = source.format
        if operation in {"rank_cpu_hotspots", "inspect_cpu_callers"} and format_name == "pstats":
            metric = str(arguments.get("metric") or "self_time_seconds")
            pstats_result = self.harness.run_typed_sync(
                PSTATS_WORKER,
                PstatsWorkerRequest(
                    projection="call_graph" if operation == "inspect_cpu_callers" else "hotspots",
                    metric=cast(PstatsMetric, metric),
                    function=(
                        str(arguments["function"])
                        if arguments.get("function") is not None
                        else None
                    ),
                    direction=cast(Any, arguments.get("direction", "both")),
                    source=WorkerInputFile.from_native_source(source),
                    max_rows=max_rows,
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            timing_counts = pstats_result.timings.model_dump()
            limitations = list(pstats_result.limitations)
            if any(timing_counts.values()):
                limitations.append(
                    "The full profile contains negative timings. Check the timer and profiler "
                    "calibration before interpreting timing ranks. Counts include filtered rows."
                )
            metrics: dict[str, object] = {
                **timing_counts,
                "function_count": pstats_result.function_count,
                "reader_python_version": pstats_result.reader_version,
            }
            if operation == "inspect_cpu_callers":
                metrics["edge_count"] = pstats_result.edge_count
                metrics["direction"] = arguments.get("direction", "both")
                metrics["function_filter"] = arguments.get("function")
            else:
                metrics["metric"] = pstats_result.metric
            return ProviderAnalysis(
                provider_id="python-pstats",
                provider_version=PSTATS_WORKER.implementation,
                blocks=[
                    {
                        "type": "metrics",
                        "values": metrics,
                    },
                    {"type": "table", "rows": [dict(row) for row in pstats_result.rows]},
                ],
                rows_observed=(
                    pstats_result.edge_count
                    if operation == "inspect_cpu_callers"
                    else pstats_result.function_count
                ),
                complete=not pstats_result.truncated,
                limitations=limitations,
            )
        if (operation, format_name) in {
            ("rank_cpu_hotspots", "cpuprofile"),
            ("rank_allocation_hotspots", "heapprofile"),
        }:
            profile_kind: Literal["cpu", "heap"] = "cpu" if format_name == "cpuprofile" else "heap"
            result = self.harness.run_typed_sync(
                V8_PROFILE_WORKER,
                V8ProfileRequest(
                    profile_kind=profile_kind,
                    source=WorkerInputFile.from_native_source(source),
                    max_nodes=_V8_MAX_NODES,
                    max_samples=_V8_MAX_SAMPLES,
                    max_rows=max_rows,
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            frames = {str(frame["frame_id"]): frame for frame in result.frames}
            rows = [{**frames[str(row["frame_id"])], **row} for row in result.frame_measurements]
            profile_metrics: dict[str, object] = {
                "node_count": result.node_count,
                "sample_count": result.sample_count,
            }
            if profile_kind == "heap":
                profile_metrics["total_sampled_bytes"] = result.total_sampled_bytes
                if result.unresolved_sample_count:
                    profile_metrics["unresolved_sample_count"] = result.unresolved_sample_count
                    profile_metrics["unresolved_sampled_bytes"] = result.unresolved_sampled_bytes
            return ProviderAnalysis(
                provider_id=f"v8-{profile_kind}-profile",
                provider_version=V8_PROFILE_WORKER.implementation,
                blocks=[
                    {"type": "metrics", "values": profile_metrics},
                    {"type": "table", "rows": rows},
                ],
                rows_observed=result.frame_count,
                complete=not result.truncated,
                source_complete=result.unresolved_sample_count == 0,
                limitations=list(result.limitations),
            )
        if operation == "inspect_sanitizer_failures" and format_name == "compute-sanitizer":
            sanitizer_result = self.harness.run_typed_sync(
                COMPUTE_SANITIZER_WORKER,
                ComputeSanitizerWorkerRequest(
                    source=WorkerInputFile.from_native_source(source),
                    max_records=max_rows,
                    max_frames=max_rows,
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            population = sum(sanitizer_result.classifications.values())
            return ProviderAnalysis(
                provider_id="compute-sanitizer",
                provider_version=COMPUTE_SANITIZER_WORKER.implementation,
                blocks=[
                    {"type": "metrics", "values": dict(sanitizer_result.classifications)},
                    {
                        "type": "table",
                        "rows": [dict(row) for row in sanitizer_result.records],
                    },
                ],
                rows_observed=population,
                complete=population == len(sanitizer_result.records)
                and not sanitizer_result.frames_truncated,
                source_complete=not sanitizer_result.classifications.get("unknown"),
                limitations=[
                    *sanitizer_result.limitations,
                    "Counts cover saved XML records only. Producer print limits may omit "
                    "errors from imported reports; consult original capture diagnostics. "
                    "Flameox capture disables that print limit, subject to execution budgets.",
                ],
            )
        return None
