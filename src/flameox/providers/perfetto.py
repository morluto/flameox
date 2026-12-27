from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from flameox.command_binding import ExecutableResolver
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.source_files import NativeSource
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.perfetto_contract import (
    PERFETTO_WORKER,
    PerfettoCallGraphResult,
    PerfettoExtractRequest,
    PerfettoPytorchResult,
    PerfettoReader,
    PerfettoSliceRow,
    PerfettoSlicesResult,
    PerfettoWindowRequest,
    PerfettoWindowResult,
)


class PerfettoProvider:
    """Bounded Perfetto analysis over one explicit native trace path."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    @staticmethod
    def supports(operation: str, format_name: str) -> bool:
        return format_name in {"perfetto", "chrome-trace", "pytorch", "rocprof-pftrace"} and (
            operation
            in {
                "summarize_trace",
                "inspect_trace_call_graph",
                "summarize_pytorch_trace",
                "inspect_trace_window",
            }
        )

    def bind_reader(self) -> PerfettoReader:
        resolver = ExecutableResolver()
        environment = dict(os.environ)
        configured = environment.get("FLAMEOX_TRACE_PROCESSOR")
        binding = (
            resolver.resolve_host_tool(configured, environment=environment) if configured else None
        )
        binding = binding or resolver.resolve_host_tool(
            "trace_processor_shell", environment=environment
        )
        binding = binding or resolver.resolve_host_tool("trace_processor", environment=environment)
        if binding is None:
            raise ProviderFailure(
                "UNAVAILABLE_CAPABILITY",
                "A local Perfetto Trace Processor executable is required.",
                details={"missing_executable": "trace_processor_shell"},
            )
        search_path = (
            environment.get("PATH")
            if "PATH" in self.harness.runtime.child_environment_allowlist
            else None
        )
        return PerfettoReader(
            executable=binding,
            search_path_hex=None if search_path is None else os.fsencode(search_path).hex(),
        )

    def analyze(
        self,
        operation: str,
        admitted: NativeSource,
        arguments: Mapping[str, Any],
        *,
        reader: PerfettoReader,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        version = reader.executable.identity.sha256
        source = WorkerInputFile.from_native_source(admitted)
        if operation == "inspect_trace_window":
            start_ns = arguments.get("start_ns")
            end_ns = arguments.get("end_ns")
            if not isinstance(start_ns, int) or not isinstance(end_ns, int):
                raise ProviderFailure(
                    "INVALID_INPUT", "inspect_trace_window requires window arguments"
                )
            response = self.harness.run_typed_sync(
                PERFETTO_WORKER,
                PerfettoWindowRequest(
                    operation="window",
                    source=source,
                    reader=reader,
                    start_ns=start_ns,
                    end_ns=end_ns,
                    limit=max_rows,
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            if not isinstance(response, PerfettoWindowResult):
                raise ProviderFailure("DECODE_FAILURE", "Perfetto returned another operation")
            rows = [row.model_dump(mode="json") for row in response.rows[:max_rows]]
            return ProviderAnalysis(
                provider_id="perfetto",
                provider_version=version,
                blocks=[
                    {"type": "metrics", "values": {"matching_slice_count": response.total}},
                    {"type": "table", "rows": rows},
                ],
                rows_observed=response.total,
                complete=len(rows) >= response.total,
                limitations=["The window includes slices overlapping the requested interval."],
            )
        response = self.harness.run_typed_sync(
            PERFETTO_WORKER,
            PerfettoExtractRequest(
                operation="extract",
                source=source,
                reader=reader,
                max_rows=max_rows,
                read_memory_counters=admitted.format in {"rocprof-pftrace", "perfetto"}
                and operation == "summarize_trace",
                projection=(
                    "call_graph"
                    if operation == "inspect_trace_call_graph"
                    else "pytorch"
                    if operation == "summarize_pytorch_trace"
                    else "slices"
                ),
            ),
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_output_bytes,
        )
        limitations = [
            "Slice duration is inclusive and nested slices can overlap.",
            "Trace nesting does not by itself prove causal dependence.",
        ]
        metrics: dict[str, Any]
        counters_truncated = False
        if operation == "inspect_trace_call_graph" and isinstance(
            response, PerfettoCallGraphResult
        ):
            rows = [row.model_dump(mode="json") for row in response.rows]
            metrics = {"edge_count": response.total}
        elif operation == "summarize_pytorch_trace" and isinstance(response, PerfettoPytorchResult):
            rows = [
                {
                    "event_kind": self._pytorch_kind(row),
                    **row.model_dump(mode="json"),
                }
                for row in response.rows
            ]
            metrics = {
                "source_slice_count": response.source_slice_count,
                "pytorch_event_count": response.total,
                "gpu_kernel_count": response.gpu_kernel_count,
            }
            if response.gpu_kernel_count:
                limitations.append(
                    "Kernel links use a unique incoming flow from a CUDA API slice nested in "
                    "a CPU operator. Missing or ambiguous links are left unresolved."
                )
            if response.total == 0:
                limitations.append("no_pytorch_activity_observed")
        elif operation == "summarize_trace" and isinstance(response, PerfettoSlicesResult):
            rows = [row.model_dump(mode="json") for row in response.rows]
            metrics = {"slice_count": response.total}
            if response.memory_counters:
                metrics["rocprof_memory_counters"] = [
                    counter.model_dump(mode="json") for counter in response.memory_counters
                ]
                limitations.append(
                    "ROCprof memory counters summarize sampled tracks, not individual events. "
                    "Only slices contribute to row counts."
                )
            if response.counters_truncated:
                counters_truncated = True
                limitations.append("ROCprof memory tracks or their labels were truncated.")
        else:
            raise ProviderFailure("DECODE_FAILURE", "Perfetto returned another operation")
        if isinstance(response, PerfettoSlicesResult | PerfettoPytorchResult) and any(
            row.input_shapes_status == "indexed_only" for row in response.rows
        ):
            limitations.append(
                "For events with input_shapes_status=indexed_only, Perfetto exposes indexed "
                "dimensions but omits empty array entries. Full shapes require the native trace."
            )
        return ProviderAnalysis(
            provider_id="perfetto",
            provider_version=version,
            blocks=[
                {"type": "metrics", "values": metrics},
                {"type": "table", "rows": rows},
            ],
            rows_observed=response.total,
            complete=len(rows) == response.total and not counters_truncated,
            limitations=limitations,
        )

    @staticmethod
    def _pytorch_kind(row: PerfettoSliceRow) -> str:
        if row.device is not None or row.stream is not None:
            if row.category == "kernel":
                return "gpu_kernel"
            if row.category in {"gpu_memcpy", "gpu_memset"}:
                return row.category
        name = row.name
        if name.startswith(("aten::", "autograd::", "torch::")):
            return "operator"
        if name.startswith("ProfilerStep#"):
            return "profiler_step"
        return "runtime"
