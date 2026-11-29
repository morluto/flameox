from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flameox.canonical import digest_model, sha256_id
from flameox.command_binding import ExecutableResolver
from flameox.filesystem import open_binary
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.source_files import NativeSource
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.perfetto_contract import (
    PERFETTO_WORKER,
    PerfettoCallGraphResult,
    PerfettoExtractRequest,
    PerfettoPytorchResult,
    PerfettoSlicesResult,
    PerfettoWindowRequest,
    PerfettoWindowResult,
)


class PerfettoProvider:
    """Bounded Perfetto analysis over one explicit native trace path."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def projection_identity(self) -> str:
        binary = self._binary()
        return digest_model(
            [str(binary), str(binary.resolve()), self._identity(binary)],
            projection="flameox.perfetto.reader/v5",
        )

    def analyze(
        self,
        operation: str,
        admitted: NativeSource,
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        binary = self._binary()
        version = self._identity(binary)
        source = WorkerInputFile(
            path=str(admitted.path), sha256=admitted.sha256, byte_length=admitted.size_bytes
        )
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
                    binary_path=str(binary),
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
                binary_path=str(binary),
                max_rows=max_rows,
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
        if operation == "inspect_trace_call_graph" and isinstance(
            response, PerfettoCallGraphResult
        ):
            rows = [row.model_dump(mode="json") for row in response.rows]
            metrics = {"edge_count": response.total}
        elif operation == "summarize_pytorch_trace" and isinstance(response, PerfettoPytorchResult):
            rows = [
                {"event_kind": self._pytorch_kind(row.name), **row.model_dump(mode="json")}
                for row in response.rows
            ]
            metrics = {
                "source_slice_count": response.source_slice_count,
                "pytorch_event_count": response.total,
            }
            if response.total == 0:
                limitations.append("no_pytorch_activity_observed")
        elif operation == "summarize_trace" and isinstance(response, PerfettoSlicesResult):
            rows = [row.model_dump(mode="json") for row in response.rows]
            metrics = {"slice_count": response.total}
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
            complete=len(rows) == response.total,
            limitations=limitations,
        )

    @staticmethod
    def _pytorch_kind(name: str) -> str:
        if name.startswith(("aten::", "autograd::", "torch::")):
            return "operator"
        if name.startswith("ProfilerStep#"):
            return "profiler_step"
        return "runtime"

    @staticmethod
    def _binary() -> Path:
        resolver = ExecutableResolver()
        configured = os.environ.get("FLAMEOX_TRACE_PROCESSOR")
        binding = resolver.resolve_host_tool(configured) if configured else None
        binding = binding or resolver.resolve_host_tool("trace_processor_shell")
        binding = binding or resolver.resolve_host_tool("trace_processor")
        if binding is None:
            raise ProviderFailure(
                "UNAVAILABLE_CAPABILITY",
                "A local Perfetto Trace Processor executable is required.",
                details={"missing_executable": "trace_processor_shell"},
            )
        return binding.invocation_path

    @staticmethod
    def _identity(path: Path) -> str:
        with open_binary(path.resolve(strict=True)) as stream:
            return sha256_id(hashlib.file_digest(stream, "sha256").hexdigest())
