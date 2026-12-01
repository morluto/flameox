from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

from pydantic import ValidationError

from flameox.canonical import canonical_identity_bytes, digest_model
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.inference_comparison import compare_inference_metric
from flameox.source_files import NativeSource
from flameox.workers.aiperf_contract import (
    AIPERF_WORKER,
    AIPerfProjectionRow,
    AIPerfWorkerRequest,
)
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.input_file import WorkerInputFile

_PROJECTED_LINE_BYTES = 16 * 1024


def _median_ns(values: list[int]) -> int | float | str | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    whole, half = divmod(ordered[middle - 1] + ordered[middle], 2)
    if not half:
        return whole
    numeric = whole + 0.5
    # At larger magnitudes binary64 rounds the half nanosecond to an integer.
    return f"{whole}.5" if numeric.is_integer() else numeric


class AIPerfProvider:
    """Project one explicit AIPerf export without retaining prompts or run state."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def analyze(
        self,
        source: NativeSource,
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        with self.harness.run_typed_sync_session(
            AIPERF_WORKER,
            AIPerfWorkerRequest(
                source=WorkerInputFile(
                    path=str(source.path), sha256=source.sha256, byte_length=source.size_bytes
                ),
                max_rows=max_rows,
                max_line_bytes=1024 * 1024,
                max_projection_bytes=maximum_output_bytes,
            ),
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_output_bytes,
        ) as (result, job_root):
            if result.row_count > max_rows:
                raise ProviderFailure("LIMIT_EXCEEDED", "AIPerf exceeded the admitted row budget")
            with self.harness.open_verified_outputs(
                job_root, (result.output,), max_bytes=maximum_output_bytes
            ) as outputs:
                rows = self._read_projection(
                    outputs[result.output.role], expected_rows=result.row_count
                )
        successful = [row for row in rows if row["outcome"] == "succeeded"]
        latencies = [
            int(value) for row in successful if (value := row.get("latency_ns")) is not None
        ]
        ttfts = [int(value) for row in successful if (value := row.get("ttft_ns")) is not None]
        limitations = [
            "Prompt and response bodies are intentionally excluded from normalized evidence."
        ]
        if result.truncated:
            limitations.append(
                "AIPerf request metrics describe the projected prefix. The complete workload "
                "identity is unavailable because additional native requests were omitted."
            )
        token_totals: dict[str, int | None] = {}
        missing_counts: dict[str, int] = {}
        for field in ("input_tokens", "output_tokens"):
            missing = sum(row[field] is None for row in rows)
            token_totals[field] = None if missing else sum(int(row[field]) for row in rows)
            if missing:
                missing_counts[f"requests_missing_{field}"] = missing
                limitations.append(
                    f"{missing} requests lack {field}; its total and workload identity are unknown."
                )
        identity: dict[str, str] = {}
        if not result.truncated and not missing_counts:
            scheduled = [
                int(value) for row in rows if (value := row.get("scheduled_ns")) is not None
            ]
            first_scheduled = min(scheduled) if scheduled else None
            workload = [
                {
                    "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"],
                    "scheduled_offset_ns": (
                        int(row["scheduled_ns"]) - first_scheduled
                        if first_scheduled is not None and row.get("scheduled_ns") is not None
                        else None
                    ),
                }
                for row in rows
            ]
            identity["workload"] = digest_model(
                sorted(workload, key=canonical_identity_bytes),
                projection="flameox.inference.workload/v2",
            )
        return ProviderAnalysis(
            provider_id="aiperf",
            provider_version=result.aiperf_version,
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "request_count": len(rows),
                        "request_metrics_scope": "projected_requests"
                        if result.truncated
                        else "all_requests",
                        "successful_requests": len(successful),
                        **token_totals,
                        **missing_counts,
                        "median_ttft_ns": _median_ns(ttfts),
                        "p95_latency_ns": self._percentile(latencies, 0.95),
                        "comparison_identity": identity,
                        "comparison_identity_unavailable": ["system"]
                        if identity
                        else ["system", "workload"],
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=result.row_count + int(result.truncated),
            complete=not result.truncated,
            limitations=limitations,
        )

    @staticmethod
    def _read_projection(stream: BytesIO, *, expected_rows: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        try:
            for _ in range(expected_rows):
                raw = stream.readline(_PROJECTED_LINE_BYTES + 1)
                if not raw:
                    break
                if len(raw) > _PROJECTED_LINE_BYTES:
                    raise ValueError("AIPerf projection row exceeds its byte bound")
                projected = AIPerfProjectionRow.model_validate_json(raw)
                rows.append(projected.model_dump(mode="json"))
        except (ValidationError, ValueError) as error:
            raise ProviderFailure(
                "DECODE_FAILURE", "AIPerf returned an invalid prompt-free projection"
            ) from error
        if len(rows) != expected_rows or stream.read(1):
            raise ProviderFailure(
                "DECODE_FAILURE", "AIPerf projection count contradicts its worker receipt"
            )
        return rows

    @staticmethod
    def _percentile(values: list[int], quantile: float) -> int | None:
        if not values:
            return None
        ordered = sorted(values)
        index = round((len(ordered) - 1) * quantile)
        return ordered[index]

    @staticmethod
    def compare(
        analyses: Sequence[ProviderAnalysis],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis:
        metric = str(arguments.get("metric") or "latency_ns")
        if metric not in {
            "input_tokens",
            "output_tokens",
            "ttft_ns",
            "latency_ns",
            "tpot_ns",
            "mean_itl_ns",
        }:
            raise ProviderFailure("INVALID_INPUT", f"Unsupported inference metric: {metric}")
        return compare_inference_metric(
            analyses,
            arguments,
            metric=metric,
            metric_values=AIPerfProvider._metric_values,
            max_rows=max_rows,
            measurement_scope="Ratios compare arithmetic means of successful prompt-free requests.",
        )

    @staticmethod
    def _metric_values(analysis: ProviderAnalysis, metric: str) -> list[int | float]:
        rows = analysis.blocks[1].get("rows", [])
        if not isinstance(rows, list):
            return []
        values: list[int | float] = []
        for row in rows:
            if not isinstance(row, dict) or row.get("outcome") != "succeeded":
                continue
            value = row.get(metric)
            if isinstance(value, int | float) and not isinstance(value, bool):
                values.append(value)
        return values
