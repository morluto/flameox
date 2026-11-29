from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flameox.providers.contracts import ProviderAnalysis
from flameox.source_files import NativeSource
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.otlp_contract import (
    OTLP_WORKER,
    OtlpInventoryCounts,
    OtlpOperation,
    OtlpWorkerInput,
    OtlpWorkerRequest,
)


class OtlpProvider:
    """Normalize one explicit OTLP trace through the isolated protobuf reader."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def analyze(
        self,
        source: NativeSource,
        operation: str,
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        response = self.harness.run_typed_sync(
            OTLP_WORKER,
            OtlpWorkerRequest(
                source=OtlpWorkerInput(
                    path=str(source.path), byte_length=source.size_bytes, sha256=source.sha256
                ),
                operation=OtlpOperation(operation),
                row_limit=max_rows,
                start_ns=arguments.get("start_ns"),
                end_ns=arguments.get("end_ns"),
            ),
            timeout_seconds=timeout_seconds,
            maximum_rss_bytes=maximum_rss_bytes,
            maximum_writable_growth_bytes=maximum_output_bytes,
        )
        return ProviderAnalysis(
            provider_id="otlp",
            provider_version=OTLP_WORKER.implementation,
            blocks=[
                {"type": "metrics", "values": response.metrics.model_dump(exclude_none=True)},
                {"type": "table", "rows": list(response.rows)},
            ],
            rows_observed=response.metrics.rows_observed,
            complete=len(response.rows) == response.metrics.rows_observed,
            limitations=list(response.limitations),
            source_complete=not (
                isinstance(response.metrics, OtlpInventoryCounts)
                and response.metrics.spans_without_valid_interval
            ),
        )
