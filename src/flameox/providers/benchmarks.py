from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal

from flameox.benchmark_samples import benchmark_series_identity
from flameox.canonical import canonical_identity_bytes
from flameox.providers.benchmark_comparison import AggregateSeries, compare_series
from flameox.providers.benchmark_scaling import scaling_projection
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.source_files import NativeSource
from flameox.workers.benchmark_samples_contract import (
    BENCHMARK_SAMPLES_WORKER,
    BenchmarkSamplesWorkerRequest,
    BenchmarkSamplesWorkerResult,
)
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.pyperf_contract import PYPERF_WORKER, PyperfWorkerRequest, PyperfWorkerResult

_MAX_AGGREGATE_SERIES = 100_000

_PROJECTIONS: dict[str, Literal["samples", "comparison", "scaling"]] = {
    "summarize_benchmarks": "samples",
    "compare_benchmarks": "comparison",
    "analyze_benchmark_scaling": "scaling",
}


class BenchmarkProvider:
    """Bounded native benchmark parsing and explicit multi-artifact comparisons."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def analyze(
        self,
        operation: str,
        sources: Sequence[NativeSource],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis | None:
        projection = _PROJECTIONS.get(operation)
        if not sources or projection is None:
            return None

        worker_rows = max_rows if projection == "samples" else _MAX_AGGREGATE_SERIES
        parsed: Sequence[BenchmarkSamplesWorkerResult | PyperfWorkerResult]
        producers: list[str] | None = None
        if all(source.format == "samples" for source in sources):
            sample_results = [
                self.harness.run_typed_sync(
                    BENCHMARK_SAMPLES_WORKER,
                    BenchmarkSamplesWorkerRequest(
                        artifact_path=str(source.path),
                        max_rows=worker_rows,
                        projection=projection,
                        metric=arguments.get("metric") if projection != "samples" else None,
                    ),
                    timeout_seconds=timeout_seconds,
                    maximum_rss_bytes=maximum_rss_bytes,
                    maximum_writable_growth_bytes=maximum_output_bytes,
                )
                for source in sources
            ]
            provider_id = "benchmark-samples"
            provider_version = "flameox.benchmark-samples.v1"
            if projection == "samples":
                producers = sorted(
                    {
                        f"{item.producer}@{item.producer_version or 'unknown'}"
                        for item in sample_results
                    }
                )
            parsed = sample_results
        elif all(source.format == "pyperf" for source in sources):
            pyperf_results = [
                self.harness.run_typed_sync(
                    PYPERF_WORKER,
                    PyperfWorkerRequest(
                        artifact_path=str(source.path),
                        max_rows=worker_rows,
                        projection="samples" if projection == "samples" else "series",
                        metric=arguments.get("metric"),
                    ),
                    timeout_seconds=timeout_seconds,
                    maximum_rss_bytes=maximum_rss_bytes,
                    maximum_writable_growth_bytes=maximum_output_bytes,
                )
                for source in sources
            ]
            provider_id = "pyperf"
            provider_version = pyperf_results[0].reader_version
            parsed = pyperf_results
        else:
            return None

        if projection == "comparison" and len(parsed) < 2:
            raise ProviderFailure("INVALID_INPUT", "compare_benchmarks requires at least 2 inputs")
        if projection != "samples" and any(result.truncated for result in parsed):
            raise ProviderFailure(
                "LIMIT_EXCEEDED", f"{operation} exceeds the bounded semantic-series limit"
            )
        if projection == "comparison":
            return self._compare_row_sets(
                [item.rows for item in parsed],
                arguments,
                provider_id=provider_id,
                provider_version=provider_version,
                max_rows=max_rows,
            )
        if projection == "scaling":
            return scaling_projection(
                [row for item in parsed for row in item.rows],
                arguments,
                provider_id=provider_id,
                provider_version=provider_version,
                max_rows=max_rows,
            )

        rows: list[dict[str, Any]] = []
        for index, input_rows in enumerate(item.rows for item in parsed):
            rows.extend({"input_index": index, **row} for row in input_rows[: max_rows - len(rows)])
        measurements = sum(item.measurement_count for item in parsed)
        warmups = sum(item.warmup_count for item in parsed)
        metrics: dict[str, Any] = {
            "input_count": len(parsed),
            "measurement_count": measurements,
            "warmup_count": warmups,
            "benchmark_names": sorted({name for item in parsed for name in item.benchmark_names}),
        }
        if producers is not None:
            metrics["producers"] = producers
        return ProviderAnalysis(
            provider_id=provider_id,
            provider_version=provider_version,
            blocks=[{"type": "metrics", "values": metrics}, {"type": "table", "rows": rows}],
            rows_observed=measurements + warmups,
            complete=measurements + warmups <= len(rows),
            limitations=list(dict.fromkeys(text for item in parsed for text in item.limitations)),
        )

    @staticmethod
    def _compare_row_sets(
        row_sets: Sequence[Sequence[Mapping[str, Any]]],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        provider_id: str,
        provider_version: str,
    ) -> ProviderAnalysis:
        series: list[AggregateSeries] = []
        for rows in row_sets:
            values: AggregateSeries = {}
            for row in rows:
                if row.get("sample_sum_overflow") is True:
                    raise ProviderFailure(
                        "LIMIT_EXCEEDED",
                        "Benchmark comparison sample sum exceeds finite numeric range.",
                    )
                identity = benchmark_series_identity(row)
                key = canonical_identity_bytes(identity)
                _identity, prior_sum, prior_count = values.setdefault(key, (identity, 0, 0))
                subtotal = row["sample_sum"]
                if "sample_sum_denominator" in row:
                    subtotal = Fraction(subtotal, row["sample_sum_denominator"])
                values[key] = identity, prior_sum + subtotal, prior_count + row["sample_count"]
            if any(
                not -sys.float_info.max <= total <= sys.float_info.max
                for _identity, total, _count in values.values()
            ):
                raise ProviderFailure(
                    "LIMIT_EXCEEDED",
                    "Benchmark comparison sample sum exceeds finite numeric range.",
                )
            series.append(values)
        return compare_series(
            series,
            arguments,
            max_rows=max_rows,
            provider_id=provider_id,
            provider_version=provider_version,
        )
