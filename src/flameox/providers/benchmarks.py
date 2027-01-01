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
from flameox.providers.paired_metrics import compare_paired_metrics
from flameox.source_files import NativeSource
from flameox.workers.benchmark_samples_contract import (
    BENCHMARK_SAMPLES_WORKER,
    BenchmarkSamplesWorkerRequest,
)
from flameox.workers.harness import IsolatedWorkerHarness
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.pyperf_contract import PYPERF_WORKER, PyperfWorkerRequest, PyperfWorkerResult

_MAX_AGGREGATE_SERIES = 100_000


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
        if not sources:
            return None
        if operation not in {
            "summarize_benchmarks",
            "analyze_benchmark_scaling",
            "compare_benchmarks",
            "compare_paired_metrics",
        }:
            return None
        if all(source.format == "samples" for source in sources):
            return self._structured_samples(
                sources,
                operation=operation,
                arguments=arguments,
                max_rows=max_rows,
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_output_bytes=maximum_output_bytes,
            )
        if any(source.format != "pyperf" for source in sources):
            return None
        parsed = [
            self.harness.run_typed_sync(
                PYPERF_WORKER,
                PyperfWorkerRequest(
                    source=WorkerInputFile.from_native_source(source),
                    max_rows=(
                        _MAX_AGGREGATE_SERIES
                        if operation in {"compare_benchmarks", "analyze_benchmark_scaling"}
                        else max_rows
                    ),
                    projection=(
                        "series"
                        if operation in {"compare_benchmarks", "analyze_benchmark_scaling"}
                        else "samples"
                    ),
                    metric=arguments.get("metric"),
                    input_dimension=arguments.get("input_dimension"),
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            for source in sources
        ]
        if operation == "compare_benchmarks":
            return self._compare(parsed, arguments, max_rows=max_rows)
        if operation == "analyze_benchmark_scaling":
            if any(result.truncated for result in parsed):
                raise ProviderFailure(
                    "LIMIT_EXCEEDED",
                    "analyze_benchmark_scaling exceeds the bounded semantic-series limit",
                )
            return scaling_projection(
                [dict(row) for result in parsed for row in result.rows],
                arguments,
                provider_id="pyperf",
                provider_version=parsed[0].reader_version,
                max_rows=max_rows,
            )
        rows: list[dict[str, Any]] = []
        observed = 0
        limitations: list[str] = []
        for input_index, result in enumerate(parsed):
            observed += result.measurement_count + result.warmup_count
            limitations.extend(result.limitations)
            for row in result.rows:
                if len(rows) < max_rows:
                    rows.append({"input_index": input_index, **dict(row)})
        return ProviderAnalysis(
            provider_id="pyperf",
            provider_version=parsed[0].reader_version,
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "input_count": len(parsed),
                        "measurement_count": sum(item.measurement_count for item in parsed),
                        "warmup_count": sum(item.warmup_count for item in parsed),
                        "benchmark_names": sorted(
                            {name for item in parsed for name in item.benchmark_names}
                        ),
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= len(rows),
            limitations=list(dict.fromkeys(limitations)),
        )

    def _structured_samples(
        self,
        sources: Sequence[NativeSource],
        *,
        operation: str,
        arguments: Mapping[str, Any],
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis:
        projection: Literal["samples", "comparison", "scaling", "paired"] = "samples"
        if operation == "compare_benchmarks":
            projection = "comparison"
        elif operation == "analyze_benchmark_scaling":
            projection = "scaling"
        elif operation == "compare_paired_metrics":
            projection = "paired"
        parsed = [
            self.harness.run_typed_sync(
                BENCHMARK_SAMPLES_WORKER,
                BenchmarkSamplesWorkerRequest(
                    source=WorkerInputFile.from_native_source(source),
                    max_rows=_MAX_AGGREGATE_SERIES if projection != "samples" else max_rows,
                    projection=projection,
                    metric=arguments.get("metric"),
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            for source in sources
        ]
        limitations = list(dict.fromkeys(note for item in parsed for note in item.limitations))
        if projection != "samples":
            if any(item.truncated for item in parsed):
                raise ProviderFailure(
                    "LIMIT_EXCEEDED", f"{operation} exceeds the bounded semantic-series limit"
                )
            if projection == "paired":
                analysis = compare_paired_metrics(parsed, arguments, max_rows=max_rows)
            elif projection == "comparison":
                analysis = self._compare_row_sets(
                    [item.rows for item in parsed],
                    arguments,
                    max_rows=max_rows,
                    provider_id="benchmark-samples",
                    provider_version="flameox.benchmark-samples.v1",
                )
            else:
                analysis = scaling_projection(
                    [dict(row) for item in parsed for row in item.rows],
                    arguments,
                    provider_id="benchmark-samples",
                    provider_version="flameox.benchmark-samples.v1",
                    max_rows=max_rows,
                )
            analysis.limitations.extend(limitations)
            return analysis
        rows: list[dict[str, Any]] = []
        observed = 0
        for input_index, result in enumerate(parsed):
            observed += result.measurement_count + result.warmup_count
            for row in result.rows:
                if len(rows) < max_rows:
                    rows.append({"input_index": input_index, **dict(row)})
        versions = sorted(
            {f"{item.producer}@{item.producer_version or 'unknown'}" for item in parsed}
        )
        return ProviderAnalysis(
            provider_id="benchmark-samples",
            provider_version="flameox.benchmark-samples.v1",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "input_count": len(parsed),
                        "measurement_count": sum(item.measurement_count for item in parsed),
                        "warmup_count": sum(item.warmup_count for item in parsed),
                        "benchmark_names": sorted(
                            {name for item in parsed for name in item.benchmark_names}
                        ),
                        "producers": versions,
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= len(rows),
            limitations=limitations,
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

    @staticmethod
    def _compare(
        parsed: Sequence[PyperfWorkerResult], arguments: Mapping[str, Any], *, max_rows: int
    ) -> ProviderAnalysis:
        if len(parsed) < 2:
            raise ProviderFailure("INVALID_INPUT", "compare_benchmarks requires at least 2 inputs")
        if any(result.truncated for result in parsed):
            raise ProviderFailure(
                "LIMIT_EXCEEDED",
                "compare_benchmarks exceeds the bounded semantic-series limit",
            )
        return BenchmarkProvider._compare_row_sets(
            [result.rows for result in parsed],
            arguments,
            max_rows=max_rows,
            provider_id="pyperf",
            provider_version=parsed[0].reader_version,
        )
