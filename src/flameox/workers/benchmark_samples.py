from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any, cast

from pydantic import JsonValue

from flameox.benchmark_samples import BenchmarkSamplesV1, BenchmarkSeries
from flameox.sample_sum import SampleSum
from flameox.workers.benchmark_samples_contract import (
    BENCHMARK_SAMPLES_WORKER,
    BenchmarkSamplesWorkerRequest,
    BenchmarkSamplesWorkerResult,
)
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker


def _series_fields(series: BenchmarkSeries, series_index: int) -> dict[str, Any]:
    dimensions = {
        **series.dimensions,
        "measurement_clock": series.measurement_clock,
        "synchronization": series.synchronization,
    }
    if series.device is not None:
        dimensions["device.type"] = series.device.type
        if series.device.index is not None:
            dimensions["device.index"] = str(series.device.index)
        if series.device.stream is not None:
            dimensions["device.stream"] = series.device.stream
    return {
        "benchmark": series.name,
        "unit": series.unit,
        "series_index": series_index,
        "loop_count": series.loop_count,
        "scope": series.scope,
        "phase": series.phase,
        "worker_id": series.worker_id,
        "worker_run_index": series.worker_run_index,
        "trial_id": series.trial_id,
        "block_id": series.block_id,
        "variant_id": series.variant_id,
        "order_in_block": series.order_in_block,
        "dimensions": dimensions,
    }


def _comparison_totals(series: BenchmarkSeries) -> dict[str, Any]:
    sample_sum = SampleSum()
    for value in series.samples:
        sample_sum.add(value)
    total = sample_sum.total()
    fields = {"sample_sum": total.numerator, "sample_count": len(series.samples)}
    if not isinstance(total, int):
        fields["sample_sum_denominator"] = total.denominator
    return fields


def _scaling_totals(series: BenchmarkSeries) -> dict[str, Any]:
    positive_samples = [value for value in series.samples if value > 0]
    try:
        positive_mean = mean(positive_samples) if positive_samples else None
    except OverflowError:
        positive_mean = None
    return {"positive_sample_count": len(positive_samples), "positive_sample_mean": positive_mean}


def _handle(
    request: BenchmarkSamplesWorkerRequest, _job_root: Path
) -> BenchmarkSamplesWorkerResult:
    payload = BenchmarkSamplesV1.model_validate_json(Path(request.artifact_path).read_bytes())
    rows: list[dict[str, Any]] = []
    measurement_count = 0
    warmup_count = 0
    limitations: list[str] = []
    if payload.producer_version is None:
        limitations.append("The benchmark producer version was not declared.")
    for series_index, series in enumerate(payload.benchmarks):
        if series.measurement_clock in {"cuda_event", "hip_event", "device_event"} and (
            series.synchronization in {"none", "unknown"}
        ):
            limitations.append(
                f"{series.name} uses asynchronous device timing with "
                f"synchronization={series.synchronization}."
            )
        fields = _series_fields(series, series_index)
        if request.projection != "samples":
            measurement_count += len(series.samples)
            warmup_count += len(series.warmups)
            if request.metric in {None, series.name} and len(rows) < request.max_rows:
                totals = (
                    _comparison_totals(series)
                    if request.projection == "comparison"
                    else _scaling_totals(series)
                )
                rows.append({**fields, **totals})
            continue
        for is_warmup, values in ((True, series.warmups), (False, series.samples)):
            for value_index, value in enumerate(values):
                if is_warmup:
                    warmup_count += 1
                else:
                    measurement_count += 1
                if len(rows) < request.max_rows:
                    rows.append(
                        {
                            **fields,
                            "value_index": value_index,
                            "is_warmup": is_warmup,
                            "phase": "warmup" if is_warmup else series.phase,
                            "value_int": value if isinstance(value, int) else None,
                            "value_float": value if isinstance(value, float) else None,
                        }
                    )
    observed = measurement_count + warmup_count
    selected_series_count = sum(
        request.metric in {None, series.name} for series in payload.benchmarks
    )
    truncated = (
        selected_series_count > len(rows)
        if request.projection != "samples"
        else observed > len(rows)
    )
    if truncated:
        subject = "series" if request.projection != "samples" else "rows"
        limitations.append(f"Benchmark {subject} were truncated to {request.max_rows} entries.")
    return BenchmarkSamplesWorkerResult(
        producer=payload.producer,
        producer_version=payload.producer_version,
        benchmark_names=tuple(series.name for series in payload.benchmarks),
        measurement_count=measurement_count,
        warmup_count=warmup_count,
        rows=cast(tuple[dict[str, JsonValue], ...], tuple(rows)),
        truncated=truncated,
        limitations=tuple(dict.fromkeys(limitations)),
    )


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=BENCHMARK_SAMPLES_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="benchmark samples are unsupported or invalid",
            caught=(OSError, ValueError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
