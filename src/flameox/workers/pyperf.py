from __future__ import annotations

import math
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import pyperf
from pydantic import JsonValue

from flameox.benchmark_samples import BenchmarkSampleSum
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker
from flameox.workers.pyperf_contract import PYPERF_WORKER, PyperfWorkerRequest, PyperfWorkerResult


def _normalized_value(value: int | float, unit: str) -> tuple[int | float, str]:
    if isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError("pyperf measurements must be finite numbers")
    if unit == "second":
        nanoseconds = value * 1_000_000_000
        if isinstance(nanoseconds, float) and not math.isfinite(nanoseconds):
            raise DomainError(
                ErrorCode.LIMIT_EXCEEDED, "pyperf duration exceeds the finite nanosecond range"
            )
        return round(nanoseconds), "ns"
    if unit in {"byte", "integer"}:
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return value, "bytes" if unit == "byte" else "count"
    return value, unit


def _sample_row(
    name: str, unit: str, value: int | float, run: int, index: int, loops: int, *, warmup: bool
) -> dict[str, Any]:
    return {
        "benchmark": name,
        "unit": unit,
        "value_int": value if isinstance(value, int) else None,
        "value_float": value if isinstance(value, float) else None,
        "worker_run_index": run,
        "value_index": index,
        "loop_count": loops,
        "is_warmup": warmup,
    }


@dataclass(slots=True)
class _Series:
    total: BenchmarkSampleSum = field(default_factory=BenchmarkSampleSum)
    count: int = 0
    positive_count: int = 0

    def add(self, value: int | float) -> None:
        self.total.add(value)
        self.count += 1
        self.positive_count += int(value > 0)

    def row(self, name: str, unit: str, loops: int) -> dict[str, Any]:
        total = self.total.total()
        row = {
            "benchmark": name,
            "unit": unit,
            "loop_count": loops,
            "is_warmup": False,
            "sample_sum": total.numerator,
            "sample_count": self.count,
            "positive_sample_count": self.positive_count,
        }
        if total.denominator != 1:
            row["sample_sum_denominator"] = total.denominator
        return row


def _handle(request: PyperfWorkerRequest, _job_root: Path) -> PyperfWorkerResult:
    suite = pyperf.BenchmarkSuite.load(str(Path(request.artifact_path)))
    rows: list[dict[str, Any]] = []
    series_rows: dict[tuple[str, str, int], _Series] = {}
    series_truncated = False
    measurement_count = 0
    warmup_count = 0
    for benchmark in suite.get_benchmarks():
        benchmark_name = benchmark.get_name()
        unit = benchmark.get_unit()
        for run_index, run in enumerate(benchmark.get_runs()):
            for value_index, (loops, value) in enumerate(run.warmups):
                warmup_count += 1
                if request.projection == "samples" and len(rows) < request.max_rows:
                    normalized_value, normalized_unit = _normalized_value(value, unit)
                    rows.append(
                        _sample_row(
                            benchmark_name,
                            normalized_unit,
                            normalized_value,
                            run_index,
                            value_index,
                            loops,
                            warmup=True,
                        )
                    )
            loops = run.get_loops()
            for value_index, value in enumerate(run.values):
                measurement_count += 1
                normalized_value, normalized_unit = _normalized_value(value, unit)
                if request.projection == "series":
                    if request.metric in {None, benchmark_name}:
                        key = (benchmark_name, normalized_unit, loops)
                        aggregate = series_rows.get(key)
                        if aggregate is None:
                            if len(series_rows) >= request.max_rows:
                                series_truncated = True
                                continue
                            aggregate = series_rows[key] = _Series()
                        aggregate.add(normalized_value)
                    continue
                if len(rows) < request.max_rows:
                    rows.append(
                        _sample_row(
                            benchmark_name,
                            normalized_unit,
                            normalized_value,
                            run_index,
                            value_index,
                            loops,
                            warmup=False,
                        )
                    )
    observed = measurement_count + warmup_count
    if request.projection == "series":
        rows = [series.row(*key) for key, series in series_rows.items()]
        truncated = series_truncated
    else:
        truncated = observed > len(rows)
    return PyperfWorkerResult(
        reader_version=version("pyperf"),
        benchmark_names=tuple(suite.get_benchmark_names()),
        measurement_count=measurement_count,
        warmup_count=warmup_count,
        rows=cast(tuple[dict[str, JsonValue], ...], tuple(rows)),
        truncated=truncated,
        limitations=(
            (
                f"pyperf {'series' if request.projection == 'series' else 'rows'} were "
                f"truncated to {request.max_rows} entries.",
            )
            if truncated
            else ()
        ),
    )


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=PYPERF_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="pyperf benchmark suite is unsupported or invalid",
            caught=(OSError, ValueError, TypeError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
