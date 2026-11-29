from __future__ import annotations

import gzip
import io
import math
import sys
import zlib
from contextlib import ExitStack
from dataclasses import dataclass, field
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import pyperf
from pydantic import JsonValue

from flameox.benchmark_samples import BenchmarkSampleSum
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.input_file import open_verified_worker_input
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker
from flameox.workers.pyperf_contract import PYPERF_WORKER, PyperfWorkerRequest, PyperfWorkerResult

_DECODER_ERRORS = (OSError, ValueError, TypeError, EOFError, zlib.error)


def _normalized_value(value: int | float, unit: str) -> tuple[int | float, str]:
    if isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError("pyperf measurements must be finite numbers")
    if unit == "second":
        if isinstance(value, int):
            return value * 1_000_000_000, "ns"
        nanoseconds = Fraction(value) * 1_000_000_000
        if abs(nanoseconds) > Fraction(sys.float_info.max):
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
    input_dimension: str | None = None

    def add(self, value: int | float) -> None:
        self.total.add(value)
        self.count += 1
        self.positive_count += int(value > 0)

    def row(self, name: str, unit: str, loops: int, axis: str | None) -> dict[str, Any]:
        total = self.total.total()
        row: dict[str, Any] = {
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
        if self.input_dimension is not None and axis is not None:
            row["dimensions"] = {self.input_dimension: axis}
        return row


def _handle(request: PyperfWorkerRequest, _job_root: Path) -> PyperfWorkerResult:
    # Preserved payloads have no filename suffix. Select the native encoding from the bytes.
    with ExitStack() as inputs:
        raw = cast(
            io.BufferedReader,
            inputs.enter_context(
                open_verified_worker_input(request.source, verify_on_error=_DECODER_ERRORS)
            ),
        )
        stream = (
            inputs.enter_context(gzip.GzipFile(fileobj=raw, mode="rb"))
            if raw.peek(2)[:2] == b"\x1f\x8b"
            else raw
        )
        text = io.TextIOWrapper(stream, encoding="utf-8")
        # Preserve the raw stream for the verifier's final drain.
        inputs.callback(text.detach)
        suite = pyperf.BenchmarkSuite.load(text)
    rows: list[dict[str, Any]] = []
    series_rows: dict[tuple[str, str, int, str | None], _Series] = {}
    series_truncated = False
    measurement_count = 0
    warmup_count = 0
    for benchmark in suite.get_benchmarks():
        benchmark_name = benchmark.get_name()
        unit = benchmark.get_unit()
        for run_index, run in enumerate(benchmark.get_runs()):
            for value_index, (loops, value) in enumerate(run.warmups):
                warmup_count += 1
                normalized_value, normalized_unit = _normalized_value(value, unit)
                if request.projection == "samples" and len(rows) < request.max_rows:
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
            axis = None
            if request.input_dimension is not None:
                coordinate = run.get_metadata().get(request.input_dimension)
                if isinstance(coordinate, (str, float, int)) and not isinstance(coordinate, bool):
                    axis = str(coordinate)
            for value_index, value in enumerate(run.values):
                measurement_count += 1
                normalized_value, normalized_unit = _normalized_value(value, unit)
                if request.projection == "series":
                    if request.metric in {None, benchmark_name}:
                        key = (benchmark_name, normalized_unit, loops, axis)
                        aggregate = series_rows.get(key)
                        if aggregate is None:
                            if len(series_rows) >= request.max_rows:
                                series_truncated = True
                                continue
                            aggregate = series_rows[key] = _Series(
                                input_dimension=request.input_dimension
                            )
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
            caught=_DECODER_ERRORS,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
