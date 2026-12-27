from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from fractions import Fraction
from statistics import fmean
from typing import Any

from flameox.benchmark_samples import benchmark_series_identity
from flameox.canonical import canonical_identity_bytes
from flameox.providers.contracts import ProviderAnalysis


def _positive_measurement_total(
    raw_input: Any, row: Mapping[str, Any]
) -> tuple[Decimal, Fraction, int] | None:
    total = row.get("positive_sample_sum", row.get("sample_sum"))
    count = row.get("positive_sample_count", row.get("sample_count"))
    if (
        not isinstance(raw_input, str | int | float)
        or isinstance(raw_input, bool)
        or not isinstance(total, int | float)
        or not isinstance(count, int)
        or count <= 0
        or total <= 0
    ):
        return None
    try:
        input_value = Decimal(str(raw_input))
        projected_input = float(input_value)
        subtotal = Fraction(total) / row.get("sample_sum_denominator", 1)
    except (InvalidOperation, ValueError, OverflowError):
        return None
    if not math.isfinite(projected_input) or projected_input <= 0:
        return None
    return input_value, subtotal, count


def _project_axis(value: Decimal) -> int | float | str:
    if value == value.to_integral_value():
        return int(value)
    projected = float(value)
    return projected if Decimal(str(projected)) == value else str(value)


@dataclass(frozen=True, slots=True)
class _PowerLawFit:
    exponent: float
    coefficient: float
    r_squared: float


class _NoFit(StrEnum):
    INSUFFICIENT_POINTS = "fewer than two distinct positive input values"
    INDISTINGUISHABLE_INPUTS = "insufficient log-space input separation"
    NUMERIC_RANGE = "power-law coefficients exceed finite numeric range"

    def recovery(self, axis: str) -> str:
        if self is _NoFit.INSUFFICIENT_POINTS:
            return (
                f"Collect positive measurements at two or more distinct positive "
                f"{axis!r} values with the other dimensions fixed."
            )
        if self is _NoFit.INDISTINGUISHABLE_INPUTS:
            return f"Use more widely spaced positive {axis!r} values."
        return "Rescale the input or measurement units consistently and retry."


def _fit_power_law(points: Sequence[tuple[Decimal, float]]) -> _PowerLawFit | _NoFit:
    if len(points) < 2:
        return _NoFit.INSUFFICIENT_POINTS
    log_inputs = [math.log(point[0]) for point in points]
    mean_input = fmean(log_inputs)
    input_variance = math.fsum((value - mean_input) ** 2 for value in log_inputs)
    separation_floor = math.ulp(mean_input) ** 2 * len(log_inputs)
    if not math.isfinite(input_variance) or input_variance <= separation_floor:
        return _NoFit.INDISTINGUISHABLE_INPUTS
    # A rounded mean of identical logarithms can differ from each one by an ulp,
    # inventing variance and scoring a perfect constant prediction as zero.
    level = points[0][1]
    if all(measurement == level for _, measurement in points):
        return _PowerLawFit(0.0, level, 1.0)
    log_measurements = [math.log(point[1]) for point in points]
    mean_measurement = fmean(log_measurements)
    exponent = (
        math.fsum(
            (input_value - mean_input) * (measurement - mean_measurement)
            for input_value, measurement in zip(log_inputs, log_measurements, strict=True)
        )
        / input_variance
    )
    intercept = mean_measurement - exponent * mean_input
    residual_sum = math.fsum(
        (measurement - (intercept + exponent * input_value)) ** 2
        for input_value, measurement in zip(log_inputs, log_measurements, strict=True)
    )
    total_sum = math.fsum((measurement - mean_measurement) ** 2 for measurement in log_measurements)
    r_squared = 1.0 if total_sum == 0 else max(0.0, 1.0 - residual_sum / total_sum)
    try:
        coefficient = math.exp(intercept)
    except OverflowError:
        return _NoFit.NUMERIC_RANGE
    if coefficient <= 0 or not all(
        math.isfinite(value) for value in (coefficient, exponent, r_squared)
    ):
        return _NoFit.NUMERIC_RANGE
    return _PowerLawFit(exponent, coefficient, r_squared)


def scaling_projection(
    rows: Sequence[Mapping[str, Any]],
    arguments: Mapping[str, Any],
    *,
    provider_id: str,
    provider_version: str,
    max_rows: int,
) -> ProviderAnalysis:
    """Fit bounded log-log scaling estimates for declared benchmark dimensions."""

    input_dimension = str(arguments["input_dimension"])
    requested_metric = arguments.get("metric")
    series: dict[bytes, dict[Decimal, tuple[Fraction, int]]] = defaultdict(dict)
    identities: dict[bytes, dict[str, Any]] = {}
    omitted_measurements = 0
    for row in rows:
        if row.get("is_warmup") is True:
            continue
        benchmark = row.get("benchmark")
        unit = row.get("unit")
        if not isinstance(benchmark, str) or not isinstance(unit, str):
            continue
        if requested_metric is not None and benchmark != requested_metric:
            continue
        dimensions = row.get("dimensions")
        raw_input = dimensions.get(input_dimension) if isinstance(dimensions, Mapping) else None
        identity = benchmark_series_identity(row, input_dimension=input_dimension)
        key = canonical_identity_bytes(identity)
        identities[key] = identity
        point = _positive_measurement_total(raw_input, row)
        omitted_measurements += row["sample_count"]
        if point is None:
            continue
        input_value, subtotal, count = point
        omitted_measurements -= count
        prior_total, prior_count = series[key].get(input_value, (Fraction(0), 0))
        series[key][input_value] = prior_total + subtotal, prior_count + count

    output: list[dict[str, Any]] = []
    estimated = 0
    out_of_range_points = 0
    for key in sorted(identities):
        identity = identities[key]
        points: list[tuple[Decimal, float]] = []
        for axis, (total, count) in sorted(series[key].items()):
            try:
                mean = float(total / count)
            except OverflowError:
                out_of_range_points += 1
                continue
            points.append((axis, mean))
        fit = _fit_power_law(points)
        if isinstance(fit, _PowerLawFit):
            estimated += 1
            outcome: dict[str, Any] = {
                "status": "estimated",
                "reason": None,
                "exponent": fit.exponent,
                "coefficient": fit.coefficient,
                "r_squared": fit.r_squared,
            }
        else:
            outcome = {
                "status": "inconclusive",
                "reason": fit.value,
                "recovery": fit.recovery(input_dimension),
                "exponent": None,
                "coefficient": None,
                "r_squared": None,
            }
        output.append(
            {
                **identity,
                "input_dimension": input_dimension,
                "point_count": len(points),
                "input_min": _project_axis(points[0][0]) if points else None,
                "input_max": _project_axis(points[-1][0]) if points else None,
                **outcome,
            }
        )

    limitations = [
        "The log-log power-law fit describes observed benchmark means and does not prove "
        "asymptotic complexity or causality."
    ]
    if omitted_measurements:
        limitations.append(
            f"{omitted_measurements} measurement(s) lacked positive numeric "
            f"{input_dimension!r} and value pairs."
        )
    if out_of_range_points:
        limitations.append(
            f"{out_of_range_points} pooled coordinate mean(s) exceeded finite numeric range."
        )
    if not output and requested_metric is not None:
        limitations.append("No matching benchmark series. Select a measured metric or omit metric.")
    elif all(row["point_count"] < 2 for row in output):
        limitations.append(
            f"No benchmark series had two distinct positive numeric {input_dimension!r} values "
            "with representable means."
        )
    return ProviderAnalysis(
        provider_id=provider_id,
        provider_version=provider_version,
        blocks=[
            {
                "type": "metrics",
                "values": {
                    "scaling_status": "estimated" if estimated else "inconclusive",
                    "input_dimension": input_dimension,
                    "series_count": len(identities),
                    "estimated_series_count": estimated,
                    "inconclusive_series_count": len(identities) - estimated,
                },
            },
            {"type": "table", "rows": output[:max_rows]},
        ],
        rows_observed=len(output),
        complete=len(output) <= max_rows,
        limitations=limitations,
    )
