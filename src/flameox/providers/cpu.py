from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import pairwise
from typing import Any, cast

from flameox.canonical import unique_json_object
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.perf import rank_collapsed_stacks
from flameox.sample_sum import SampleSum
from flameox.source_files import NativeSource

_MAX_PROFILE_BYTES = 64 * 1024 * 1024
_MAX_FRAMES = 100_000
_MAX_SAMPLES = 1_000_000
_SPEEDSCOPE_DECIMAL_PLACES = {
    "nanoseconds": 9,
    "microseconds": 6,
    "milliseconds": 3,
    "seconds": 0,
}


class CpuProfileProvider:
    """Bounded readers for py-spy Speedscope and collapsed perf stacks."""

    def analyze(
        self,
        operation: str,
        source: NativeSource,
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis | None:
        if source.format == "py-spy":
            return self._speedscope(operation, source, arguments, max_rows=max_rows)
        if source.format == "perf" and operation == "rank_cpu_hotspots":
            with source.open_verified(verify_on_error=(ProviderFailure,)) as stream:
                return rank_collapsed_stacks(stream, max_rows=max_rows)
        return None

    @staticmethod
    def _speedscope(
        operation: str, source: NativeSource, arguments: Mapping[str, Any], *, max_rows: int
    ) -> ProviderAnalysis:
        normalized_frames, profiles = _read_speedscope(source)
        callers = (
            _SampledCallers(normalized_frames, arguments)
            if operation == "inspect_cpu_callers"
            else None
        )
        self_weights: defaultdict[int, SampleSum] = defaultdict(SampleSum)
        inclusive_weights: defaultdict[int, SampleSum] = defaultdict(SampleSum)
        sample_count = 0
        unresolved_sample_count = 0
        weight_units: set[str] = set()
        for profile_index, profile_value in enumerate(profiles):
            profile = _object(profile_value, "Speedscope sampled profile")
            if profile.get("type") != "sampled":
                raise ProviderFailure(
                    "UNSUPPORTED_FORMAT", "Only sampled Speedscope profiles are supported"
                )
            samples = profile.get("samples")
            weights = profile.get("weights")
            if not isinstance(samples, list) or (
                weights is not None and not isinstance(weights, list)
            ):
                raise ProviderFailure("DECODE_FAILURE", "Speedscope samples are invalid")
            if weights is not None and len(weights) != len(samples):
                raise ProviderFailure("DECODE_FAILURE", "Speedscope weights do not match samples")
            weight_unit, weight_scale = _speedscope_weight_unit(profile.get("unit", "none"))
            if weights is None and weight_scale is not None and samples:
                raise ProviderFailure(
                    "DECODE_FAILURE", "Time-weighted Speedscope samples require explicit weights"
                )
            weight_units.add(weight_unit)
            if len(weight_units) > 1:
                raise ProviderFailure(
                    "UNSUPPORTED_FORMAT",
                    "Speedscope CPU profiles cannot mix time weights with sample counts",
                )
            sample_count += len(samples)
            if sample_count > _MAX_SAMPLES:
                raise ProviderFailure("LIMIT_EXCEEDED", "Speedscope sample count exceeds the limit")
            for sample_index, stack_value in enumerate(samples):
                if not isinstance(stack_value, list):
                    raise ProviderFailure("DECODE_FAILURE", "Speedscope stack is invalid")
                weight = _sample_weight(
                    1 if weights is None else weights[sample_index], weight_scale
                )
                if not stack_value:
                    unresolved_sample_count += 1
                    continue
                stack = [_frame_index(value, len(normalized_frames)) for value in stack_value]
                self_weights[stack[-1]].add(weight)
                for frame_index in set(stack):
                    inclusive_weights[frame_index].add(weight)
                if callers is not None:
                    callers.add(profile_index, stack, weight)
        if not inclusive_weights:
            raise ProviderFailure(
                "DECODE_FAILURE", "Speedscope profile contains no resolved samples"
            )
        unit = next(iter(weight_units))
        exact_self = {index: self_weights[index].total() for index in inclusive_weights}
        rows = [
            {
                **normalized_frames[index],
                "self_weight": _project_weight(exact_self[index], unit),
                "inclusive_weight": _project_weight(inclusive_weights[index].total(), unit),
                "unit": unit,
            }
            for index in sorted(
                inclusive_weights,
                key=lambda i: (-exact_self[i], normalized_frames[i]["function"]),
            )
        ]
        limitations = [
            "Sample weights rank observed CPU stacks and do not prove causal optimization impact."
        ]
        if unresolved_sample_count:
            limitations.append(
                f"{unresolved_sample_count} of {sample_count} samples had no resolved Python "
                "frames and were excluded from frame aggregation."
            )
        metrics = {
            "frame_count": len(normalized_frames),
            "sample_count": sample_count,
            "weight_unit": unit,
        }
        if unresolved_sample_count:
            metrics["unresolved_sample_count"] = unresolved_sample_count
        if callers is not None:
            rows = callers.rows(unit)
            metrics["edge_count"] = len(rows)
            limitations.append(
                "Each edge is counted once per sampled stack, including recursive self-edges; "
                "sample counts and weights are not function invocation counts. "
                "Profiles remain separate."
            )
        return ProviderAnalysis(
            provider_id="py-spy-speedscope",
            provider_version="speedscope-1",
            blocks=[
                {
                    "type": "metrics",
                    "values": metrics,
                },
                {"type": "table", "rows": rows[:max_rows]},
            ],
            rows_observed=len(rows),
            complete=len(rows) <= max_rows,
            source_complete=unresolved_sample_count == 0,
            limitations=limitations,
        )


class _SampledCallers:
    def __init__(self, frames: list[dict[str, Any]], arguments: Mapping[str, Any]) -> None:
        self.frames = frames
        self.direction = arguments.get("direction", "both")
        function = arguments.get("function")
        self.matches = {
            index
            for index, frame in enumerate(frames)
            if function is None
            or function.casefold()
            in f"{frame['file']}:{frame['line']}:{frame['function']}".casefold()
        }
        self.weights: defaultdict[tuple[int, int, int], SampleSum] = defaultdict(SampleSum)
        self.samples: defaultdict[tuple[int, int, int], int] = defaultdict(int)

    def add(self, profile: int, stack: list[int], weight: int | float | Fraction) -> None:
        for caller, callee in set(pairwise(stack)):
            if self.direction == "callers":
                matches = callee in self.matches
            elif self.direction == "callees":
                matches = caller in self.matches
            else:
                matches = caller in self.matches or callee in self.matches
            if not matches:
                continue
            key = (profile, caller, callee)
            if key not in self.weights and len(self.weights) >= 100_000:
                raise ProviderFailure(
                    "LIMIT_EXCEEDED", "Speedscope caller edge count exceeds the limit"
                )
            self.weights[key].add(weight)
            self.samples[key] += 1

    def rows(self, unit: str) -> list[dict[str, Any]]:
        return [
            {
                "profile_index": profile,
                **{
                    f"caller_{field}": self.frames[caller][field]
                    for field in ("frame_index", "function", "file", "line", "column")
                },
                **{
                    f"callee_{field}": self.frames[callee][field]
                    for field in ("frame_index", "function", "file", "line", "column")
                },
                "sample_count": self.samples[(profile, caller, callee)],
                "weight": _project_weight(weight, unit),
                "unit": unit,
            }
            for (profile, caller, callee), weight in sorted(
                ((key, total.total()) for key, total in self.weights.items()),
                key=lambda item: (-item[1], item[0]),
            )
        ]


def _read_speedscope(source: NativeSource) -> tuple[list[dict[str, Any]], list[Any]]:
    if source.size_bytes > _MAX_PROFILE_BYTES:
        raise ProviderFailure("LIMIT_EXCEEDED", "py-spy profile exceeds 64 MiB")
    try:
        document = json.loads(
            source.read_verified(),
            parse_float=Decimal,
            object_pairs_hook=unique_json_object,
        )
    except (InvalidOperation, OSError, ValueError, RecursionError) as error:
        raise ProviderFailure("DECODE_FAILURE", "py-spy Speedscope profile is invalid") from error
    root = _object(document, "Speedscope profile")
    shared = _object(root.get("shared"), "Speedscope shared data")
    frames = shared.get("frames")
    profiles = root.get("profiles")
    if not isinstance(frames, list) or len(frames) > _MAX_FRAMES:
        raise ProviderFailure("LIMIT_EXCEEDED", "Speedscope frame count is invalid")
    if not isinstance(profiles, list) or not profiles:
        raise ProviderFailure("DECODE_FAILURE", "Speedscope profiles are missing")
    return [_frame(value, index) for index, value in enumerate(frames)], profiles


def _object(value: object, subject: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be an object")
    return cast(dict[str, Any], value)


def _speedscope_weight_unit(value: object) -> tuple[str, int | None]:
    if value == "bytes":
        raise ProviderFailure(
            "UNSUPPORTED_FORMAT",
            "Byte-weighted Speedscope profiles are not CPU hotspot evidence",
        )
    if value == "none":
        return "samples", None
    if isinstance(value, str) and value in _SPEEDSCOPE_DECIMAL_PLACES:
        return "seconds", _SPEEDSCOPE_DECIMAL_PLACES[value]
    raise ProviderFailure("DECODE_FAILURE", "Speedscope weight unit is invalid")


def _frame(value: object, index: int) -> dict[str, Any]:
    frame = _object(value, "Speedscope frame")
    name = frame.get("name")
    if not isinstance(name, str) or not name or len(name) > 2_000:
        raise ProviderFailure("DECODE_FAILURE", "Speedscope frame name is invalid")
    return {
        "frame_index": index,
        "function": name,
        "file": frame.get("file") if isinstance(frame.get("file"), str) else None,
        "line": frame.get("line") if type(frame.get("line")) is int else None,
        "column": frame.get("col") if type(frame.get("col")) is int else None,
    }


def _frame_index(value: object, frame_count: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < frame_count:
        raise ProviderFailure("DECODE_FAILURE", "Speedscope frame reference is invalid")
    return value


def _sample_weight(value: object, decimal_places: int | None) -> int | Fraction:
    if isinstance(value, bool) or not isinstance(value, int | Decimal) or value < 0:
        raise ProviderFailure("DECODE_FAILURE", "Speedscope sample weight is invalid")
    if decimal_places is None and isinstance(value, int):
        return value
    try:
        number = (
            float(value) if decimal_places is None else _weight_in_seconds(value, decimal_places)
        )
    except OverflowError as error:
        raise ProviderFailure("DECODE_FAILURE", "Speedscope weight is invalid") from error
    if not math.isfinite(number):
        raise ProviderFailure("DECODE_FAILURE", "Speedscope weight is invalid")
    if decimal_places is None and isinstance(value, Decimal) and value == value.to_integral_value():
        return Fraction(int(value))
    return Fraction(number)


def _weight_in_seconds(value: int | Decimal, decimal_places: int) -> float:
    if isinstance(value, int):
        return value / cast(int, 10**decimal_places)
    if not decimal_places:
        return float(value)
    # Format the exact coefficient and shift its exponent without applying the
    # Decimal context or constructing a denominator for extreme small values.
    coefficient, exponent = format(value, "e").split("e")
    return float(f"{coefficient}e{int(exponent) - decimal_places}")


def _project_weight(total: int | Fraction, unit: str) -> int | float:
    if isinstance(total, int):
        return total
    try:
        rounded = float(total)
    except OverflowError as error:
        raise ProviderFailure("LIMIT_EXCEEDED", "Speedscope weight total is too large") from error
    # Decimal-origin totals must fit the native finite range, including exact counts.
    if unit == "samples" and total.denominator == 1:
        return total.numerator
    return rounded
