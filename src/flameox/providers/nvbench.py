from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from flameox.benchmark_samples import BenchmarkSampleSum
from flameox.canonical import canonical_identity_bytes, unique_json_object
from flameox.providers.benchmark_comparison import AggregateSeries, compare_series
from flameox.providers.benchmark_scaling import scaling_projection
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.source_files import NativeMember, NativeSource

NVBENCH_OPERATIONS = frozenset(
    {"summarize_benchmarks", "analyze_benchmark_scaling", "compare_benchmarks"}
)
_RESERVED_STATE_KEYS = frozenset({"device", "device_model", "type_config_index", "axis_types"})

_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_BENCHMARKS = 10_000
_MAX_STATES = 100_000
_MAX_SUMMARIES = 1_000
_MAX_SAMPLES = 1_000_000
_HINTS = {
    "file/sample_times": ("seconds", "sample_times"),
    "file/sample_freqs": ("hertz", "sample_freqs"),
}


@dataclass(slots=True)
class _NvbenchBundle:
    version: str
    rows: list[dict[str, Any]]
    measurement_count: int
    benchmark_names: set[str]
    counts: Counter[str]
    series: AggregateSeries
    sample_counts: Counter[bytes]


class NvbenchProvider:
    """Read an explicit NVBench JSON-bin directory."""

    def analyze(
        self,
        operation: str,
        sources: Sequence[NativeSource],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis | None:
        if operation not in NVBENCH_OPERATIONS:
            return None
        if not sources or any(source.format != "nvbench" for source in sources):
            return None
        selected = arguments.get("nvbench_series")
        offset = arguments.get("nvbench_offset") or 0
        skip = offset
        remaining = max_rows
        parsed = []
        for source in sources:
            bundle = self._read_bundle(
                source, operation=operation, max_rows=remaining, offset=skip, selected=selected
            )
            parsed.append(bundle)
            skip = max(
                0, skip - (bundle.counts[selected] if selected else bundle.measurement_count)
            )
            remaining -= len(bundle.rows)
        if operation == "compare_benchmarks":
            return compare_series(
                [bundle.series for bundle in parsed],
                arguments,
                max_rows=max_rows,
                provider_id="nvbench",
                provider_version=parsed[0].version,
            )
        if operation == "analyze_benchmark_scaling":
            return scaling_projection(
                [
                    {
                        **identity,
                        "sample_sum": total.numerator,
                        "sample_sum_denominator": total.denominator,
                        "sample_count": bundle.sample_counts[key],
                        "positive_sample_count": count,
                    }
                    for bundle in parsed
                    for key, (identity, total, count) in bundle.series.items()
                ],
                arguments,
                provider_id="nvbench",
                provider_version=parsed[0].version,
                max_rows=max_rows,
            )
        rows: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        for input_index, bundle in enumerate(parsed):
            counts.update(bundle.counts)
            rows.extend({"input_index": input_index, **row} for row in bundle.rows)
        observed = (counts[selected] if selected else counts.total()) - offset
        if arguments.get("nvbench_offset") is not None and observed <= 0:
            raise ProviderFailure(
                "INVALID_INPUT", "nvbench_offset is outside the selected samples."
            )
        next_offset = offset + len(rows) if len(rows) < observed else None
        return ProviderAnalysis(
            provider_id="nvbench",
            provider_version=parsed[0].version,
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "input_count": len(parsed),
                        "measurement_count": counts.total(),
                        "sample_counts": dict(counts),
                        "projected_sample_counts": dict(
                            Counter(row["benchmark"].rsplit(".", 1)[1] for row in rows)
                        ),
                        "nvbench_series": selected,
                        "nvbench_offset": offset,
                        "next_nvbench_offset": next_offset,
                        "benchmark_names": sorted(
                            {name for item in parsed for name in item.benchmark_names}
                        ),
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= len(rows),
            limitations=[
                "NVBench sample times and frequencies are provider measurements; device "
                "synchronization semantics come from NVBench."
            ],
        )

    @staticmethod
    def _read_bundle(  # noqa: C901 - bounded traversal mirrors the NVBench document hierarchy
        source: NativeSource,
        *,
        operation: str,
        max_rows: int | None,
        offset: int = 0,
        selected: str | None = None,
    ) -> _NvbenchBundle:
        if source.directory_members is None:
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT",
                "NVBench evidence must be the explicit JSON-bin directory so sidecars are bound.",
            )
        members = {member.relative_path: member for member in source.directory_members}
        json_files = [
            member
            for name, member in members.items()
            if "/" not in name and name.lower().endswith(".json")
        ]
        if len(json_files) != 1:
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT", "NVBench directory must contain exactly one root JSON file"
            )
        primary = json_files[0]
        if primary.size_bytes > _MAX_JSON_BYTES:
            raise ProviderFailure("LIMIT_EXCEEDED", "NVBench JSON exceeds 64 MiB")
        try:
            # Duplicate members would let parsers disagree about the declared sidecar or samples.
            document = json.loads(
                primary.read_verified(source.path),
                object_pairs_hook=unique_json_object,
            )
        except (ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "NVBench JSON is invalid") from error
        root = _object(document, "NVBench document")
        meta = _object(root.get("meta", {}), "NVBench metadata")
        versions = _object(meta.get("version", {}), "NVBench versions")
        json_version = _object(versions.get("json"), "NVBench JSON version")
        major = json_version.get("major")
        if (
            isinstance(major, bool)
            or not isinstance(major, (int, float))
            or (isinstance(major, float) and not major.is_integer())
        ):
            raise ProviderFailure("DECODE_FAILURE", "NVBench JSON schema major must be an integer")
        if major != 1:
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT", "Only NVBench JSON schema major 1 is supported"
            )
        native_version = _object(versions.get("nvbench", {}), "NVBench version")
        provider_version = native_version.get("string")
        if not isinstance(provider_version, str) or not provider_version:
            provider_version = ".".join(
                str(native_version.get(name, 0)) for name in ("major", "minor", "patch")
            )
        devices = _device_models(root.get("devices"))
        benchmarks = _array(root.get("benchmarks"), "benchmarks", maximum=_MAX_BENCHMARKS)
        rows: list[dict[str, Any]] = []
        series: AggregateSeries = {}
        sample_counts: Counter[bytes] = Counter()
        benchmark_names: set[str] = set()
        counts: Counter[str] = Counter()
        summary_only = operation == "summarize_benchmarks"
        scaling = operation == "analyze_benchmark_scaling"
        measurement_count = 0
        state_count = 0
        for benchmark_value in benchmarks:
            benchmark = _object(benchmark_value, "NVBench benchmark")
            benchmark_name = _text(benchmark.get("name"), "NVBench benchmark name")
            states = _array(benchmark.get("states", []), "states")
            state_count += len(states)
            if state_count > _MAX_STATES:
                raise ProviderFailure("LIMIT_EXCEEDED", "NVBench state count exceeds the limit")
            for state_value in states:
                state = _object(state_value, "NVBench state")
                skipped = state.get("is_skipped", False)
                if not isinstance(skipped, bool):
                    raise ProviderFailure("DECODE_FAILURE", "NVBench is_skipped must be boolean")
                if skipped:
                    continue
                dimensions = _state_dimensions(state, devices)
                summaries = _array(state.get("summaries", []), "summaries", maximum=_MAX_SUMMARIES)
                for summary_value in summaries:
                    summary = _object(summary_value, "NVBench summary")
                    hint = summary.get("hint")
                    if hint is not None and not isinstance(hint, str):
                        raise ProviderFailure("DECODE_FAILURE", "NVBench summary hint is invalid")
                    if isinstance(hint, str) and hint.startswith("file/") and hint not in _HINTS:
                        raise ProviderFailure(
                            "UNSUPPORTED_FORMAT", f"Unknown NVBench file hint: {hint}"
                        )
                    if hint not in _HINTS:
                        continue
                    filename, count = _sidecar_reference(summary)
                    sidecar = _admitted_sidecar(members, filename)
                    unit = _HINTS[hint][0]
                    series_name = _HINTS[hint][1]
                    metric_name = f"{benchmark_name}.{series_name}"
                    benchmark_names.add(metric_name)
                    identity = {
                        "benchmark": metric_name,
                        "unit": unit,
                        "dimensions": dimensions,
                    }
                    try:
                        key = canonical_identity_bytes(identity)
                    except ValueError as error:
                        raise ProviderFailure(
                            "DECODE_FAILURE", "NVBench state identity is invalid"
                        ) from error
                    measurement_count += count
                    if measurement_count > _MAX_SAMPLES:
                        raise ProviderFailure(
                            "LIMIT_EXCEEDED", "NVBench sample count exceeds the limit"
                        )
                    values = _sidecar_values(source.path, sidecar, count)
                    if summary_only:
                        start = counts[series_name] if selected else measurement_count - count
                        counts[series_name] += count
                        # Even skipped and over-limit values must pass sidecar validation.
                        for index, value in enumerate(values):
                            if (
                                (selected and selected != series_name)
                                or start + index < offset
                                or (max_rows is not None and len(rows) >= max_rows)
                            ):
                                continue
                            rows.append(
                                {
                                    **identity,
                                    "is_warmup": False,
                                    "value_int": None,
                                    "value_float": value,
                                    "value_index": index,
                                }
                            )
                        continue
                    _, total, seen = series.setdefault(key, (identity, 0, 0))
                    sample_counts[key] += count
                    subtotal = BenchmarkSampleSum()
                    for value in values:
                        if not scaling or value > 0:
                            subtotal.add(value)
                            seen += 1
                    series[key] = identity, total + subtotal.total(), seen
        return _NvbenchBundle(
            provider_version,
            rows,
            measurement_count,
            benchmark_names,
            counts,
            series,
            sample_counts,
        )


def _sidecar_reference(summary: Mapping[str, Any]) -> tuple[str, int]:
    data = summary.get("data")
    if not isinstance(data, list) or len(data) > 100:
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar metadata is invalid")
    fields: dict[str, tuple[Any, Any]] = {}
    for datum_value in data:
        datum = _object(datum_value, "NVBench summary datum")
        name = datum.get("name")
        if name in ("filename", "size"):
            if name in fields:
                raise ProviderFailure("DECODE_FAILURE", f"Duplicate NVBench sidecar {name}")
            fields[name] = datum.get("type"), datum.get("value")
    filename_type, filename = fields.get("filename", (None, None))
    size_type, raw_count = fields.get("size", (None, None))
    if filename_type != "string" or not isinstance(filename, str) or not filename:
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar filename is invalid")
    if (
        size_type != "int64"
        or not isinstance(raw_count, str)
        or not raw_count.isascii()
        or not raw_count.isdigit()
    ):
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar size is invalid")
    digits = raw_count.lstrip("0") or "0"
    maximum = str(_MAX_SAMPLES)
    if len(digits) > len(maximum) or (len(digits) == len(maximum) and digits > maximum):
        raise ProviderFailure("LIMIT_EXCEEDED", "NVBench sidecar sample count exceeds the limit")
    return filename, int(digits)


def _admitted_sidecar(members: Mapping[str, NativeMember], relative: str) -> NativeMember:
    path = Path(relative)
    if path.anchor or ".." in path.parts:
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar path escapes its bundle")
    member = members.get(path.as_posix())
    if member is None:
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar is absent from its bundle")
    return member


def _sidecar_values(root: Path, member: NativeMember, count: int) -> Iterator[float]:
    if member.size_bytes != count * 4:
        raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar size contradicts its metadata")
    for (value,) in struct.iter_unpack("<f", member.read_verified(root)):
        if not math.isfinite(value):
            raise ProviderFailure("DECODE_FAILURE", "NVBench sidecar contains a non-finite value")
        yield value


def _device_models(raw: object) -> dict[int, dict[str, Any]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ProviderFailure("DECODE_FAILURE", "NVBench devices must be an array")
    models = {}
    for item in raw:
        device = _object(item, "NVBench device")
        ordinal = device.get("id")
        if type(ordinal) is not int or ordinal < 0 or ordinal in models:
            raise ProviderFailure("DECODE_FAILURE", "Invalid or duplicate NVBench device id")
        model: dict[str, Any] = {"name": _text(device.get("name"), "NVBench device name")}
        if "sm_version" in device:
            sm_version = device["sm_version"]
            if type(sm_version) is not int or sm_version < 0:
                raise ProviderFailure("DECODE_FAILURE", "Invalid NVBench device SM version")
            model["sm_version"] = sm_version
        models[ordinal] = model
    return models


def _state_dimensions(
    state: Mapping[str, Any], devices: dict[int, dict[str, Any]] | None
) -> dict[str, Any]:
    dimensions = {
        "device": state.get("device"),
        "type_config_index": state.get("type_config_index"),
    }
    ordinal = state.get("device")
    if devices is not None and ordinal is not None:
        if type(ordinal) is not int or ordinal not in devices:
            raise ProviderFailure("DECODE_FAILURE", "NVBench state references an unknown device")
        dimensions["device_model"] = devices[ordinal]
    if "axis_values" in state:
        return {**dimensions, **_native_axes(state["axis_values"])}

    name = state.get("name")
    dimensions["state"] = name
    parsed_name = False
    if isinstance(name, str):
        components = [component.strip() for component in name.split(",") if component.strip()]
        parsed_name = bool(components)
        for component in components:
            key, separator, value = component.partition("=")
            if (
                separator
                and key
                and value
                and len(key) <= 120
                and len(value) <= 200
                and all(character.isalnum() or character in "._:/-" for character in key)
                and key not in _RESERVED_STATE_KEYS
                and key not in dimensions
            ):
                dimensions[key] = value
            else:
                parsed_name = False
    if parsed_name:
        dimensions.pop("state")
    return dimensions


def _array(value: object, name: str, *, maximum: int | None = None) -> list[Any]:
    if not isinstance(value, list):
        raise ProviderFailure("DECODE_FAILURE", f"NVBench {name} must be an array")
    if maximum is not None and len(value) > maximum:
        raise ProviderFailure("LIMIT_EXCEEDED", f"NVBench {name} exceed the limit")
    return value


def _native_axes(axes: object) -> dict[str, Any]:
    if axes is None:
        return {}
    if not isinstance(axes, list):
        raise ProviderFailure("DECODE_FAILURE", "NVBench axis_values must be an array or null")
    dimensions: dict[str, Any] = {}
    axis_types: dict[str, str] = {}
    for item in axes:
        axis = _object(item, "NVBench axis")
        name, kind, value = axis.get("name"), axis.get("type"), axis.get("value")
        if (
            not isinstance(name, str)
            or not name
            or kind not in ("int64", "float64", "string")
            or not isinstance(value, str)
        ):
            raise ProviderFailure("DECODE_FAILURE", "NVBench axis name, type or value is invalid")
        if kind == "int64" and not (
            re.fullmatch(r"-?[0-9]{1,19}", value) and -(2**63) <= int(value) < 2**63
        ):
            raise ProviderFailure("DECODE_FAILURE", "NVBench int64 axis value is invalid")
        if (
            kind == "float64"
            and value not in {"inf", "-inf", "nan", "-nan"}
            and not (
                re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value)
                and math.isfinite(float(value))
            )
        ):
            raise ProviderFailure("DECODE_FAILURE", "NVBench float64 axis value is invalid")
        # Escape the prefix itself so a user axis can never impersonate an escaped key.
        if name in _RESERVED_STATE_KEYS or name.startswith("axis."):
            name = f"axis.{name}"
        if name in axis_types:
            raise ProviderFailure("DECODE_FAILURE", "NVBench axis_values repeats an axis name")
        axis_types[name] = kind
        dimensions[name] = value
    if axis_types:
        dimensions["axis_types"] = axis_types
    return dimensions


def _object(value: object, subject: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be an object")
    return cast(dict[str, Any], value)


def _text(value: object, subject: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 500:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} is invalid")
    return value
