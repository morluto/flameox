from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from flameox.canonical import digest_model, sha256_id, unique_json_object
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.inference_comparison import compare_inference_metric, field_identities
from flameox.source_files import NativeSource

_VLLM_MAX_BYTES = 16 * 1024 * 1024
_SGLANG_MAX_BYTES = 1024 * 1024
_MOONCAKE_MAX_LINE_BYTES = 64 * 1024


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)


def _preserve_vllm_number(value: int | float) -> int | float:
    # Keep the existing float representation, including time-scale identities,
    # whenever it can represent the native measurement exactly.
    projected = float(value)
    return projected if projected == value else value


type _VllmMeasurement = Annotated[
    int | float, Field(ge=0, le=sys.float_info.max), AfterValidator(_preserve_vllm_number)
]


class _VllmMetrics(_Model):
    completed: int = Field(ge=0)
    total_input: int = Field(ge=0)
    total_output: int = Field(ge=0)
    request_throughput: _VllmMeasurement
    request_goodput: _VllmMeasurement | None = None
    output_throughput: _VllmMeasurement
    total_token_throughput: _VllmMeasurement

    @model_validator(mode="after")
    def numbers_are_finite(self) -> _VllmMetrics:
        for name, value in self:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{name} must contain only finite numbers")
        return self


class _VllmLatency(_Model):
    mean: _VllmMeasurement
    median: _VllmMeasurement
    std: _VllmMeasurement
    percentiles: list[list[int | float]]

    @field_validator("percentiles")
    @classmethod
    def distinct_percentiles(cls, pairs: list[list[int | float]]) -> list[list[int | float]]:
        by_rank: dict[int | float, list[int | float]] = {}
        for pair in pairs:
            if len(pair) != 2 or not 0 <= pair[0] <= 100 or not 0 <= pair[1] <= sys.float_info.max:
                raise ValueError("percentiles must contain a rank from 0 to 100 and a value >= 0")
            if by_rank.setdefault(pair[0], pair)[1] != pair[1]:
                raise ValueError("a percentile rank has conflicting values for the same metric")
        return list(by_rank.values())


_VLLM_LATENCIES = {
    "ttft": "time_to_first_token",
    "tpot": "time_per_output_token",
    "itl": "inter_token_latency",
    "e2el": "end_to_end_latency",
}
_VLLM_FLAT_LATENCIES = {
    **_VLLM_LATENCIES,
    "client_queue_time": "client_queue_time",
    "e2el_including_client_queue": "end_to_end_latency_including_client_queue",
}


def _vllm_latencies(raw: dict[str, Any], *, flat: bool) -> dict[str, _VllmLatency]:
    """bench serve selects entire families and names percentile ranks in flat keys."""
    ranks: dict[str, list[list[Any]]] = {}
    if flat:
        for key, value in raw.items():
            # bench serve uses str(float) for fractional ranks, including e.g. 1e-05.
            match = re.fullmatch(r"p([0-9]+(?:\.[0-9]+)?(?:e-[0-9]+)?)_([a-z0-9_]+)_ms", key)
            if match and match[2] in _VLLM_FLAT_LATENCIES:
                rank = float(match[1])
                if rank == 0 and "e-" in match[1]:
                    raise ValueError("Unrepresentable vLLM percentile rank")
                ranks.setdefault(match[2], []).append([rank, value])
    families = {}
    for family in _VLLM_FLAT_LATENCIES if flat else _VLLM_LATENCIES:
        stats = {
            stat: raw[key]
            for stat in ("mean", "median", "std")
            if (key := f"{stat}_{family}_ms") in raw
        }
        pairs = raw.get(f"percentiles_{family}_ms", [])
        if not isinstance(pairs, list):
            raise ValueError("Invalid vLLM percentile array")
        if flat and not stats and not pairs and family not in ranks:
            continue
        families[family] = _VllmLatency.model_validate(
            {**stats, "percentiles": [*pairs, *ranks.get(family, [])]}
        )
    if not families:
        raise ValueError("No vLLM latency metrics")
    return families


class _VllmDocument(_Model):
    metrics: _VllmMetrics
    successful_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    total_requests: int = Field(ge=0)
    actual_duration: _VllmMeasurement
    time_scale: _VllmMeasurement = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def counts_match(self) -> _VllmDocument:
        if self.successful_requests + self.failed_requests != self.total_requests:
            raise ValueError("successful and failed request counts do not match total_requests")
        if self.successful_requests != self.metrics.completed:
            raise ValueError("successful_requests does not match metrics.completed")
        return self


def _observed_scalars(payload: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    for name in names:
        value = payload.get(name)
        is_text = isinstance(value, str) and bool(value) and len(value) <= 4_096
        is_number = (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and (isinstance(value, int) or math.isfinite(value))
        )
        if is_text and isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ProviderFailure(
                    "DECODE_FAILURE", "Inference identity text is invalid."
                ) from error
        if is_text or is_number:
            observed[name] = value
    return observed


_SGLANG_REQUIRED = {"duration", "completed", "total_input_tokens", "total_output_tokens"}
_SGLANG_COUNTS = {"completed", "num_prompts", "total_input_tokens", "total_output_tokens"}
_SGLANG_SCALARS = {
    *_SGLANG_REQUIRED,
    "num_prompts",
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "total_throughput",
    "accept_length",
    "concurrency",
    *{
        f"{stat}_{family}_ms"
        for family in ("e2e_latency", "ttft", "tpot", "itl")
        for stat in ("mean", "median", "std", "p90", "p95", "p99")
    },
}
_SENSITIVE_SGLANG_FIELDS = {
    "input_lens",
    "output_lens",
    "ttfts",
    "itls",
    "generated_texts",
    "errors",
}


class InferenceExportProvider:
    """Bounded offline readers that never project prompts, generations, or endpoints."""

    def analyze(
        self,
        operation: str,
        sources: Sequence[NativeSource],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis | None:
        default_metrics = {
            "vllm-benchmark": "vllm.request_throughput",
            "sglang-benchmark": "sglang.request_throughput",
            "mooncake-trace": "input_length",
        }
        if operation not in {"summarize_inference", "compare_inference"} or not sources:
            return None
        if any(source.format not in default_metrics for source in sources):
            return None
        if operation == "summarize_inference":
            if len(sources) != 1:
                raise ProviderFailure("INVALID_INPUT", "summarize_inference accepts one input")
            return self._summary(sources[0], max_rows=max_rows)
        if any(source.format != sources[0].format for source in sources):
            raise ProviderFailure(
                "INVALID_INPUT", "compare_inference requires one compatible export format"
            )
        analyses = [self._summary(source, max_rows=max_rows) for source in sources]
        if any(not analysis.source_complete for analysis in analyses):
            raise ProviderFailure(
                "INVALID_INPUT",
                "Cannot compare empty or incomplete request populations. "
                "Use summarize_inference to inspect each export.",
            )
        return compare_inference_metric(
            analyses,
            arguments,
            metric=str(arguments.get("metric") or default_metrics[sources[0].format]),
            metric_values=self._values,
            max_rows=max_rows,
            measurement_scope="Comparisons use arithmetic means of prompt-free normalized metrics.",
        )

    def _summary(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        if source.format == "vllm-benchmark":
            analysis = self._vllm(source, max_rows=max_rows)
        elif source.format == "sglang-benchmark":
            analysis = self._sglang(source, max_rows=max_rows)
        else:
            return self._mooncake(source, max_rows=max_rows)
        if not analysis.source_complete:
            analysis.limitations.append(
                "Empty or incomplete request population. Metrics are diagnostic only."
            )
        return analysis

    @staticmethod
    def _normalize_vllm(payload: dict[str, Any]) -> dict[str, Any]:
        if "metrics" in payload:
            return payload
        completed = payload.get("completed")
        if type(completed) is not int:
            raise ValueError("expected a completed request count")
        if "failed" in payload:
            failed = payload["failed"]
            if type(failed) is not int:
                raise ValueError("expected a failed request count")
            total_requests = completed + failed
        else:
            total_requests = payload.get("num_prompts", completed)
            if type(total_requests) is not int:
                raise ValueError("expected a prompt count")
            failed = total_requests - completed
        metrics = dict(payload)
        metrics.setdefault("total_input", metrics.get("total_input_tokens"))
        metrics.setdefault("total_output", metrics.get("total_output_tokens"))
        return {
            "metrics": metrics,
            "successful_requests": completed,
            "failed_requests": failed,
            "total_requests": total_requests,
            "actual_duration": payload.get("duration"),
            "time_scale": 1.0,
        }

    def _vllm(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        try:
            if source.size_bytes > _VLLM_MAX_BYTES:
                raise ValueError("vLLM benchmark exceeds its document-size bound")
            payload = json.loads(source.read_verified(), object_pairs_hook=unique_json_object)
            if not isinstance(payload, dict):
                raise ValueError("vLLM benchmark must be a JSON object")
            normalized = self._normalize_vllm(payload)
            document = _VllmDocument.model_validate(normalized)
            latencies = _vllm_latencies(normalized["metrics"], flat="metrics" not in payload)
            planned = payload.get("num_prompts", document.total_requests)
            if type(planned) is not int or planned < 0:
                raise ValueError("expected a nonnegative prompt count")
        except (ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "Invalid vLLM benchmark export") from error
        metrics = document.metrics
        observed = _observed_scalars(
            payload,
            (
                "model",
                "model_id",
                "tokenizer_id",
                "served_model_name",
                "tokenizer",
                "backend",
                "dataset_name",
                "request_rate",
                "max_concurrency",
                "num_prompts",
            ),
        )
        system: dict[str, Any] = {
            key: observed[key] for key in ("model", "tokenizer", "backend") if key in observed
        }
        for key, alias in (
            ("model", "model_id"),
            ("model", "served_model_name"),
            ("tokenizer", "tokenizer_id"),
        ):
            if alias in observed:
                system.setdefault(key, observed[alias])
        workload: dict[str, Any] = {
            "total_requests": document.total_requests,
            "total_input_tokens": metrics.total_input,
            "total_output_tokens": metrics.total_output,
            "time_scale": document.time_scale,
            **{
                name: observed[name]
                for name in ("dataset_name", "request_rate", "max_concurrency", "num_prompts")
                if name in observed
            },
        }
        comparison_identity, unavailable = field_identities(
            {
                "system": (system, ("model", "tokenizer", "backend")),
                "workload": (
                    workload,
                    (
                        "total_requests",
                        "total_input_tokens",
                        "total_output_tokens",
                        "time_scale",
                        "dataset_name",
                        "request_rate",
                        "max_concurrency",
                        "num_prompts",
                    ),
                ),
            }
        )
        rows: list[dict[str, Any]] = []

        def add(name: str, value: int | float | None, unit: str, aggregation: str) -> None:
            if value is not None:
                rows.append(
                    {
                        "name": name,
                        "value": value,
                        "unit": unit,
                        "aggregation": aggregation,
                    }
                )

        add("vllm.request_throughput", metrics.request_throughput, "requests/sec", "aggregate")
        add("vllm.request_goodput", metrics.request_goodput, "requests/sec", "aggregate")
        add("vllm.output_throughput", metrics.output_throughput, "tokens/sec", "aggregate")
        add(
            "vllm.total_token_throughput",
            metrics.total_token_throughput,
            "tokens/sec",
            "aggregate",
        )
        add("vllm.total_input_tokens", metrics.total_input, "tokens", "sum")
        add("vllm.total_output_tokens", metrics.total_output, "tokens", "sum")
        add("vllm.completed_requests", document.successful_requests, "requests", "count")
        add("vllm.failed_requests", document.failed_requests, "requests", "count")
        add("vllm.total_requests", document.total_requests, "requests", "count")
        add("vllm.duration_seconds", document.actual_duration, "s", "aggregate")
        for short_name, latency in latencies.items():
            long_name = _VLLM_FLAT_LATENCIES[short_name]
            add(f"vllm.{long_name}.mean_ms", latency.mean, "ms", "mean")
            add(f"vllm.{long_name}.median_ms", latency.median, "ms", "median")
            add(f"vllm.{long_name}.std_ms", latency.std, "ms", "std")
            for rank_value, metric_value in latency.percentiles:
                rank = float(rank_value)
                label = str(int(rank)) if rank.is_integer() else str(rank)
                add(
                    f"vllm.{long_name}.p{label}_ms",
                    metric_value,
                    "ms",
                    "percentile",
                )
        returned = rows[:max_rows]
        complete = (
            metrics.completed > 0 and metrics.completed == planned and not document.failed_requests
        )
        return ProviderAnalysis(
            provider_id="vllm-benchmark",
            provider_version="aggregate-v1",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "successful_requests": document.successful_requests,
                        "failed_requests": document.failed_requests,
                        "total_requests": document.total_requests,
                        "planned_requests": payload.get("num_prompts"),
                        "measurement_count": len(rows),
                        "comparison_identity": comparison_identity,
                        "comparison_identity_unavailable": unavailable,
                    },
                },
                {"type": "table", "rows": returned},
            ],
            rows_observed=len(rows),
            complete=len(rows) <= max_rows,
            source_complete=complete,
            limitations=["Raw prompts, generations, errors, and server endpoints are excluded."],
        )

    def _sglang(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        try:
            if source.size_bytes > _SGLANG_MAX_BYTES:
                raise ValueError("SGLang export exceeds its document-size bound")
            document = source.read_verified().decode()
            lines = [line for line in document.split("\n") if line.strip(" \t\r")]
            if len(lines) != 1:
                raise ValueError("SGLang export must contain one aggregate JSONL record")
            payload = json.loads(lines[0], object_pairs_hook=unique_json_object)
            if not isinstance(payload, dict) or not _SGLANG_REQUIRED.issubset(payload):
                raise ValueError("SGLang aggregate fields are missing")
            # Server metadata is opaque and may contain private configuration.
            if isinstance(payload.get("server_info"), dict):
                del payload["server_info"]
            if payload.get("accept_length") is None:
                payload.pop("accept_length", None)
            if payload.get("request_rate") == math.inf:
                payload["request_rate"] = "inf"
            if _SENSITIVE_SGLANG_FIELDS.intersection(payload) or any(
                isinstance(value, list | dict) for value in payload.values()
            ):
                raise ValueError("SGLang detailed output is not accepted")
            selected = {key: payload[key] for key in _SGLANG_SCALARS.intersection(payload)}
            if any(
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or value < 0
                or (name in _SGLANG_COUNTS and not isinstance(value, int))
                or (name not in _SGLANG_COUNTS and not value <= sys.float_info.max)
                for name, value in selected.items()
            ):
                raise ValueError("SGLang metrics must be finite non-negative numbers")
            if "num_prompts" in selected and selected["completed"] > selected["num_prompts"]:
                raise ValueError("SGLang completed count exceeds num_prompts")
        except (ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "Invalid aggregate SGLang export") from error
        rows = [self._sglang_row(name, selected[name]) for name in sorted(selected)]
        observed = _observed_scalars(
            payload,
            (
                "model",
                "tokenizer",
                "backend",
                "dataset_name",
                "request_rate",
                "max_concurrency",
            ),
        )
        comparison_identity, unavailable = field_identities(
            {
                "system": (observed, ("model", "tokenizer", "backend")),
                "workload": (
                    {**observed, **selected},
                    (
                        "completed",
                        "num_prompts",
                        "total_input_tokens",
                        "total_output_tokens",
                        "dataset_name",
                        "request_rate",
                        "max_concurrency",
                    ),
                ),
            }
        )
        completed = selected["completed"]
        complete = completed > 0 and completed == selected.get("num_prompts", completed)
        return ProviderAnalysis(
            provider_id="sglang-benchmark",
            provider_version="aggregate-v2",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "completed_requests": int(selected["completed"]),
                        "measurement_count": len(rows),
                        "comparison_identity": comparison_identity,
                        "comparison_identity_unavailable": unavailable,
                    },
                },
                {"type": "table", "rows": rows[:max_rows]},
            ],
            rows_observed=len(rows),
            complete=len(rows) <= max_rows,
            source_complete=complete,
            limitations=["Detailed SGLang output is rejected to exclude prompts and generations."],
        )

    @staticmethod
    def _sglang_row(name: str, value: int | float) -> dict[str, Any]:
        if name == "duration":
            unit, aggregation = "s", "aggregate"
        elif name in {"completed", "num_prompts"}:
            unit, aggregation = "requests", "count"
        elif name in {"total_input_tokens", "total_output_tokens"}:
            unit, aggregation = "tokens", "sum"
        elif "throughput" in name:
            unit = "requests/sec" if name == "request_throughput" else "tokens/sec"
            aggregation = "rate"
        elif name == "accept_length":
            unit, aggregation = "tokens", "mean"
        elif name == "concurrency":
            unit, aggregation = "dimensionless", "mean"
        else:
            unit = "ms"
            aggregation = (
                "percentile" if name.startswith(("p90_", "p95_", "p99_")) else name.split("_", 1)[0]
            )
        return {
            "name": f"sglang.{name}",
            "value": value,
            "unit": unit,
            "aggregation": aggregation,
        }

    def _mooncake(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        rows: list[dict[str, Any]] = []
        limitations: list[str] = []
        observed = 0
        timestamp_regressions = 0
        previous_timestamp: int | None = None
        first_timestamp: int | None = None
        max_input_length = 0
        max_output_length = 0
        workload_digest = hashlib.sha256()
        try:
            with source.open_verified() as stream:
                for line_index, raw in enumerate(
                    iter(lambda: stream.readline(_MOONCAKE_MAX_LINE_BYTES + 1), b"")
                ):
                    if len(raw) > _MOONCAKE_MAX_LINE_BYTES:
                        raise ValueError("Mooncake trace line exceeds its byte bound")
                    if not raw.strip():
                        continue
                    payload = json.loads(raw, object_pairs_hook=unique_json_object)
                    row = self._mooncake_row(payload, line_index)
                    if first_timestamp is None:
                        first_timestamp = int(row["timestamp_ms"])
                    if previous_timestamp is not None and row["timestamp_ms"] < previous_timestamp:
                        if timestamp_regressions == 0:
                            limitations.append(
                                f"The first timestamp regression occurs at line index {line_index}."
                            )
                        timestamp_regressions += 1
                    previous_timestamp = int(row["timestamp_ms"])
                    observed += 1
                    max_input_length = max(max_input_length, int(row["input_length"]))
                    max_output_length = max(max_output_length, int(row["output_length"]))
                    workload_digest.update(
                        digest_model(
                            [
                                row["timestamp_ms"],
                                row["input_length"],
                                row["output_length"],
                                payload.get("hash_ids", []),
                            ],
                            projection="flameox.mooncake.request/v2",
                        ).encode("ascii")
                        + b"\n"
                    )
                    if len(rows) < max_rows:
                        rows.append(row)
        except (ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "Invalid Mooncake request trace") from error
        if observed == 0:
            raise ProviderFailure("DECODE_FAILURE", "Mooncake request trace is empty")
        if first_timestamp != 0:
            limitations.append("The first request timestamp is not zero milliseconds.")
        if observed > max_rows:
            limitations.append("Mooncake requests were truncated by the declared row bound.")
        return ProviderAnalysis(
            provider_id="mooncake-trace",
            provider_version="request-trace-v3",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "request_count": observed,
                        "timestamp_regressions": timestamp_regressions,
                        "max_input_length": max_input_length,
                        "max_output_length": max_output_length,
                        "comparison_identity": {"workload": sha256_id(workload_digest.hexdigest())},
                        "comparison_identity_unavailable": ["system"],
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= max_rows,
            limitations=[
                *limitations,
                "Prompts, tools, payloads, and prefix hash values are excluded.",
            ],
        )

    @staticmethod
    def _mooncake_row(payload: Any, line_index: int) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Mooncake trace rows must be JSON objects")
        values = [payload.get(name) for name in ("timestamp", "input_length", "output_length")]
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values
        ):
            raise ValueError(
                "Mooncake trace timing and length fields must be non-negative integers"
            )
        hash_ids = payload.get("hash_ids", [])
        if not isinstance(hash_ids, list) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in hash_ids
        ):
            raise ValueError("Mooncake hash_ids must be non-negative integers")
        return {
            "line_index": line_index,
            "timestamp_ms": values[0],
            "input_length": values[1],
            "output_length": values[2],
            "prefix_hash_count": len(hash_ids),
        }

    @staticmethod
    def _values(analysis: ProviderAnalysis, metric: str) -> list[int | float]:
        rows = analysis.blocks[-1].get("rows")
        if not isinstance(rows, list):
            return []
        values: list[int | float] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if analysis.provider_id == "mooncake-trace":
                if metric not in {
                    "timestamp_ms",
                    "input_length",
                    "output_length",
                    "prefix_hash_count",
                }:
                    continue
                value = row.get(metric)
            elif row.get("name") == metric:
                value = row.get("value")
            else:
                continue
            if isinstance(value, int | float) and not isinstance(value, bool):
                values.append(value)
        return values
