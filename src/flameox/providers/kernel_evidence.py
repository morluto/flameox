from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import mean
from typing import Any, Literal, cast

from flameox.canonical import (
    canonical_identity_bytes,
    content_id,
    finite_json_float,
    unique_json_object,
)
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.kernel_verdicts import KernelContradictions
from flameox.source_files import NativeSource

_MAX_LINE_BYTES = 64 * 1024
_MAX_KERNEL_BYTES = 64 * 1024 * 1024
_MAX_KERNEL_ROWS = 100_000
_MAX_CASES = 100_000
_MAX_OUTPUTS_PER_CASE = 128
_MAX_METRICS_PER_OUTPUT = 32
_MAX_FAILURES_PER_OUTPUT = 32
_MAX_TRITON_REASON_EXAMPLES = 4
_MAX_TRITON_EVENTS = 100_000
_MAX_TRITON_CANDIDATES = 64


type _KernelValue = int | float | Literal["positive_infinity"] | None


@dataclass(frozen=True, slots=True)
class _KernelMeasurement:
    identity: dict[str, Any]
    value: _KernelValue
    status: str

    def changes_from(self, baseline: _KernelMeasurement) -> tuple[int | float | None, float | None]:
        value, previous = self.value, baseline.value
        if not isinstance(value, int | float) or not isinstance(previous, int | float):
            return None, None
        try:
            if isinstance(value, int) and isinstance(previous, int):
                return value - previous, value / previous if previous else None
            # Preserve native integer precision in mixed arithmetic until final projection.
            left, right = Fraction(value), Fraction(previous)
            delta = left - right
            projected = (
                delta.numerator
                if delta.denominator == 1 and (isinstance(value, int) or isinstance(previous, int))
                else float(delta)
            )
            return projected, float(left / right) if right else None
        except OverflowError as error:
            raise ProviderFailure(
                "LIMIT_EXCEEDED", "Kernel comparison exceeds finite numeric bounds"
            ) from error


class KernelEvidenceProvider:
    """Bounded typed readers for semantic validation and Triton autotune evidence."""

    def analyze(
        self,
        operation: str,
        sources: Sequence[NativeSource],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis | None:
        if not sources:
            return None
        if all(source.format == "kernel-validation" for source in sources):
            documents = [self._kernel_document(source) for source in sources]
            if operation == "compare_kernel_validation":
                return self._compare_kernel(documents, arguments, max_rows=max_rows)
            if operation == "inspect_kernel_validation" and len(documents) == 1:
                return self._summarize_kernel(documents[0], max_rows=max_rows)
        if operation != "inspect_triton_autotune" or len(sources) != 1:
            return None
        source = sources[0]
        if source.format == "triton":
            return self._triton(source, max_rows=max_rows)
        if source.format == "triton-cache":
            if source.directory_members is not None:
                return _triton_cache_directory(source, max_rows=max_rows)
            _check_triton_cache_size(source.size_bytes)
            return _triton_cache(source.read_verified(), max_rows=max_rows)
        return None

    @staticmethod
    def _kernel_document(source: NativeSource) -> dict[str, Any]:
        try:
            if source.size_bytes > _MAX_KERNEL_BYTES:
                raise ProviderFailure("LIMIT_EXCEEDED", "Kernel validation document exceeds 64 MiB")
            value = json.loads(
                source.read_verified(),
                object_pairs_hook=unique_json_object,
                parse_float=finite_json_float,
                parse_constant=finite_json_float,
            )
        except ProviderFailure:
            raise
        except (OSError, ValueError, RecursionError) as error:
            raise ProviderFailure(
                "DECODE_FAILURE", "Kernel validation document is invalid"
            ) from error
        document = _object(value, "kernel validation document")
        if document.get("schema_version") != "flameox.kernel-validation.v2":
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT",
                "Kernel validation schema must be flameox.kernel-validation.v2",
            )
        _status(document.get("status"), "Kernel validation status")
        _bounded_list(document.get("cases"), "cases", _MAX_CASES)
        if "coverage_complete" in document and not isinstance(document["coverage_complete"], bool):
            raise ProviderFailure(
                "DECODE_FAILURE", "Kernel validation coverage_complete must be a boolean"
            )
        document["limitations"] = [
            _text(item, "limitations")
            for item in _bounded_list(document.get("limitations", []), "limitations", 100)
        ]
        document.setdefault("coverage_complete", False)
        return document

    @staticmethod
    def _kernel_rows(
        document: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], KernelContradictions]:
        contradictions = KernelContradictions()
        rows: list[dict[str, Any]] = []

        def append(row: dict[str, Any]) -> None:
            if len(rows) >= _MAX_KERNEL_ROWS:
                raise ProviderFailure("LIMIT_EXCEEDED", "Kernel evidence row limit exceeded")
            rows.append(row)

        seen_cases: set[str] = set()
        for case_index, case_value in enumerate(cast(list[object], document["cases"])):
            case = _object(case_value, "kernel validation case")
            case_id = _text(case.get("case_id"), "case_id")
            if case_id in seen_cases:
                raise ProviderFailure("DECODE_FAILURE", "Kernel validation repeats a case_id")
            seen_cases.add(case_id)
            status = _status(case.get("status"), "case status")
            case_path = f"cases[{case_index}]"
            contradictions.check_child(
                f"{case_path}.status", document["status"], status, "document_pass"
            )
            outputs = _bounded_list(case.get("outputs"), "outputs", _MAX_OUTPUTS_PER_CASE)
            if not outputs:
                append(
                    {
                        "evidence_kind": "case",
                        "case_id": case_id,
                        "case_status": status,
                        "dimensions": _json_object(case.get("dimensions", {}), "dimensions"),
                        "seed": case.get("seed"),
                        "device": case.get("device"),
                    }
                )
            seen_outputs: set[bytes] = set()
            for output_index, output_value in enumerate(outputs):
                output = _object(output_value, "kernel validation output")
                output_name = _text(output.get("name"), "output name")
                output_status = _status(output.get("status"), "output status")
                output_path = f"{case_path}.outputs[{output_index}]"
                contradictions.check_child(
                    f"{output_path}.status", status, output_status, "case_pass"
                )
                output_dtype = _text(output.get("dtype"), "output dtype")
                shape = output.get("shape")
                if (
                    not isinstance(shape, list)
                    or len(shape) > 16
                    or any(
                        not isinstance(item, int) or isinstance(item, bool) or item < 0
                        for item in shape
                    )
                ):
                    raise ProviderFailure("DECODE_FAILURE", "Kernel output shape is invalid")
                metrics = _bounded_list(
                    output.get("metrics", []), "metrics", _MAX_METRICS_PER_OUTPUT
                )
                failures = _bounded_list(
                    output.get("representative_failures", []),
                    "representative_failures",
                    _MAX_FAILURES_PER_OUTPUT,
                )
                output_identity = canonical_identity_bytes(
                    {"name": output_name, "dtype": output_dtype, "shape": shape}
                )
                if output_identity in seen_outputs:
                    raise ProviderFailure(
                        "DECODE_FAILURE", "Kernel validation repeats an output identity"
                    )
                seen_outputs.add(output_identity)
                base = {
                    "case_id": case_id,
                    "case_status": status,
                    "dimensions": _json_object(case.get("dimensions", {}), "dimensions"),
                    "seed": case.get("seed"),
                    "device": case.get("device"),
                    "output": output_name,
                    "dtype": output_dtype,
                    "shape": shape,
                    "output_status": output_status,
                }
                if not metrics and not failures:
                    append({"evidence_kind": "output", **base})
                seen_metrics: set[bytes] = set()
                for metric_index, metric_value in enumerate(metrics):
                    metric = _object(metric_value, "kernel metric")
                    metric_status = _status(metric.get("status"), "metric status")
                    metric_name = _text(metric.get("name"), "metric name")
                    comparator = metric.get("comparator")
                    if comparator is not None and (
                        not isinstance(comparator, str) or comparator not in {"<=", ">="}
                    ):
                        raise ProviderFailure(
                            "DECODE_FAILURE", "Kernel metric comparator is invalid"
                        )
                    threshold = _finite_or_none(metric.get("threshold"), "threshold")
                    unit = _text(metric.get("unit"), "metric unit")
                    value = _metric_value(metric.get("value"))
                    status_path = f"{output_path}.metrics[{metric_index}].status"
                    contradictions.check_child(
                        status_path, output_status, metric_status, "output_pass"
                    )
                    contradictions.check_metric(
                        status_path, metric_status, value, comparator, threshold
                    )
                    metric_identity = canonical_identity_bytes(
                        {
                            "name": metric_name,
                            "comparator": comparator,
                            "threshold": _threshold_identity(threshold),
                            "unit": unit,
                        }
                    )
                    if metric_identity in seen_metrics:
                        raise ProviderFailure(
                            "DECODE_FAILURE", "Kernel validation repeats a metric identity"
                        )
                    seen_metrics.add(metric_identity)
                    append(
                        {
                            "evidence_kind": "measurement",
                            **base,
                            "metric": metric_name,
                            "value": value,
                            "comparator": comparator,
                            "threshold": threshold,
                            "unit": unit,
                            "metric_status": metric_status,
                            "limitation": metric.get("limitation"),
                        }
                    )
                for failure_index, failure_value in enumerate(failures):
                    failure = _json_object(failure_value, "kernel failure witness")
                    append(
                        {
                            "evidence_kind": "failure_witness",
                            **base,
                            "failure_index": failure_index,
                            "witness": failure,
                        }
                    )
        return rows, contradictions

    def _summarize_kernel(self, document: Mapping[str, Any], *, max_rows: int) -> ProviderAnalysis:
        rows, contradictions = self._kernel_rows(document)
        limitations = document["limitations"]
        if contradictions.count:
            limitations = [
                *limitations,
                "Producer verdicts contradict retained kernel-validation evidence; "
                "Flameox reports the derived status as inconclusive.",
            ]
        return ProviderAnalysis(
            provider_id="kernel-validation",
            provider_version="flameox.kernel-validation.v2",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "status": "inconclusive" if contradictions.count else document["status"],
                        "producer_status": document["status"],
                        "coverage_complete": document["coverage_complete"],
                        "case_count": len(cast(list[object], document["cases"])),
                        "producer": document.get("producer"),
                        "producer_version": document.get("producer_version"),
                        "consistency_failure_count": contradictions.count,
                        "consistency_failures": contradictions.examples,
                    },
                },
                {"type": "table", "rows": rows[:max_rows]},
            ],
            rows_observed=len(rows),
            complete=len(rows) <= max_rows,
            source_complete=document["coverage_complete"],
            limitations=limitations,
        )

    def _compare_kernel(
        self,
        documents: Sequence[Mapping[str, Any]],
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
    ) -> ProviderAnalysis:
        if len(documents) < 2:
            raise ProviderFailure(
                "INVALID_INPUT", "compare_kernel_validation requires at least 2 inputs"
            )
        baseline_index = int(arguments.get("baseline_index", 0))
        if baseline_index >= len(documents):
            raise ProviderFailure("INVALID_INPUT", "baseline_index does not select an input")
        requested_metric = arguments.get("metric")
        contradictions = KernelContradictions()
        series: list[dict[bytes, _KernelMeasurement]] = []
        for input_index, document in enumerate(documents):
            validated_rows, failures = self._kernel_rows(document)
            contradictions.include(input_index, failures)
            values: dict[bytes, _KernelMeasurement] = {}
            for row in validated_rows:
                if row["evidence_kind"] != "measurement":
                    continue
                identity = {
                    "case_id": str(row["case_id"]),
                    "dimensions": row["dimensions"],
                    "seed": row["seed"],
                    "device": row["device"],
                    "output": str(row["output"]),
                    "dtype": str(row["dtype"]),
                    "shape": row["shape"],
                    "metric": str(row["metric"]),
                    "comparator": row["comparator"],
                    "threshold": row["threshold"],
                    "unit": str(row["unit"]),
                }
                if requested_metric is not None and identity["metric"] != requested_metric:
                    continue
                key = canonical_identity_bytes(
                    {**identity, "threshold": _threshold_identity(row["threshold"])}
                )
                values[key] = _KernelMeasurement(identity, row["value"], row["metric_status"])
            series.append(values)
        common = set(series[baseline_index])
        for values in series:
            common.intersection_update(values)
        all_identities = set().union(*(set(values) for values in series))
        unmatched = all_identities.difference(common)
        rows: list[dict[str, Any]] = []
        unavailable_pairs = 0
        for key in sorted(common):
            baseline = series[baseline_index][key]
            for input_index, values in enumerate(series):
                if input_index == baseline_index:
                    continue
                candidate = values[key]
                delta, ratio = candidate.changes_from(baseline)
                if delta is None:
                    unavailable_pairs += 1
                if len(rows) >= max_rows:
                    continue
                rows.append(
                    {
                        **baseline.identity,
                        "baseline_index": baseline_index,
                        "candidate_index": input_index,
                        "baseline_value": baseline.value,
                        "candidate_value": candidate.value,
                        "delta": delta,
                        "ratio": ratio,
                        "baseline_status": baseline.status,
                        "candidate_status": candidate.status,
                    }
                )
        observed = len(common) * (len(series) - 1)
        incomplete_inputs = [i for i, doc in enumerate(documents) if not doc["coverage_complete"]]
        return ProviderAnalysis(
            provider_id="kernel-validation",
            provider_version="flameox.kernel-validation.v2",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "status": "inconclusive" if contradictions.count else "consistent",
                        "input_count": len(documents),
                        "incomplete_coverage_inputs": incomplete_inputs,
                        "compatible_metric_count": len(common),
                        "unmatched_identity_count": len(unmatched),
                        "consistency_failure_count": contradictions.count,
                        "consistency_failures": contradictions.examples,
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= max_rows,
            source_complete=not incomplete_inputs,
            limitations=[
                "Metric deltas compare declared validation outputs; they do not establish "
                "performance.",
                *(
                    [f"{unavailable_pairs} pair(s) lack two finite values for a delta or ratio."]
                    if unavailable_pairs
                    else []
                ),
                *(
                    ["Measurements absent from one or more inputs were not compared."]
                    if unmatched
                    else []
                ),
                *(
                    [
                        "One or more producer verdicts contradict retained numerical evidence; "
                        "declared comparison statuses remain visible."
                    ]
                    if contradictions.count
                    else []
                ),
            ],
        )

    @staticmethod
    def _triton(source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        rows: list[dict[str, Any]] = []
        observed = 0
        skipped = 0
        unavailable_count = 0
        incomplete_count = 0
        cache_hit_count = 0
        event_count = 0
        limitations: list[str] = []
        try:
            with source.open_verified() as stream:
                while raw := stream.readline(_MAX_LINE_BYTES + 1):
                    if len(raw) > _MAX_LINE_BYTES:
                        raise ProviderFailure(
                            "LIMIT_EXCEEDED", "Triton event line exceeds the byte limit"
                        )
                    if not raw.strip():
                        continue
                    if event_count >= _MAX_TRITON_EVENTS:
                        raise ProviderFailure(
                            "LIMIT_EXCEEDED", "Triton event count exceeds the limit"
                        )
                    event_count += 1
                    try:
                        event = _object(
                            json.loads(raw, object_pairs_hook=unique_json_object),
                            "Triton autotune event",
                        )
                        unavailable = event.get("listener_unavailable")
                        if unavailable is not None:
                            reason = _text(unavailable, "listener limitation")
                            if (
                                len(limitations) < _MAX_TRITON_REASON_EXAMPLES
                                and reason not in limitations
                            ):
                                limitations.append(reason)
                            unavailable_count += 1
                            continue
                        row, complete = _triton_row(event)
                    except (ValueError, RecursionError, ProviderFailure):
                        skipped += 1
                        continue
                    observed += 1
                    incomplete_count += int(not complete)
                    cache_hit_count += int(row["cache_hit"])
                    if len(rows) < max_rows:
                        rows.append(row)
        except OSError as error:
            raise ProviderFailure("DECODE_FAILURE", "Triton event stream is unreadable") from error
        if incomplete_count:
            limitations.append(
                f"{incomplete_count} selection(s) have incomplete candidate or timing evidence."
            )
        if skipped:
            limitations.append(f"{skipped} invalid Triton event(s) were omitted.")
        if unavailable_count:
            limitations.append(
                f"{unavailable_count} event(s) reported unavailable Triton listener evidence."
            )
        if not observed:
            raise ProviderFailure(
                "DECODE_FAILURE" if skipped else "UNSUPPORTED_FORMAT",
                "Triton event stream contains no usable autotune selections",
                details={
                    "invalid_event_count": skipped,
                    "unavailable_event_count": unavailable_count,
                    "limitations": limitations,
                },
            )
        return ProviderAnalysis(
            provider_id="triton-autotune",
            provider_version="listener-v2",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "selection_count": observed,
                        "cache_hit_count": cache_hit_count,
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed == len(rows),
            source_complete=not (skipped or unavailable_count or incomplete_count),
            limitations=limitations,
        )



_TRITON_CACHE_LIMITATIONS = (
    "Native cache records do not identify the function, device, tuning duration, "
    "or whether a later execution used a cache hit.",
    "Best configuration is derived using Triton's lexicographic timing comparison. "
    "It is not an independently observed execution or semantic validation.",
    "Timing values are preserved in producer order, not averaged as repetitions. "
    "Triton's default benchmark emits millisecond quantiles (0.5, 0.2, 0.8), "
    "but custom benchmark callbacks can change their meaning and units.",
)


@dataclass(frozen=True, slots=True)
class _TritonCache:
    key_digest: str
    rows: list[dict[str, Any]]
    best_index: int


def _triton_cache_directory(source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
    members = source.directory_members
    assert members is not None
    rows: list[dict[str, Any]] = []
    observed = 0
    caches = 0
    for member in members:
        if not member.relative_path.endswith(".autotune.json"):
            continue
        _check_triton_cache_size(member.size_bytes)
        cache = _read_triton_cache(member.read_verified(source.path), member.size_bytes)
        rows.extend(
            {**row, "cache_path": member.relative_path, "key_digest": cache.key_digest}
            for row in cache.rows[: max_rows - len(rows)]
        )
        observed += len(cache.rows)
        caches += 1
    if not caches:
        raise ProviderFailure("UNSUPPORTED_FORMAT", "No native Triton autotune caches were emitted")
    return ProviderAnalysis(
        provider_id="triton-autotune-cache",
        provider_version="configs-timings",
        blocks=[
            {"type": "metrics", "values": {"cache_count": caches, "candidate_count": observed}},
            {"type": "table", "rows": rows},
        ],
        rows_observed=observed,
        complete=observed <= len(rows),
        limitations=[
            *_TRITON_CACHE_LIMITATIONS,
            "The native bundle includes compilation artifacts; "
            "only autotune caches contribute analysis rows. Capture starts with "
            "a fresh cache, so its wall time includes compilation and tuning.",
        ],
    )


def _check_triton_cache_size(size_bytes: int) -> None:
    if size_bytes > _MAX_LINE_BYTES:
        raise ProviderFailure("LIMIT_EXCEEDED", "Triton cache exceeds 64 KiB")


def _triton_cache(payload: bytes, *, max_rows: int) -> ProviderAnalysis:
    cache = _read_triton_cache(payload, len(payload))
    return ProviderAnalysis(
        provider_id="triton-autotune-cache",
        provider_version="configs-timings",
        blocks=[
            {
                "type": "metrics",
                "values": {
                    "candidate_count": len(cache.rows),
                    "key_digest": cache.key_digest,
                    "derived_best_config_id": cache.rows[cache.best_index]["config_id"],
                    "derived_best_candidate_index": cache.best_index,
                },
            },
            {"type": "table", "rows": cache.rows[:max_rows]},
        ],
        rows_observed=len(cache.rows),
        complete=len(cache.rows) <= max_rows,
        limitations=list(_TRITON_CACHE_LIMITATIONS),
    )


def _read_triton_cache(payload: bytes, size_bytes: int) -> _TritonCache:
    _check_triton_cache_size(size_bytes)
    try:
        document = _object(
            json.loads(payload, object_pairs_hook=unique_json_object),
            "Triton cache",
        )
    except (OSError, ValueError, RecursionError) as error:
        raise ProviderFailure("DECODE_FAILURE", "Triton cache is unreadable") from error
    key = document.get("key")
    entries = document.get("configs_timings")
    if not isinstance(key, list) or not key:
        raise ProviderFailure("DECODE_FAILURE", "Triton cache key is missing")
    if not isinstance(entries, list) or not 1 <= len(entries) <= _MAX_TRITON_CANDIDATES:
        raise ProviderFailure("DECODE_FAILURE", "Triton cache candidates are invalid")
    try:
        key_digest = content_id(canonical_identity_bytes(key))
    except (ValueError, TypeError) as error:
        raise ProviderFailure("DECODE_FAILURE", "Triton cache key is invalid") from error
    rows: list[dict[str, Any]] = []
    ranks: list[list[int | float]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ProviderFailure("DECODE_FAILURE", "Triton cache candidate is invalid")
        config = _json_object(entry[0], "Triton cache config")
        values = entry[1] if isinstance(entry[1], list) else [entry[1]]
        if not 1 <= len(values) <= 32:
            raise ProviderFailure("DECODE_FAILURE", "Triton cache timing shape is invalid")
        timings: list[int | float] = []
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or (isinstance(value, float) and math.isnan(value))
                or value < 0
            ):
                raise ProviderFailure("DECODE_FAILURE", "Triton cache timing must be nonnegative")
            timings.append(value)
        ranks.append(timings)
        rows.append(
            {
                "candidate_index": index,
                "config": config,
                "config_id": content_id(canonical_identity_bytes(config)),
                "timing_values": [
                    "positive_infinity" if isinstance(value, float) and math.isinf(value) else value
                    for value in timings
                ],
            }
        )
    best = min(range(len(rows)), key=ranks.__getitem__)
    for index, row in enumerate(rows):
        row["derived_best"] = index == best
    return _TritonCache(key_digest, rows, best)


def _elapsed_ms(value: object, subject: str) -> int | float | None:
    elapsed = _finite_or_none(value, subject)
    if elapsed is not None and elapsed < 0:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be nonnegative")
    return elapsed


def _triton_row(event: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    candidates = event.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= _MAX_TRITON_CANDIDATES:
        raise ProviderFailure("DECODE_FAILURE", "Triton candidates are invalid")
    count = event.get("candidate_count", len(candidates))
    if type(count) is not int or count < len(candidates):
        raise ProviderFailure("DECODE_FAILURE", "Triton candidate count is invalid")
    candidates_truncated = count > len(candidates)
    if event.get("candidates_truncated", candidates_truncated) is not candidates_truncated:
        raise ProviderFailure("DECODE_FAILURE", "Triton candidate count and truncation disagree")
    timings_truncated = event.get("timings_truncated", False)
    if not isinstance(timings_truncated, bool):
        raise ProviderFailure("DECODE_FAILURE", "Triton timing truncation flag is invalid")

    normalized_candidates: list[dict[str, Any]] = []
    candidate_ids: set[str] = set()
    timings_complete = not timings_truncated
    for candidate_value in candidates:
        candidate = _object(candidate_value, "Triton candidate")
        config = _json_object(candidate.get("config"), "Triton candidate config")
        config_id = content_id(canonical_identity_bytes(config))
        if config_id in candidate_ids:
            raise ProviderFailure("DECODE_FAILURE", "Triton selection repeats a candidate")
        candidate_ids.add(config_id)
        timings = candidate.get("timings_ms")
        if not isinstance(timings, list) or not timings or len(timings) > 32:
            raise ProviderFailure("DECODE_FAILURE", "Triton candidate timings are invalid")
        measurements = [_elapsed_ms(value, "Triton timing") for value in timings]
        observed = [value for value in measurements if value is not None]
        candidate_complete = len(observed) == len(measurements) and not timings_truncated
        timings_complete = timings_complete and candidate_complete
        normalized_candidates.append(
            {
                "config_id": config_id,
                "config": config,
                "timings_ms": measurements,
                "mean_ms": mean(observed) if candidate_complete else None,
            }
        )
    winner = _json_object(event.get("winner"), "Triton winner")
    winner_id = content_id(canonical_identity_bytes(winner))
    if winner_id not in candidate_ids:
        raise ProviderFailure("DECODE_FAILURE", "Triton winner is absent from candidates")
    cache_hit = event.get("cache_hit")
    if not isinstance(cache_hit, bool):
        raise ProviderFailure("DECODE_FAILURE", "Triton cache_hit is invalid")
    duration = _elapsed_ms(event.get("duration_ms"), "Triton duration")
    if cache_hit and duration is not None:
        raise ProviderFailure("DECODE_FAILURE", "Triton cache hit reports a tuning duration")
    complete = not candidates_truncated and timings_complete and (cache_hit or duration is not None)
    return {
        "function_name": _text(event.get("function_name"), "Triton function name"),
        "key_digest": _digest(event.get("key_digest"), "Triton key digest"),
        "cache_hit": cache_hit,
        "duration_ms": duration,
        "winner_config_id": winner_id,
        "candidate_count": count,
        "candidates_truncated": candidates_truncated,
        "timings_truncated": timings_truncated,
        "candidates": normalized_candidates,
    }, complete


def _object(value: object, subject: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be an object")
    return cast(dict[str, Any], value)


def _json_object(value: object, subject: str) -> dict[str, Any]:
    result = _object(value, subject)
    try:
        return cast(dict[str, Any], json.loads(json.dumps(result, allow_nan=False)))
    except (TypeError, ValueError) as error:
        raise ProviderFailure(
            "DECODE_FAILURE", f"{subject} contains invalid JSON values"
        ) from error


def _text(value: object, subject: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 500:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} is invalid")
    return value


def _digest(value: object, subject: str) -> str:
    result = _text(value, subject)
    if re.fullmatch(r"sha256:[0-9a-f]{64}", result) is None:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} is invalid")
    return result


def _status(value: object, subject: str) -> str:
    if not isinstance(value, str) or value not in {"pass", "fail", "inconclusive", "unsupported"}:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} is invalid")
    return value


def _finite(value: object, subject: str) -> int | float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be finite")
    try:
        result = float(value)
    except OverflowError as error:
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be finite") from error
    if not math.isfinite(result):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be finite")
    return value


def _threshold_identity(value: int | float | None) -> int | float | None:
    # Equal bounds written in exponential and integer notation match even beyond 2**53.
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _finite_or_none(value: object, subject: str) -> int | float | None:
    return None if value is None else _finite(value, subject)


def _metric_value(value: object) -> _KernelValue:
    if value is None:
        return None
    payload = _object(value, "kernel metric value")
    if payload.get("kind") == "finite":
        return _finite(payload.get("value"), "kernel metric value")
    if payload == {"kind": "positive_infinity", "reason": "zero_mse_exact_agreement"}:
        return "positive_infinity"
    raise ProviderFailure("DECODE_FAILURE", "Kernel metric value is invalid")


def _bounded_list(value: object, subject: str, maximum: int) -> list[object]:
    if not isinstance(value, list):
        raise ProviderFailure("DECODE_FAILURE", f"{subject} must be an array")
    if len(value) > maximum:
        raise ProviderFailure("LIMIT_EXCEEDED", f"{subject} exceeds its bound")
    return value
