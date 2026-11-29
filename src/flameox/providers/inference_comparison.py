from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal, TypedDict

from flameox.canonical import canonical_bytes, digest_model
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure

type Compatibility = Literal["compatible", "partial", "heterogeneous"]


def field_identities(
    groups: Mapping[str, tuple[Mapping[str, Any], Sequence[str]]],
) -> tuple[dict[str, str], list[str]]:
    """Digest identity fields independently so absent metadata remains distinguishable."""
    identity: dict[str, str] = {}
    unavailable: list[str] = []
    for group, (values, fields) in groups.items():
        for field in fields:
            name = f"{group}.{field}"
            if field not in values:
                unavailable.append(name)
                continue
            identity[name] = digest_model(
                {field: values[field]}, projection=f"flameox.inference.{name}/v1"
            )
    return identity, unavailable


def comparison_identity(analysis: ProviderAnalysis) -> tuple[dict[str, Any], set[str]]:
    metrics = analysis.blocks[0].get("values", {}) if analysis.blocks else {}
    if not isinstance(metrics, dict):
        return {}, {"system", "workload"}
    identity = metrics.get("comparison_identity", {})
    unavailable = metrics.get("comparison_identity_unavailable", [])
    return (
        dict(identity) if isinstance(identity, dict) else {},
        {str(field) for field in unavailable if isinstance(field, str)}
        if isinstance(unavailable, list)
        else {"system", "workload"},
    )


class _CompatibilityReport(TypedDict):
    compatibility: Compatibility
    identity_differences: dict[str, list[Any | None]]
    identity_unavailable: list[str]


def _assess(observed: Sequence[tuple[dict[str, Any], set[str]]]) -> _CompatibilityReport:
    fields = set().union(*(set(identity) | unavailable for identity, unavailable in observed))
    differences: dict[str, list[Any | None]] = {}
    unavailable_fields: set[str] = set()
    for field in sorted(fields):
        values = [identity.get(field) for identity, _unavailable in observed]
        present = [value for value in values if value is not None]
        if len(present) != len(values):
            unavailable_fields.add(field)
        if len({canonical_bytes(value) for value in present}) > 1:
            differences[field] = values

    compatibility: Compatibility = (
        "heterogeneous" if differences else "partial" if unavailable_fields else "compatible"
    )
    return {
        "compatibility": compatibility,
        "identity_differences": differences,
        "identity_unavailable": sorted(unavailable_fields),
    }


def mean_ratios(
    series: Sequence[Sequence[int | float]], baseline_index: int
) -> list[tuple[int | float, float | None]]:
    """Round only the final projections so a small nonzero mean remains a valid divisor."""
    try:
        # Comparisons admit native numbers in the finite float range. The range
        # check never substitutes the rounded value into the arithmetic.
        if any(not math.isfinite(value) for values in series for value in values):
            raise ProviderFailure(
                "LIMIT_EXCEEDED", "Inference metric exceeds the finite numeric range"
            )
        means = [sum(map(Fraction, values), Fraction()) / len(values) for values in series]
        baseline = means[baseline_index]
        return [
            (
                mean.numerator
                if mean.denominator == 1 and all(isinstance(value, int) for value in values)
                else float(mean),
                float(mean / baseline) if baseline else None,
            )
            for mean, values in zip(means, series, strict=True)
        ]
    except OverflowError as error:
        raise ProviderFailure(
            "LIMIT_EXCEEDED", "Inference comparison exceeds the finite numeric range"
        ) from error


def compare_inference_metric(
    analyses: Sequence[ProviderAnalysis],
    arguments: Mapping[str, Any],
    *,
    metric: str,
    metric_values: Callable[[ProviderAnalysis, str], list[int | float]],
    max_rows: int,
    measurement_scope: str,
) -> ProviderAnalysis:
    if len(analyses) < 2:
        raise ProviderFailure("INVALID_INPUT", "compare_inference requires at least 2 inputs")
    if any(not analysis.complete for analysis in analyses):
        raise ProviderFailure(
            "LIMIT_EXCEEDED", "compare_inference requires complete bounded inputs"
        )
    baseline_index = int(arguments.get("baseline_index", 0))
    if not 0 <= baseline_index < len(analyses):
        raise ProviderFailure("INVALID_INPUT", "baseline_index does not select an input")
    series = [metric_values(analysis, metric) for analysis in analyses]
    if any(not values for values in series):
        raise ProviderFailure(
            "INVALID_INPUT", f"Every input must expose the numeric metric {metric}"
        )
    comparisons = mean_ratios(series, baseline_index)
    identities = [comparison_identity(analysis) for analysis in analyses]
    summary = _assess(identities)
    limitations = [measurement_scope]
    if summary["identity_unavailable"]:
        limitations.append("Inference identity metadata is unavailable from one or more exports.")
    if summary["identity_differences"]:
        if arguments.get("allow_heterogeneous") is not True:
            raise ProviderFailure(
                "INVALID_INPUT",
                "Inference inputs have incompatible observed identities; set "
                "allow_heterogeneous=true for an explicitly exploratory comparison",
                details={"differing_fields": sorted(summary["identity_differences"])},
            )
        limitations.append(
            "Known-different identities were compared only because heterogeneous mode was explicit."
        )
    rows = [
        {
            "metric": metric,
            "baseline_index": baseline_index,
            "candidate_index": index,
            "baseline_mean": comparisons[baseline_index][0],
            "candidate_mean": candidate,
            "ratio": ratio,
            "baseline_samples": len(series[baseline_index]),
            "candidate_samples": len(series[index]),
            **_assess([identities[baseline_index], identities[index]]),
        }
        for index, (candidate, ratio) in enumerate(comparisons)
        if index != baseline_index
    ]
    return ProviderAnalysis(
        provider_id=analyses[0].provider_id,
        provider_version=analyses[0].provider_version,
        blocks=[
            {
                "type": "metrics",
                "values": {"input_count": len(analyses), "metric": metric, **summary},
            },
            {"type": "table", "rows": rows[:max_rows]},
        ],
        rows_observed=len(rows),
        complete=len(rows) <= max_rows,
        limitations=limitations,
    )
