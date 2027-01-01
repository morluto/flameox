"""One paired difference per planned block of structured benchmark samples."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from statistics import median
from typing import Any

from flameox.benchmark_samples import benchmark_series_identity
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.workers.benchmark_samples_contract import BenchmarkSamplesWorkerResult

type Row = Mapping[str, Any]


def _index(source: BenchmarkSamplesWorkerResult, planned: set[str]) -> dict[str, Row]:
    blocks: dict[str, Row] = {}
    variants: set[str] = set()
    for row in source.rows:
        block, variant = row["block_id"], row["variant_id"]
        if not isinstance(block, str) or block not in planned:
            raise ProviderFailure("INVALID_INPUT", "Selected metric has an unplanned block_id.")
        if block in blocks:
            raise ProviderFailure("INVALID_INPUT", "Expected one selected series per block_id.")
        if not isinstance(variant, str) or not variant.strip():
            raise ProviderFailure("INVALID_INPUT", "Selected metric needs a variant_id.")
        variants.add(variant)
        blocks[block] = row
    if len(variants) > 1:
        raise ProviderFailure("INVALID_INPUT", "Each input must represent a single variant_id.")
    return blocks


def _identity(row: Row, counters: Sequence[str]) -> dict[str, Any]:
    identity = benchmark_series_identity(row)
    del identity["variant_id"]
    for name in counters:
        identity["dimensions"].pop(name, None)
    return identity


def _issues(row: Row, arguments: Row) -> list[str]:
    issues = []
    if row["unit"] != arguments["unit"]:
        issues.append("wrong_unit")
    if row["nonpositive_count"]:
        issues.append("nonpositive_measurement")
    if not row["phase"] or row["phase"] == "warmup":
        issues.append("unmeasured_phase")
    dimensions = row["dimensions"]
    if dimensions["measurement_clock"] == "unknown" or dimensions["synchronization"] in {
        "none",
        "unknown",
    }:
        issues.append("unverified_timing")
    return issues


def _mean(row: Row) -> Fraction:
    count: int = row["sample_count"]
    return Fraction(row["sample_sum"], row.get("sample_sum_denominator", 1)) / count


def _number(value: Fraction) -> int | float:
    if value.denominator == 1:
        return value.numerator
    try:
        result = float(value)
    except OverflowError as error:
        raise ProviderFailure("LIMIT_EXCEEDED", "Paired metric exceeds numeric range.") from error
    if result == 0:
        raise ProviderFailure("LIMIT_EXCEEDED", "Paired metric underflows numeric range.")
    return result


def _compare_block(
    block: str,
    baseline: Row | None,
    candidate: Row | None,
    arguments: Row,
    producer_matches: bool,
) -> tuple[dict[str, Any], Fraction | None]:
    reasons: list[str] = []
    row: dict[str, Any] = {"block_id": block, "exclusions": reasons}
    counters = arguments["work_counters"]
    if not producer_matches:
        reasons.append("unverified_producer")
    for side, series in (("baseline", baseline), ("candidate", candidate)):
        if series is None:
            reasons.append(f"missing_{side}")
            continue
        reasons.extend(f"{side}.{issue}" for issue in _issues(series, arguments))
        work = {name: series["dimensions"].get(name) for name in counters}
        for name, count in work.items():
            if count is None:
                reasons.append(f"{side}.missing_work.{name}")
            elif not re.fullmatch(r"0|[1-9][0-9]*", count):
                reasons.append(f"{side}.invalid_work.{name}")
        if all(count == "0" for count in work.values()):
            reasons.append(f"{side}.empty_work")
        row[side] = {
            "variant_id": series["variant_id"],
            "series_index": series["series_index"],
            "sample_count": series["sample_count"],
            "warmup_count": series["warmup_count"],
            "work": work,
            "mean": _number(_mean(series)),
        }
    if baseline is None or candidate is None:
        return row, None
    if _identity(baseline, counters) != _identity(candidate, counters):
        reasons.append("incompatible_identity")
    if baseline["variant_id"] == candidate["variant_id"]:
        reasons.append("same_variant")
    for key in ("sample_count", "warmup_count"):
        if baseline[key] != candidate[key]:
            reasons.append(f"mismatched_{key}")
    for name in counters:
        left, right = row["baseline"]["work"][name], row["candidate"]["work"][name]
        if left is not None and right is not None and left != right:
            reasons.append(f"mismatched_work.{name}")
    if reasons:
        return row, None
    difference = _mean(candidate) - _mean(baseline)
    improvement = difference if arguments["direction"] == "higher" else -difference
    row["improvement"] = _number(improvement)
    return row, improvement


def _median_interval(values: Sequence[Fraction]) -> dict[str, Any] | None:
    """Invert the two-sided sign test with exact binomial tail probabilities."""
    ordered = sorted(values)
    n = len(ordered)
    # Largest k with P[Binomial(n, 1/2) < k] <= 1/40 per tail.
    k, tail, coefficient = 0, 0, 1
    while 40 * (tail + coefficient) <= 1 << n:
        tail += coefficient
        coefficient = coefficient * (n - k) // (k + 1)
        k += 1
    if not k:
        return None
    return {
        "method": "paired_median_sign",
        "confidence_level": 0.95,
        "low": _number(ordered[k - 1]),
        "high": _number(ordered[-k]),
    }


def compare_paired_metrics(
    sources: Sequence[BenchmarkSamplesWorkerResult],
    arguments: Row,
    *,
    max_rows: int,
) -> ProviderAnalysis:
    baseline, candidate = sources
    planned = arguments["block_ids"]
    blocks = set(planned)
    left, right = _index(baseline, blocks), _index(candidate, blocks)
    producer_matches = (
        baseline.producer == candidate.producer
        and bool((baseline.producer_version or "").strip())
        and bool(baseline.producer.strip())
        and baseline.producer_version == candidate.producer_version
    )
    rows, differences, identities = [], [], []
    work_profiles = set()
    counters = arguments["work_counters"]
    for block in planned:
        row, difference = _compare_block(
            block, left.get(block), right.get(block), arguments, producer_matches
        )
        rows.append(row)
        if difference is not None:
            differences.append(difference)
            identities.append(_identity(left[block], counters))
            work_profiles.add(tuple(left[block]["dimensions"][name] for name in counters))

    aggregate_exclusions = []
    if len(differences) < len(planned):
        aggregate_exclusions.append("excluded_blocks")
    if any(identity != identities[0] for identity in identities[1:]):
        aggregate_exclusions.append("incompatible_block_identities")
    comparable = not aggregate_exclusions
    interval = _median_interval(differences) if comparable else None
    limitations = [
        "Work counters and pairings are producer declarations, not a semantic oracle.",
        "Positive improvement favors the candidate. A median interval assumes independent, "
        "identically distributed paired differences and does not establish causality.",
    ]
    if len(work_profiles) > 1:
        limitations.append(
            "Declared work varies between matched pairs. Each block receives equal weight. "
            "Check the distribution of paired differences before interpreting an interval."
        )
    if not comparable:
        limitations.append("Inspect aggregate_exclusions and row exclusions before comparing.")
    elif interval is None:
        limitations.append("Fewer than six pairs cannot bound a two-sided 95% median interval.")
    return ProviderAnalysis(
        provider_id="benchmark-samples",
        provider_version="flameox.benchmark-samples.v1",
        blocks=[
            {
                "type": "metrics",
                "values": {
                    "metric": arguments["metric"],
                    "unit": arguments["unit"],
                    "direction": arguments["direction"],
                    "planned_blocks": len(planned),
                    "paired_blocks": len(differences),
                    "distinct_work_profiles": len(work_profiles),
                    "aggregate_exclusions": aggregate_exclusions,
                    "excluded_blocks": len(planned) - len(differences),
                    "median_improvement": _number(median(differences)) if comparable else None,
                    "interval": interval,
                },
            },
            {"type": "table", "rows": rows[:max_rows]},
        ],
        rows_observed=len(rows),
        complete=len(rows) <= max_rows,
        source_complete=comparable,
        limitations=limitations,
    )
