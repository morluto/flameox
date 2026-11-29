"""Block randomization and paired estimates over completed capture executions."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from flameox.runtime_contracts import ExperimentCase, ExperimentDesign


def capture_sequence(
    cases: Sequence[ExperimentCase],
    blocks: int,
    experiment: ExperimentDesign | None,
) -> list[tuple[int, int, ExperimentCase]]:
    sequence: list[tuple[int, int, ExperimentCase]] = []
    for block in range(1, blocks + 1):
        block_cases = list(cases)
        if experiment is not None:
            random.Random(experiment.seed + block - 1).shuffle(block_cases)
        for case in block_cases:
            sequence.append((len(sequence) + 1, block, case))
    return sequence


def experiment_blocks(
    experiment: ExperimentDesign, executions: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    by_case_and_block = {(str(item["case"]), int(item["block"])): item for item in executions}
    baseline = experiment.cases[0].name
    rows: list[dict[str, Any]] = []
    limitations = [
        "Experiment wall_time_ns measures the complete capture process, including collector "
        "startup and overhead. Native benchmark sample metrics remain separate."
    ]
    if experiment.semantic_oracle is not None and any(
        item["returncode_scope"] == "collector" for item in executions
    ):
        limitations.append(
            "The semantic oracle receives capture-process console files. Wrapped collectors "
            "may supply collector-only diagnostics; validate workload-owned results "
            "when needed."
        )
    for candidate_index, candidate in enumerate(experiment.cases[1:], 1):
        differences: list[int] = []
        for block in range(1, experiment.blocks + 1):
            baseline_execution = by_case_and_block[(baseline, block)]
            candidate_execution = by_case_and_block[(candidate.name, block)]
            if (
                baseline_execution["status"] != "succeeded"
                or candidate_execution["status"] != "succeeded"
            ):
                continue
            differences.append(
                candidate_execution[experiment.metric] - baseline_execution[experiment.metric]
            )
        estimate = _experiment_estimate(differences, experiment.estimand) if differences else None
        confidence_low, confidence_high, method = _experiment_interval(
            differences,
            experiment.estimand,
            seed=experiment.seed + candidate_index,
        )
        if estimate is None:
            decision = "inconclusive"
        elif abs(estimate) <= experiment.practical_threshold:
            decision = "within_threshold"
        elif estimate < -experiment.practical_threshold:
            decision = "practically_improved"
        else:
            decision = "practically_regressed"
        if len(differences) < experiment.blocks:
            limitations.append(
                f"Experiment comparison {baseline} vs {candidate.name} excluded "
                f"{experiment.blocks - len(differences)} failed or oracle-invalid blocks."
            )
        if len(differences) < 3:
            limitations.append(
                f"Experiment comparison {baseline} vs {candidate.name} has fewer than "
                "three eligible blocks; no confidence interval is reported."
            )
        rows.append(
            {
                "baseline_case": baseline,
                "candidate_case": candidate.name,
                "metric": experiment.metric,
                "unit": "ns",
                "estimand": experiment.estimand,
                "estimate": _project_estimate(estimate) if estimate is not None else None,
                "confidence_low": confidence_low,
                "confidence_high": confidence_high,
                "confidence_level": 0.95 if confidence_low is not None else None,
                "method": method,
                "practical_threshold": experiment.practical_threshold,
                "point_estimate_classification": decision,
                "paired_blocks": len(differences),
                "declared_blocks": experiment.blocks,
            }
        )
    return (
        [
            {
                "type": "metrics",
                "values": {
                    "experiment_metric": experiment.metric,
                    "experiment_estimand": experiment.estimand,
                    "experiment_timing_scope": "capture_process_wall_time",
                    "semantic_oracle_input_scope": "capture_process_console"
                    if experiment.semantic_oracle is not None
                    else None,
                    "decision_basis": "descriptive_point_estimate",
                    "baseline_case": baseline,
                    "comparison_count": len(rows),
                },
            },
            {"type": "table", "rows": rows},
        ],
        limitations,
    )


def _experiment_estimate(values: Sequence[int], estimand: str) -> Fraction:
    if estimand == "median_difference":
        ordered = sorted(values)
        middle = len(ordered) // 2
        return Fraction(ordered[middle] + ordered[(len(ordered) - 1) // 2], 2)
    return Fraction(sum(values), len(values))


def _project_estimate(value: Fraction) -> int | float:
    return value.numerator if value.denominator == 1 else float(value)


def _experiment_interval(
    values: Sequence[int], estimand: str, *, seed: int
) -> tuple[int | float | None, int | float | None, str]:
    if len(values) < 3:
        return None, None, f"descriptive.{estimand}.v1"
    if all(value == values[0] for value in values):
        return values[0], values[0], f"analytic.constant.{estimand}.v1"
    generator = random.Random(seed)
    estimates = sorted(
        _experiment_estimate([values[generator.randrange(len(values))] for _ in values], estimand)
        for _ in range(1_999)
    )
    return (
        _project_estimate(estimates[round((len(estimates) - 1) * 0.025)]),
        _project_estimate(estimates[round((len(estimates) - 1) * 0.975)]),
        f"bootstrap.percentile.paired.{estimand}.v1",
    )
