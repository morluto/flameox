from __future__ import annotations

from itertools import product
from typing import Literal

from hypothesis import given
from hypothesis import strategies as st

from flameox.capture_plan import capture_sequence
from flameox.experiments import experiment_blocks
from flameox.runtime_contracts import ExperimentCase, ExperimentDesign


@given(
    base=st.integers(2**53, 2**63 - 1),
    delta=st.integers(-100, 100),
    threshold=st.integers(0, 10),
    seed=st.integers(-(2**32), 2**32),
    blocks=st.integers(1, 6),
    estimand=st.sampled_from(("median_difference", "mean_difference")),
)
def test_paired_wall_time_is_independent_of_clock_origin_and_run_order(
    base: int,
    delta: int,
    threshold: int,
    seed: int,
    blocks: int,
    estimand: Literal["median_difference", "mean_difference"],
) -> None:
    cases = [ExperimentCase(name=name) for name in ("before", "after")]
    design = ExperimentDesign(
        cases=cases,
        blocks=blocks,
        seed=seed,
        metric="wall_time_ns",
        estimand=estimand,
        practical_threshold=threshold,
    )
    sequence = capture_sequence(design)
    assert [(i, b) for i, b, _ in sequence] == list(
        enumerate(sorted([*range(1, blocks + 1)] * 2), 1)
    )
    assert {(b, c.name) for _, b, c in sequence} == set(
        product(range(1, blocks + 1), ("before", "after"))
    )
    executions = [
        {
            "case": case.name,
            "block": block,
            "wall_time_ns": base + block + (delta if case.name == "after" else 0),
            "status": "failed" if block % 3 == 0 and case.name == "before" else "succeeded",
        }
        for _, block, case in sequence
    ]
    report, _ = experiment_blocks(design, executions)
    row = report[1]["rows"][0]
    assert row["paired_blocks"] == blocks - blocks // 3
    assert row["estimate"] == delta
    assert row["point_estimate_classification"] == (
        "within_threshold"
        if abs(delta) <= threshold
        else "practically_improved"
        if delta < 0
        else "practically_regressed"
    )
    expected_interval = (delta, delta) if row["paired_blocks"] >= 3 else (None, None)
    assert (row["confidence_low"], row["confidence_high"]) == expected_interval


@given(
    low=st.integers(-1_000, 1_000),
    spread=st.integers(1, 100),
    seed=st.integers(-100, 100),
    estimand=st.sampled_from(("median_difference", "mean_difference")),
    failed_case=st.sampled_from(("before", "after")),
)
def test_paired_interval_retains_variation_and_excludes_failed_blocks(
    low: int,
    spread: int,
    seed: int,
    estimand: Literal["median_difference", "mean_difference"],
    failed_case: str,
) -> None:
    high = low + 10 * spread
    design = ExperimentDesign(
        cases=[ExperimentCase(name=name) for name in ("before", "after")],
        blocks=11,
        seed=seed,
        metric="wall_time_ns",
        estimand=estimand,
        practical_threshold=0,
    )
    executions = []
    for block, delta in enumerate([low, high] * 5 + [1_000_000], 1):
        baseline = 2**54 + block * 100_000
        for name, elapsed in (("after", baseline + delta), ("before", baseline)):
            executions.append(
                {
                    "case": name,
                    "block": block,
                    "wall_time_ns": elapsed,
                    "status": "failed" if block == 11 and name == failed_case else "succeeded",
                }
            )
    report, _ = experiment_blocks(design, list(reversed(executions)))
    (row,) = report[1]["rows"]
    middle = (low + high) / 2
    assert row["paired_blocks"] == 10
    assert row["estimate"] == middle
    assert row["confidence_level"] == 0.95
    lower, upper = row["confidence_low"], row["confidence_high"]
    if estimand == "mean_difference":
        # Five low and five high differences. An extreme resampled mean requires
        # ten identical draws (probability 1/1024 at each end).
        assert low < lower < middle < upper < high
    else:
        # A strict majority determines the median. Each population value is
        # the median in more than 2.5% of the possible resamples.
        assert (lower, upper) == (low, high)


@given(magnitude=st.integers(2**53, 2**62), residual=st.integers(1, 128))
def test_paired_mean_retains_residual_after_large_opposing_differences(
    magnitude: int, residual: int
) -> None:
    cases = [ExperimentCase(name=name) for name in ("before", "after")]
    design = ExperimentDesign(
        cases=cases,
        blocks=2,
        seed=0,
        metric="wall_time_ns",
        estimand="mean_difference",
        practical_threshold=0,
    )
    executions = [
        {"case": name, "block": block, "wall_time_ns": time, "status": "succeeded"}
        for block, times in enumerate(((0, magnitude + residual), (magnitude, 0)), 1)
        for name, time in zip(("before", "after"), times, strict=True)
    ]
    report, _ = experiment_blocks(design, executions)
    assert report[1]["rows"][0]["estimate"] == residual / 2
