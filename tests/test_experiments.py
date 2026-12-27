from __future__ import annotations

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Literal

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.capture_plan import capture_sequence
from flameox.experiments import experiment_blocks
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import CaptureTarget, ExperimentCase, ExperimentDesign, RequestLimits


@given(st.permutations(list("ABCDE")))
def test_signed_block_seed_orders_are_reproducible_across_zero(labels: list[str]) -> None:
    design = ExperimentDesign(
        cases=[ExperimentCase(name=label) for label in labels],
        blocks=5,
        seed=-2,
        metric="wall_time_ns",
        estimand="mean_difference",
        practical_threshold=0,
    )
    # Positions in declaration order. Blocks 3 through 5 pin the historical nonnegative orders.
    expected = ["30142", "24310", "21043", "23401", "21340"]
    blocks: list[list[str]] = [[] for _ in expected]
    for _, block, case in capture_sequence(design):
        blocks[block - 1].append(str(labels.index(case.name)))
    assert ["".join(order) for order in blocks] == expected


@pytest.mark.anyio
@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(labels=st.permutations(list("ABCDE")))
@example(labels=list("ABCDE"))
async def test_signed_schedule_matches_workload_order_and_durable_receipts(
    labels: list[str],
) -> None:
    with TemporaryDirectory() as directory:
        await _verify_schedule(Path(directory), labels)


async def _verify_schedule(tmp_path: Path, labels: list[str]) -> None:
    order_file = tmp_path / "order.txt"
    command = [
        sys.executable,
        "-c",
        "import sys\nwith open(sys.argv[1], 'a') as log:\n    log.write(sys.argv[2])",
        str(order_file),
    ]
    design = ExperimentDesign(
        cases=[ExperimentCase(name=name, argv=[*command, name]) for name in labels],
        blocks=2,
        seed=-2,
        metric="wall_time_ns",
        estimand="mean_difference",
        practical_threshold=0,
    )
    store = tmp_path / "store"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        captured = await runtime.capture_and_analyze(
            CaptureTarget(argv=command, provider_id="direct", cwd=str(tmp_path)),
            "preview_artifact",
            limits=RequestLimits(max_output_bytes=1024),
            experiment=design,
            preserve=True,
        )
        evidence_id = captured["preserved"]["evidence_id"]
    finally:
        runtime.close()

    expected = [[labels[i] for i in order] for order in ((3, 0, 1, 4, 2), (2, 4, 3, 1, 0))]
    assert order_file.read_text() == "".join(case for block in expected for case in block)
    reopened = AnalysisRuntime(evidence_directory=store)
    try:
        receipts = reopened.read_evidence(evidence_id)["body"]["capture_request"]["executions"]
        assert [(r["block"], r["case"]) for r in receipts] == [
            (block, case) for block, cases in enumerate(expected, 1) for case in cases
        ]
        inspected = reopened.read_evidence_agent_projection(evidence_id)["body"]["capture_request"]
        assert [r["case_index"] for r in inspected["executions"]] == [
            labels.index(r["case"]) for r in receipts
        ]
        assert inspected["paired_comparisons"] == [
            {**row, "baseline_case": 0, "candidate_case": index}
            for index, row in enumerate(captured["blocks"][-1]["rows"], 1)
        ]
    finally:
        reopened.close()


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


@pytest.mark.parametrize("failed_case", ["before", "after"])
@pytest.mark.parametrize("estimand", ["median_difference", "mean_difference"])
@pytest.mark.parametrize(("low", "high", "seed"), [(-100, 900, 0), (-17, -7, -2), (1, 11, 10)])
def test_paired_interval_retains_variation_and_excludes_failed_blocks(
    low: int,
    high: int,
    seed: int,
    estimand: Literal["median_difference", "mean_difference"],
    failed_case: str,
) -> None:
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
        if seed == 0:
            assert (lower, upper) == (100, 700)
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


@settings(max_examples=20, deadline=None)
@given(
    st.lists(st.integers(-(2**56), 2**56), min_size=1, max_size=5),
    st.sampled_from(("mean_difference", "median_difference")),
)
@example([0, 0, 1], "mean_difference")
@example([2**53 + 1], "median_difference")
def test_paired_classification_uses_exact_estimate_at_a_rounded_threshold(
    deltas: list[int], estimand: Literal["median_difference", "mean_difference"]
) -> None:
    exact = (
        Fraction(sum(deltas), len(deltas))
        if estimand == "mean_difference"
        else Fraction(median(list(map(Fraction, deltas))))
    )
    threshold = abs(float(exact))
    design = ExperimentDesign(
        cases=[ExperimentCase(name=n) for n in ("base", "candidate")],
        blocks=len(deltas),
        seed=0,
        metric="wall_time_ns",
        estimand=estimand,
        practical_threshold=threshold,
    )
    executions = [
        {"case": n, "block": i, "wall_time_ns": v, "status": "succeeded"}
        for i, delta in enumerate(deltas, 1)
        for n, v in (("base", max(-delta, 0)), ("candidate", max(delta, 0)))
    ]
    report, _ = experiment_blocks(design, executions)
    row = report[1]["rows"][0]
    assert row["point_estimate_classification"] == (
        "within_threshold"
        if abs(exact) <= threshold
        else "practically_improved"
        if exact < 0
        else "practically_regressed"
    )
    if exact.denominator == 1:
        assert row["estimate"] == exact.numerator


@given(st.integers(2**53, 10**400))
@example(10**400)
def test_wide_integer_threshold_round_trips_through_canonical_capture_metadata(
    threshold: int,
) -> None:
    from flameox.canonical import canonical_bytes

    design = ExperimentDesign(
        cases=[ExperimentCase(name=n) for n in ("a", "b")],
        blocks=1,
        seed=0,
        metric="wall_time_ns",
        estimand="mean_difference",
        practical_threshold=threshold,
    )
    payload = canonical_bytes(design.model_dump(mode="json"))
    assert ExperimentDesign.model_validate_json(payload).practical_threshold == threshold


@settings(max_examples=14, deadline=None)
@given(
    seed=st.integers(-1000, 1000),
    delta=st.integers(10**9, 10**12),
    failed_case=st.sampled_from(("before", "after")),
    failures=st.integers(0, 3),
    estimand=st.sampled_from(("mean_difference", "median_difference")),
)
@example(seed=0, delta=10**12, failed_case="after", failures=2, estimand="mean_difference")
def test_paired_nearby_effects_are_distinct_and_exclusions_are_visible(
    seed: int,
    delta: int,
    failed_case: str,
    failures: int,
    estimand: Literal["mean_difference", "median_difference"],
) -> None:
    # #209, #230, #253, #254. The stateless estimator uses differences, so zero is valid.
    design = ExperimentDesign(
        cases=[ExperimentCase(name=n) for n in ("before", "after")],
        blocks=4 + failures,
        seed=seed,
        metric="wall_time_ns",
        estimand=estimand,
        practical_threshold=0,
    )
    executions = [
        dict(
            case=name,
            block=block,
            wall_time_ns=duration,
            status="failed" if block > 4 and name == failed_case else "succeeded",
        )
        for block in range(1, design.blocks + 1)
        for name, duration in (
            ("before", 0),
            ("after", delta + block % 2 if block <= 4 else 10 * delta),
        )
    ]
    report, limitations = experiment_blocks(design, executions)
    (row,) = report[1]["rows"]
    assert (row["paired_blocks"], row["declared_blocks"]) == (4, 4 + failures)
    assert row["estimate"] == delta + 0.5
    assert (row["confidence_low"], row["confidence_high"]) == (delta, delta + 1)
    assert any(f"excluded {failures} " in line for line in limitations) == bool(failures)
    for execution in executions:
        if execution["case"] == failed_case:
            execution["status"] = "failed"
    empty = experiment_blocks(design, executions)[0][1]["rows"][0]
    assert empty["paired_blocks"] == 0
    assert empty["estimate"] is empty["confidence_low"] is empty["confidence_high"] is None
    assert empty["point_estimate_classification"] == "inconclusive"
