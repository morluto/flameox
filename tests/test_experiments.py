from __future__ import annotations

import sys
from itertools import product
from pathlib import Path
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from flameox.capture_plan import capture_sequence
from flameox.evidence_models import CaptureRequest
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
async def test_reader_accepts_only_complete_current_or_historical_experiment_orders(
    tmp_path: Path,
) -> None:
    design = ExperimentDesign(
        cases=[ExperimentCase(name=name) for name in "ABCDE"],
        blocks=2,
        seed=-2,
        metric="wall_time_ns",
        estimand="mean_difference",
        practical_threshold=0,
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        captured = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "pass"], provider_id="direct", cwd=str(tmp_path)
            ),
            "preview_artifact",
            limits=RequestLimits(max_output_bytes=1024),
            experiment=design,
            preserve=True,
        )
        request = runtime.read_evidence(captured["preserved"]["evidence_id"])["body"][
            "capture_request"
        ]
    finally:
        runtime.close()

    receipts = {(r["block"], r["case"]): r for r in request["executions"]}
    for orders, valid in (
        (("DABEC", "CEDBA"), True),
        (("CBDEA", "CDEAB"), True),
        (("DABEC", "CDEAB"), False),
        (("CBDEA", "CEDBA"), False),
        (("ABCDE", "ABCDE"), False),
    ):
        ordered = [
            receipts[(block, case)] for block, cases in enumerate(orders, 1) for case in cases
        ]
        document = {**request, "executions": ordered}
        if valid:
            assert [r.case for r in CaptureRequest.model_validate(document).executions] == list(
                "".join(orders)
            )
        else:
            with pytest.raises(ValidationError):
                CaptureRequest.model_validate(document)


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
