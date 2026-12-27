from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RequestLimits, RuntimeFailure
from flameox.source_files import NativeMember
from tests.support.revisions import assert_rejects_revision


def _kernel_document(value: float, *, status: str = "pass") -> dict[str, object]:
    return {
        "schema_version": "flameox.kernel-validation.v2",
        "producer": "kernel-tests",
        "producer_version": "1.0",
        "status": status,
        "coverage_complete": True,
        "cases": [
            {
                "case_id": "square-fp32-128",
                "dimensions": {"size": 128},
                "seed": 42,
                "device": "cuda:0-sm86",
                "status": status,
                "outputs": [
                    {
                        "name": "result",
                        "dtype": "float32",
                        "shape": [128, 128],
                        "status": status,
                        "metrics": [
                            {
                                "name": "max_abs_error",
                                "value": {"kind": "finite", "value": value},
                                "comparator": "<=",
                                "threshold": 0.001,
                                "unit": "absolute",
                                "status": status,
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _triton_event() -> dict[str, object]:
    first = {
        "kwargs": {"BLOCK": 128},
        "num_warps": 4,
        "num_stages": 1,
        "num_ctas": 1,
        "maxnreg": None,
        "ir_override": None,
    }
    winner = {**first, "kwargs": {"BLOCK": 256}, "num_warps": 8}
    return {
        "function_name": "workload.kernel",
        "key_digest": "sha256:" + "1" * 64,
        "cache_hit": False,
        "duration_ms": 32.0,
        "winner": winner,
        "candidates": [
            {"config": first, "timings_ms": [2.0, 1.8, 2.2]},
            {"config": winner, "timings_ms": [1.0, 0.9, 1.1]},
        ],
    }


@pytest.mark.parametrize("seed", [42, 2**63 + 42])
def test_kernel_validation_summary_and_comparison_use_typed_rows(tmp_path: Path, seed: int) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    for path, value in ((baseline, 0.0001), (candidate, 0.0002)):
        document = _kernel_document(value)
        document["cases"][0]["seed"] = seed  # type: ignore[index]
        path.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        summary = runtime.analyze(
            "inspect_kernel_validation",
            [PathSource(path=str(baseline), format="kernel-validation")],
            {},
        )
        comparison = runtime.analyze(
            "compare_kernel_validation",
            [
                PathSource(path=str(baseline), format="kernel-validation"),
                PathSource(path=str(candidate), format="kernel-validation"),
            ],
            {"metric": "max_abs_error"},
        )
    finally:
        runtime.close()

    assert summary["provider"]["id"] == "kernel-validation"
    assert summary["blocks"][0]["values"]["status"] == "pass"
    assert summary["blocks"][1]["rows"][0]["evidence_kind"] == "measurement"
    assert comparison["blocks"][1]["rows"][0]["ratio"] == 2.0
    assert comparison["blocks"][1]["rows"][0]["seed"] == (seed if seed == 42 else str(seed))
    assert not (tmp_path / ".flameox").exists()


@given(
    field=st.sampled_from(["seed", "device", "dimensions"]),
    token=st.one_of(
        st.sampled_from(["NaN", "Infinity", "-Infinity"]),
        st.integers(309, 999).map(lambda n: f"1e{n}"),
    ),
)
@settings(max_examples=10, deadline=None)
def test_nonfinite_kernel_metadata_is_rejected_before_projection(field: str, token: str) -> None:
    document: Any = _kernel_document(0)
    document["cases"][0][field] = {"nested": ["TOKEN"]}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "kernel.json"
        path.write_text(json.dumps(document).replace('"TOKEN"', token))
        source = PathSource(path=str(path), format="kernel-validation")
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            for operation, sources in (
                ("inspect_kernel_validation", [source]),
                ("compare_kernel_validation", [source, source]),
            ):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("cases", 100_000),
        ("outputs", 128),
        ("metrics", 32),
        ("representative_failures", 32),
        ("limitations", 100),
    ],
)
def test_kernel_collection_shape_and_cardinality_have_distinct_errors(
    tmp_path: Path, field: str, maximum: int
) -> None:
    document: Any = _kernel_document(0)
    case = document["cases"][0]
    owner = (
        document
        if field in {"cases", "limitations"}
        else case
        if field == "outputs"
        else case["outputs"][0]
    )
    path = tmp_path / "kernel.json"
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        source = PathSource(path=str(path), format="kernel-validation")
        for value, code in ((None, "DECODE_FAILURE"), ([None] * (maximum + 1), "LIMIT_EXCEEDED")):
            owner[field] = value
            path.write_text(json.dumps(document))
            for operation, sources in (
                ("inspect_kernel_validation", [source]),
                ("compare_kernel_validation", [source, source]),
            ):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == code
    finally:
        runtime.close()


@settings(max_examples=30, deadline=None)
@given(
    st.integers(-(2**100), 2**100),
    st.sampled_from([-1, 0, 1]),
    st.sampled_from(["<=", ">="]),
    st.sampled_from(["pass", "fail"]),
)
@example(2**53, 1, "<=", "pass")
@example(-(2**53), -1, ">=", "pass")
@example(2**53, 0, ">=", "fail")
def test_kernel_integer_verdict_and_delta_follow_native_values(
    threshold: int, offset: int, comparator: str, status: str
) -> None:
    with TemporaryDirectory() as directory:
        sources = []
        for index, value in enumerate((threshold, threshold + offset)):
            document: Any = _kernel_document(value, status=status if index else "pass")
            metric = document["cases"][0]["outputs"][0]["metrics"][0]
            metric.update(threshold=threshold, comparator=comparator)
            path = Path(directory) / f"{index}.json"
            path.write_text(json.dumps(document))
            sources.append(PathSource(path=str(path), format="kernel-validation"))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            summary = runtime.analyze("inspect_kernel_validation", sources[1:], {})
            comparison = runtime.analyze("compare_kernel_validation", sources, {})
        finally:
            runtime.close()
    passes = offset <= 0 if comparator == "<=" else offset >= 0
    metrics = summary["blocks"][0]["values"]
    consistent = passes == (status == "pass")
    assert metrics["status"] == (status if consistent else "inconclusive")
    assert metrics["consistency_failure_count"] == int(not consistent)
    assert comparison["blocks"][0]["values"]["consistency_failure_count"] == int(not consistent)
    row = comparison["blocks"][1]["rows"][0]
    assert int(row["baseline_value"]) == threshold
    assert int(row["candidate_value"]) == threshold + offset
    assert row["delta"] == offset


@settings(max_examples=18, deadline=None)
@given(
    integer=st.integers(2**53, 2**80),
    whole_float=st.integers(-16, 16),
    reversed_pair=st.booleans(),
)
@example(integer=2**53 + 1, whole_float=0, reversed_pair=False)
@example(integer=2**53 + 1, whole_float=0, reversed_pair=True)
def test_kernel_mixed_integral_delta_preserves_native_difference(
    integer: int, whole_float: int, reversed_pair: bool
) -> None:
    values: tuple[int | float, int | float] = (float(whole_float), integer)
    if reversed_pair:
        values = (integer, float(whole_float))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for index, value in enumerate(values):
            path = root / f"{index}.json"
            path.write_text(json.dumps(_kernel_document(value)))
            sources.append(PathSource(path=str(path), format="kernel-validation"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            comparison = runtime.analyze("compare_kernel_validation", sources, {})
        finally:
            runtime.close()

    delta = comparison["blocks"][1]["rows"][0]["delta"]
    difference = integer - whole_float
    assert (int(delta) if isinstance(delta, str) else delta) == (
        -difference if reversed_pair else difference
    )


@pytest.mark.parametrize("offset", [0, 1])
def test_kernel_comparison_matches_exact_thresholds_across_numeric_notation(
    tmp_path: Path, offset: int
) -> None:
    sources = []
    for index, threshold in enumerate((float(2**55), 2**55 + offset)):
        document: Any = _kernel_document(0)
        document["cases"][0]["outputs"][0]["metrics"][0]["threshold"] = threshold
        path = tmp_path / f"{index}.json"
        path.write_text(json.dumps(document))
        sources.append(PathSource(path=str(path), format="kernel-validation"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        compared = runtime.analyze("compare_kernel_validation", sources, {})
    finally:
        runtime.close()
    metrics = compared["blocks"][0]["values"]
    assert metrics["compatible_metric_count"] == int(offset == 0)
    assert metrics["unmatched_identity_count"] == (2 if offset else 0)


def test_kernel_comparison_counts_contradictions_beyond_the_witness_limit(tmp_path: Path) -> None:
    sources = []
    for index, count in enumerate((11, 17)):
        doc: Any = _kernel_document(1)
        case = doc["cases"][0]
        doc["cases"] = [{**case, "case_id": str(i)} for i in range(count)]
        path = tmp_path / f"{index}.json"
        path.write_text(json.dumps(doc))
        sources.append(PathSource(path=str(path), format="kernel-validation"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "compare_kernel_validation", sources, {}, limits=RequestLimits(max_rows=1)
        )
    finally:
        runtime.close()
    metrics = result["blocks"][0]["values"]
    assert metrics["consistency_failure_count"] == 28
    assert [row["input_index"] for row in metrics["consistency_failures"]] == [0] * 11 + [1] * 9
    assert metrics["compatible_metric_count"] == 11


@pytest.mark.parametrize("baseline_value", [1e-308, -1e308])
def test_kernel_comparison_rejects_unrepresentable_derived_values(
    tmp_path: Path, baseline_value: float
) -> None:
    sources = []
    for name, value in (("baseline", baseline_value), ("candidate", 1e308)):
        artifact = tmp_path / f"{name}.json"
        artifact.write_text(json.dumps(_kernel_document(value)))
        sources.append(PathSource(path=str(artifact), format="kernel-validation"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("compare_kernel_validation", sources, {})
        assert failure.value.code == "LIMIT_EXCEEDED"
    finally:
        runtime.close()


@settings(max_examples=15, deadline=None)
@given(
    changes=st.one_of(
        st.sets(st.sampled_from(["shape", "dtype", "device", "unit"]), min_size=1),
        st.sampled_from([{"integer_type"}, {"reserved_tag"}]),
    ),
    wide=st.integers(2**53, 2**64 - 1),
)
@example(changes={"shape", "dtype", "unit"}, wide=2**63 + 42)
@example(changes={"shape"}, wide=2**63 + 42)
@example(changes={"dtype"}, wide=2**63 + 42)
@example(changes={"device"}, wide=2**63 + 42)
@example(changes={"unit"}, wide=2**63 + 42)
@example(changes={"integer_type"}, wide=2**63 + 42)
@example(changes={"reserved_tag"}, wide=2**63 + 42)
def test_kernel_compare_requires_complete_semantic_identity(changes: set[str], wide: int) -> None:
    original = _kernel_document(0.0001)
    changed = _kernel_document(0.0002)
    case = changed["cases"][0]  # type: ignore[index]
    output = case["outputs"][0]
    if "device" in changes:
        case["device"] = "cuda:1-sm86"
    if "shape" in changes:
        output["shape"] = [1_024]
    if "dtype" in changes:
        output["dtype"] = "int8"
    if "unit" in changes:
        output["metrics"][0]["unit"] = "percent"
    original["cases"][0]["dimensions"] = {"size": wide}  # type: ignore[index]
    case["dimensions"] = {"size": wide}
    if "integer_type" in changes:
        case["dimensions"] = {"size": str(wide)}
    if "reserved_tag" in changes:
        case["dimensions"] = {"size": {"$flameox.integer": str(wide)}}
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        baseline = tmp_path / "baseline.json"
        candidate = tmp_path / "candidate.json"
        baseline.write_text(json.dumps(original))
        candidate.write_text(json.dumps(changed))
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                "compare_kernel_validation",
                [
                    PathSource(path=str(baseline), format="kernel-validation"),
                    PathSource(path=str(candidate), format="kernel-validation"),
                ],
                {"metric": "max_abs_error"},
            )
        finally:
            runtime.close()

    assert result["blocks"][1]["rows"] == []
    assert result["blocks"][0]["values"] == {
        "status": "consistent",
        "input_count": 2,
        "compatible_metric_count": 0,
        "incomplete_coverage_inputs": [],
        "unmatched_identity_count": 2,
        "consistency_failure_count": 0,
        "consistency_failures": [],
    }


def test_kernel_validation_rejects_an_unknown_native_schema(tmp_path: Path) -> None:
    artifact = tmp_path / "validation.json"
    document = _kernel_document(0.0)
    document["schema_version"] = "flameox.kernel-validation.v1"
    artifact.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "inspect_kernel_validation",
                [PathSource(path=str(artifact), format="kernel-validation")],
                {},
            )
    finally:
        runtime.close()

    assert failure.value.code == "UNSUPPORTED_FORMAT"


@settings(max_examples=16, deadline=None)
@given(
    value=st.one_of(
        st.integers(-100, 100), st.text(max_size=8), st.none(), st.just([]), st.just({})
    ),
    duplicate=st.booleans(),
    metric_value=st.integers(0, 1000),
)
@example(value="false", duplicate=False, metric_value=0)
@example(value=0, duplicate=True, metric_value=0)
def test_kernel_validation_rejects_coerced_coverage_and_duplicate_metrics(
    value: object, duplicate: bool, metric_value: int
) -> None:
    doc = _kernel_document(0.0)
    if duplicate:
        metrics = doc["cases"][0]["outputs"][0]["metrics"]  # type: ignore[index]
        metrics.append(
            {
                **metrics[0],
                "value": {"kind": "finite", "value": metric_value},
                "status": "fail" if metric_value else "pass",
            }
        )
    else:
        doc["coverage_complete"] = value
    with TemporaryDirectory() as directory:
        path = Path(directory) / "invalid.json"
        path.write_text(json.dumps(doc))
        source = PathSource(path=str(path), format="kernel-validation")
        runtime = AnalysisRuntime(evidence_directory=path.parent / "store")
        try:
            for operation, sources in (
                ("inspect_kernel_validation", [source]),
                ("compare_kernel_validation", [source, source]),
            ):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


def test_kernel_validation_rejects_malformed_status_comparator_and_overflow(
    tmp_path: Path,
) -> None:
    invalid_status = _kernel_document(0.0)
    invalid_status["status"] = []
    invalid_case = _kernel_document(0.0)
    invalid_case["cases"][0]["status"] = {}  # type: ignore[index]
    invalid_comparator = _kernel_document(0.0)
    invalid_comparator["cases"][0]["outputs"][0]["metrics"][0]["comparator"] = []  # type: ignore[index]
    overflow = _kernel_document(10**400)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        for name, document, code in (
            ("status", invalid_status, "DECODE_FAILURE"),
            ("case", invalid_case, "DECODE_FAILURE"),
            ("comparator", invalid_comparator, "DECODE_FAILURE"),
            ("overflow", overflow, "DECODE_FAILURE"),
        ):
            artifact = tmp_path / f"{name}.json"
            artifact.write_text(json.dumps(document))
            source = PathSource(path=str(artifact), format="kernel-validation")
            for operation, sources in (
                ("inspect_kernel_validation", [source]),
                ("compare_kernel_validation", [source, source]),
            ):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == code
    finally:
        runtime.close()


@settings(max_examples=15, deadline=None)
@given(
    statuses=st.lists(
        st.sampled_from(("fail", "unsupported", "inconclusive")), min_size=1, max_size=12
    )
)
@example(statuses=["unsupported"])
@example(statuses=["fail", "unsupported"])
def test_kernel_validation_preserves_outputless_cases(statuses: list[str]) -> None:
    document = _kernel_document(0.0, status="fail")
    case = document["cases"][0]  # type: ignore[index]
    document["cases"] = [
        {**case, "case_id": str(i), "outputs": [], "status": status}
        for i, status in enumerate(statuses)
    ]
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "outputless.json"
        artifact.write_text(json.dumps(document))
        runtime = AnalysisRuntime(evidence_directory=artifact.parent / ".flameox")
        try:
            result = runtime.analyze(
                "inspect_kernel_validation",
                [PathSource(path=str(artifact), format="kernel-validation")],
                {},
            )
        finally:
            runtime.close()

    assert result["coverage"] == {
        "rows_returned": len(statuses),
        "rows_observed": len(statuses),
        "complete": True,
    }
    assert result["blocks"][1]["rows"] == [
        {
            "evidence_kind": "case",
            "case_id": str(i),
            "case_status": status,
            "dimensions": {"size": 128},
            "seed": 42,
            "device": "cuda:0-sm86",
        }
        for i, status in enumerate(statuses)
    ]


@settings(max_examples=12, deadline=None)
@given(flags=st.lists(st.sampled_from((True, False, None)), min_size=2, max_size=3))
@example(flags=[True, None])
def test_kernel_coverage_requires_each_producer_to_declare_it_complete(
    flags: list[bool | None],
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for index, flag in enumerate(flags):
                document = _kernel_document(0)
                if flag is None:
                    del document["coverage_complete"]
                else:
                    document["coverage_complete"] = flag
                path = root / f"{index}.json"
                path.write_text(json.dumps(document))
                sources.append(PathSource(path=str(path), format="kernel-validation"))
                summary = runtime.analyze("inspect_kernel_validation", sources[-1:], {})
                assert summary["blocks"][0]["values"]["coverage_complete"] is bool(flag)
                assert summary["coverage"]["complete"] is bool(flag)
                assert summary["truncation"] is None
            compared = runtime.analyze("compare_kernel_validation", sources, {})
            assert compared["blocks"][0]["values"]["incomplete_coverage_inputs"] == [
                i for i, flag in enumerate(flags) if not flag
            ]
            assert compared["coverage"]["complete"] is all(flags)
            assert compared["truncation"] is None
        finally:
            runtime.close()


@settings(max_examples=20, deadline=None)
@given(
    values=st.lists(st.sampled_from((None, "positive_infinity", 0, 7)), min_size=3, max_size=3),
    baseline=st.integers(0, 2),
)
@example(values=[7, "positive_infinity", None], baseline=1)
def test_kernel_measurement_identity_survives_absent_and_infinite_values(
    values: list[int | str | None], baseline: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for index, value in enumerate(values):
            status = "inconclusive" if value is None else "pass"
            document: Any = _kernel_document(0, status=status)
            metric = document["cases"][0]["outputs"][0]["metrics"][0]
            metric.update(name="psnr", unit="dB", comparator=">=", threshold=0)
            if value == "positive_infinity":
                metric["value"] = {"kind": value, "reason": "zero_mse_exact_agreement"}
            elif value is None:
                metric["value"] = None
            else:
                metric["value"] = {"kind": "finite", "value": value}
            path = root / f"{index}.json"
            path.write_text(json.dumps(document))
            sources.append(PathSource(path=str(path), format="kernel-validation"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            compared = runtime.analyze(
                "compare_kernel_validation", sources, {"baseline_index": baseline}
            )
        finally:
            runtime.close()
    metrics = compared["blocks"][0]["values"]
    assert (metrics["compatible_metric_count"], metrics["unmatched_identity_count"]) == (1, 0)
    rows = compared["blocks"][1]["rows"]
    assert [row["candidate_index"] for row in rows] == [i for i in range(3) if i != baseline]
    left = values[baseline]
    for row in rows:
        right = values[row["candidate_index"]]
        assert (row["baseline_value"], row["candidate_value"]) == (left, right)
        assert row["candidate_status"] == ("inconclusive" if right is None else "pass")
        if isinstance(left, int) and isinstance(right, int):
            assert row["delta"] == right - left
            assert row["ratio"] == (right / left if left else None)
        else:
            assert row["delta"] is None and row["ratio"] is None


@pytest.mark.parametrize("kind", ["finite", "infinite_pass", "infinite_fail"])
def test_kernel_validation_marks_producer_contradictions_inconclusive(
    tmp_path: Path, kind: str
) -> None:
    artifact = tmp_path / "contradictory.json"
    document = _kernel_document(10.0, status="fail" if kind == "infinite_fail" else "pass")
    if kind != "finite":
        native: Any = document
        metric = native["cases"][0]["outputs"][0]["metrics"][0]
        metric["name"] = "psnr"
        metric["value"] = {"kind": "positive_infinity", "reason": "zero_mse_exact_agreement"}
        metric["comparator"] = ">=" if kind == "infinite_fail" else "<="
        metric["threshold"] = 30
    artifact.write_text(json.dumps(document))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_kernel_document(0.0)))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_kernel_validation",
            [PathSource(path=str(artifact), format="kernel-validation")],
            {},
        )
        compared = runtime.analyze(
            "compare_kernel_validation",
            [
                PathSource(path=str(baseline), format="kernel-validation"),
                PathSource(path=str(artifact), format="kernel-validation"),
            ],
            {},
        )
    finally:
        runtime.close()

    metrics = result["blocks"][0]["values"]
    assert metrics["status"] == "inconclusive"
    assert metrics["producer_status"] == ("fail" if kind == "infinite_fail" else "pass")
    assert metrics["consistency_failure_count"] == 1
    assert metrics["consistency_failures"][0]["rule"] == "numeric_comparator"
    compared_metrics = compared["blocks"][0]["values"]
    assert compared_metrics["status"] == "inconclusive"
    assert compared_metrics["consistency_failure_count"] == 1
    assert compared_metrics["consistency_failures"][0]["input_index"] == 1


@settings(max_examples=10, deadline=None)
@given(block=st.integers(1, 2**64 - 1))
@example(block=256)
@example(block=2**63 + 42)
def test_triton_autotune_stream_reports_provider_selection(block: int) -> None:
    event = _triton_event()
    event["winner"]["kwargs"]["BLOCK"] = block  # type: ignore[index]
    result = _inspect_listener(json.dumps(event))

    assert result["provider"]["id"] == "triton-autotune"
    assert result["blocks"][0]["values"] == {"selection_count": 1, "cache_hit_count": 0}
    row = result["blocks"][1]["rows"][0]
    assert row["function_name"] == "workload.kernel"
    winner = next(
        item for item in row["candidates"] if item["config_id"] == row["winner_config_id"]
    )
    event["winner"]["kwargs"]["BLOCK"] = block if block < 2**53 else str(block)  # type: ignore[index]
    assert winner["config"] == event["winner"]


def _inspect_listener(*records: str) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "triton.jsonl"
        path.write_text("\n".join(records))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            return runtime.analyze(
                "inspect_triton_autotune", [PathSource(path=str(path), format="triton")], {}
            )
        finally:
            runtime.close()


@settings(max_examples=20, deadline=None)
@given(timing=st.one_of(st.integers(0, 2**63), st.floats(0, 1.7976931348623157e308)))
@example(timing=2**53 + 1)
@example(timing=1.7976931348623157e308)
def test_repeated_triton_listener_timings_preserve_the_measurement_and_mean(
    timing: int | float,
) -> None:
    event = _triton_event()
    event["candidates"][0]["timings_ms"] = [timing, timing]  # type: ignore[index]
    result = _inspect_listener(json.dumps(event))
    candidate = result["blocks"][1]["rows"][0]["candidates"][0]
    expected = str(timing) if isinstance(timing, int) and timing >= 2**53 else timing
    assert candidate["timings_ms"] == [expected, expected]
    assert candidate["mean_ms"] == expected
    assert result["coverage"]["complete"]


@settings(max_examples=24, deadline=None)
@given(
    fault=st.sampled_from(["timing", "duration", "digest", "duplicate", "count", "flag"]),
    number=st.integers(1, 2**63),
    index=st.integers(0, 63),
    bad_digit=st.sampled_from(["g", "F", " ", "\u0660"]),
)
@example(fault="timing", number=1, index=0, bad_digit="g")
@example(fault="duration", number=1, index=0, bad_digit="g")
@example(fault="digest", number=1, index=0, bad_digit="g")
def test_triton_listener_excludes_invalid_measurements_and_key_identities(
    fault: str,
    number: int,
    index: int,
    bad_digit: str,
) -> None:
    valid = _triton_event()
    invalid = _triton_event()
    invalid["function_name"] = "invalid.kernel"
    if fault == "timing":
        invalid["candidates"][0]["timings_ms"] = [-number]  # type: ignore[index]
    elif fault == "duration":
        invalid["duration_ms"] = -number
    elif fault == "duplicate":
        invalid["candidates"].append(invalid["candidates"][0])  # type: ignore[attr-defined,index]
    elif fault == "count":
        invalid.update(candidate_count=1, candidates_truncated=False)
    elif fault == "flag":
        invalid["timings_truncated"] = "false"
    else:
        invalid["key_digest"] = "sha256:" + "0" * index + bad_digit + "0" * (63 - index)
    result = _inspect_listener(json.dumps(invalid), json.dumps(valid))
    assert [row["function_name"] for row in result["blocks"][1]["rows"]] == ["workload.kernel"]
    assert result["coverage"] == {"rows_returned": 1, "rows_observed": 1, "complete": False}


@settings(max_examples=12, deadline=None)
@given(extra=st.integers(0, 100), truncated=st.booleans(), missing_time=st.booleans())
@example(extra=3, truncated=False, missing_time=False)
@example(extra=0, truncated=True, missing_time=False)
@example(extra=0, truncated=False, missing_time=True)
def test_listener_retains_declared_candidate_population_and_partial_timings(
    extra: int, truncated: bool, missing_time: bool
) -> None:
    event = _triton_event()
    event.update(
        candidate_count=2 + extra, candidates_truncated=bool(extra), timings_truncated=truncated
    )
    native_timings = [1, None if missing_time else 3]
    event["candidates"][0]["timings_ms"] = native_timings  # type: ignore[index]
    result = _inspect_listener(json.dumps(event))
    row = result["blocks"][1]["rows"][0]
    assert row["candidate_count"] == 2 + extra
    assert row["candidates_truncated"] is bool(extra)
    assert row["timings_truncated"] is truncated
    assert len(row["candidates"]) == 2
    assert row["candidates"][0]["timings_ms"] == native_timings
    assert row["candidates"][0]["mean_ms"] == (None if truncated or missing_time else 2)
    assert result["coverage"]["complete"] is (not (extra or truncated or missing_time))
    assert result["truncation"] is None


def test_triton_listener_counts_cover_events_beyond_the_returned_population(tmp_path: Path) -> None:
    artifact = tmp_path / "triton.jsonl"
    event = {**_triton_event(), "cache_hit": True, "duration_ms": None}
    artifact.write_text((json.dumps(event) + "\n") * 1_002 + '{"listener_unavailable":"offline"}\n')
    limits = RequestLimits(max_rows=1_000)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store", limits=limits)
    try:
        first = runtime.analyze(
            "inspect_triton_autotune",
            [PathSource(path=str(artifact), format="triton")],
            {},
            limits=limits,
        )
        second = runtime.analyze(
            "inspect_triton_autotune",
            [PathSource(path=str(artifact), format="triton")],
            {},
            limits=limits,
            continuation=first["continuation"],
        )
    finally:
        runtime.close()
    assert first["blocks"][0]["values"] == {
        "selection_count": 1_002,
        "cache_hit_count": 1_002,
    }
    assert second["blocks"][0] == first["blocks"][0]
    assert first["coverage"] == {"rows_returned": 1_000, "rows_observed": 1_002, "complete": False}
    assert first["truncation"] == {"reason": "row_limit", "next_offset": 1_000}
    assert second["coverage"] == {"rows_returned": 1, "rows_observed": 1_002, "complete": False}
    assert second["truncation"] == {"reason": "provider_limit", "next_offset": 1_001}
    assert second["continuation"] is None


@settings(max_examples=20, deadline=None)
@given(
    reasons=st.lists(st.integers(0, 9), max_size=20), invalid=st.integers(0, 3), valid=st.booleans()
)
@example(reasons=[0, 0, 1, 2, 3, 4, 5], invalid=0, valid=True)
@example(reasons=[0, 0, 1, 2, 3, 4, 5], invalid=1, valid=False)
@example(reasons=[], invalid=1, valid=True)
@example(reasons=[], invalid=0, valid=False)
def test_listener_reports_all_source_gaps_with_bounded_reason_examples(
    reasons: list[int], invalid: int, valid: bool
) -> None:
    messages = [f"listener reason {reason}" for reason in reasons]
    records = [json.dumps({"listener_unavailable": message}) for message in messages]
    records.extend(["{bad json}"] * invalid)
    if valid:
        records.append(json.dumps(_triton_event()))
    native = "\n".join(records)
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "triton.jsonl"
        artifact.write_text(native)
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        sources = [PathSource(path=str(artifact), format="triton")]
        try:
            if valid:
                result = runtime.analyze("inspect_triton_autotune", sources, {})
                assert result["blocks"][0]["values"] == {"selection_count": 1, "cache_hit_count": 0}
                assert result["blocks"][1]["rows"][0]["function_name"] == "workload.kernel"
                assert result["coverage"] == {
                    "rows_returned": 1,
                    "rows_observed": 1,
                    "complete": not (reasons or invalid),
                }
                assert result["continuation"] is None and result["truncation"] is None
                limitations = result["limitations"]
            else:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("inspect_triton_autotune", sources, {})
                assert failure.value.code == ("DECODE_FAILURE" if invalid else "UNSUPPORTED_FORMAT")
                assert "no usable autotune selections" in failure.value.message
                assert failure.value.details["unavailable_event_count"] == len(reasons)
                assert failure.value.details["invalid_event_count"] == invalid
                limitations = failure.value.details["limitations"]
            assert artifact.read_text() == native
        finally:
            runtime.close()
    assert [msg for msg in limitations if msg.startswith("listener reason")] == list(
        dict.fromkeys(messages)
    )[:4]
    if reasons:
        assert (
            f"{len(reasons)} event(s) reported unavailable Triton listener evidence." in limitations
        )
    if invalid:
        assert f"{invalid} invalid Triton event(s) were omitted." in limitations


@pytest.mark.parametrize(
    "native",
    ["x" * (64 * 1024 + 1) + "\n", "{}\n" * 100_001],
    ids=["oversized-line", "invalid-event-ceiling"],
)
def test_triton_listener_enforces_native_limits_before_semantic_filtering(
    tmp_path: Path, native: str
) -> None:
    artifact = tmp_path / "triton.jsonl"
    artifact.write_text(native)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "inspect_triton_autotune",
                [PathSource(path=str(artifact), format="triton")],
                {},
                limits=RequestLimits(max_rows=1),
            )
        assert failure.value.code == "LIMIT_EXCEEDED"
        assert artifact.read_text() == native
    finally:
        runtime.close()


@pytest.mark.parametrize("key_value", [256, 2**63 + 42])
def test_native_triton_cache_preserves_quantiles_and_derives_lexicographic_winner(
    tmp_path: Path,
    key_value: int,
) -> None:
    artifact = tmp_path / "scatter.autotune.json"
    artifact.write_text(
        json.dumps(
            {
                "key": [key_value, "torch.bfloat16"],
                "configs_timings": [
                    [{"kwargs": {"BLOCK_D": 128}}, [1, 0.9, 9]],
                    [{"kwargs": {"BLOCK_D": 256}}, [2, 0.1, 2]],
                    [{"kwargs": {"BLOCK_D": 512}}, [float("inf")] * 3],
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        result = runtime.analyze("inspect_triton_autotune", [PathSource(path=str(artifact))], {})
    finally:
        runtime.close()
    rows = result["blocks"][1]["rows"]
    assert result["provider"]["id"] == "triton-autotune-cache"
    assert result["blocks"][0]["values"]["derived_best_config_id"] == rows[0]["config_id"]
    assert rows[0]["timing_values"] == [1, 0.9, 9]
    assert rows[2]["timing_values"] == ["positive_infinity"] * 3
    assert "mean_ms" not in rows[0]
    assert result["coverage"] == {"rows_observed": 3, "rows_returned": 3, "complete": True}


def test_native_triton_cache_rejects_invalid_timing(tmp_path: Path) -> None:
    artifact = tmp_path / "invalid.autotune.json"
    artifact.write_text(
        json.dumps({"key": [1], "configs_timings": [[{"kwargs": {}}, float("nan")]]})
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("inspect_triton_autotune", [PathSource(path=str(artifact))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.parametrize("smaller", [2**53, 10**400])
def test_native_triton_cache_preserves_integer_selection_order(
    tmp_path: Path, smaller: int
) -> None:
    artifact = tmp_path / "integer.autotune.json"
    artifact.write_text(
        json.dumps(
            {
                "key": [1],
                "configs_timings": [
                    [{"kwargs": {"BLOCK": 128}}, smaller + 1],
                    [{"kwargs": {"BLOCK": 256}}, smaller],
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("inspect_triton_autotune", [PathSource(path=str(artifact))], {})
    finally:
        runtime.close()
    rows = result["blocks"][1]["rows"]
    assert rows[0]["timing_values"] == [str(smaller + 1)]
    assert rows[1]["timing_values"] == [str(smaller)]
    assert result["blocks"][0]["values"]["derived_best_config_id"] == rows[1]["config_id"]


@settings(max_examples=10, deadline=None)
@given(max_rows=st.integers(1, 12), winners=st.lists(st.integers(0, 1), min_size=2, max_size=5))
@example(max_rows=1, winners=[0, 0])
@example(max_rows=1, winners=[1, 1])
@example(max_rows=10, winners=[0, 0])
@example(max_rows=10, winners=[1, 1])
@example(max_rows=3, winners=[0, 1])
def test_triton_cache_bundle_keeps_distinct_native_paths_and_global_counts(
    max_rows: int, winners: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        _verify_bundle(Path(directory), max_rows, winners)


def _verify_bundle(tmp_path: Path, max_rows: int, winners: list[int]) -> None:
    bundle = tmp_path / "cache"
    bundle.mkdir()
    for name, best_index in reversed(list(enumerate(winners))):
        member = bundle / str(name)
        member.mkdir()
        (member / "scatter.autotune.json").write_text(
            json.dumps(
                {
                    "key": [128],
                    "configs_timings": [
                        [{"kwargs": {"BLOCK": 128, "WIDTH": 2}}, [1 if best_index == 0 else 2]],
                        [{"kwargs": {"WIDTH": 2, "BLOCK": 128}}, [1 if best_index == 1 else 2]],
                    ],
                }
            )
        )
    (bundle / "compiled.cubin").write_bytes(b"not an analysis record")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_triton_autotune",
            [PathSource(path=str(bundle), format="triton-cache")],
            {},
            limits=RequestLimits(max_rows=max_rows),
        )
    finally:
        runtime.close()
    assert result["blocks"][0]["values"] == {
        "cache_count": len(winners),
        "candidate_count": 2 * len(winners),
    }
    assert result["coverage"]["rows_observed"] == 2 * len(winners)
    assert result["coverage"]["complete"] == (max_rows >= 2 * len(winners))
    assert [
        (row["cache_path"], row["candidate_index"], row["derived_best"])
        for row in result["blocks"][1]["rows"]
    ] == [
        (f"{name}/scatter.autotune.json", index, index == best_index)
        for name, best_index in enumerate(winners)
        for index in (0, 1)
    ][:max_rows]


def test_triton_cache_bundle_rejects_oversized_member_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "cache"
    bundle.mkdir()
    (bundle / "huge.autotune.json").write_bytes(b"{" + (b"x" * (64 * 1024)) + b"}")
    reads: list[str] = []
    original = NativeMember.read_verified

    def wrapped(self: NativeMember, root: Path) -> bytes:
        reads.append(self.relative_path)
        return original(self, root)

    monkeypatch.setattr(NativeMember, "read_verified", wrapped)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure, match="Triton cache exceeds 64 KiB") as failure:
            runtime.analyze(
                "inspect_triton_autotune",
                [PathSource(path=str(bundle), format="triton-cache")],
                {},
            )
        assert failure.value.code == "LIMIT_EXCEEDED"
    finally:
        runtime.close()
    assert reads == []


@settings(max_examples=6, deadline=None)
@given(suffix=st.text(alphabet="abcdef", min_size=1, max_size=6))
def test_triton_directory_continuations_bind_the_member_order(suffix: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "bundle"
        bundle.mkdir()
        names = [f"Z{suffix}.autotune.json", f"a{suffix}.autotune.json"]
        for name in names:
            (bundle / name).write_text(
                json.dumps({"key": [name], "configs_timings": [[{"kwargs": {}}, [1, 0.5, 2]]]})
            )

        operation = "inspect_triton_autotune"
        limits = RequestLimits(max_rows=1)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        identity = runtime._projection_runtime_identity

        def legacy_identity(*args: Any) -> dict[str, str]:
            result = identity(*args)
            result.pop("directory_order", None)
            return result

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime, "_projection_runtime_identity", legacy_identity)
                patch.setattr("flameox.source_files.PurePosixPath", PureWindowsPath)
                previous = runtime.analyze(
                    operation,
                    [PathSource(path=str(bundle), format="triton-cache")],
                    {},
                    limits=limits,
                )
            assert previous["blocks"][1]["rows"][0]["cache_path"] == names[1]
            assert previous["continuation"] is not None
            evidence = runtime.preserve_evidence(previous["analysis_id"])["evidence_id"]
        finally:
            runtime.close()

        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [EvidenceSource(kind="evidence", evidence_id=evidence)]
        try:
            with pytest.raises(RuntimeFailure, match="Continuation does not match") as failure:
                runtime.analyze(
                    operation, sources, {}, limits=limits, continuation=previous["continuation"]
                )
            assert failure.value.code == "INVALID_INPUT"
            first = runtime.analyze(operation, sources, {}, limits=limits)
            second = runtime.analyze(
                operation, sources, {}, limits=limits, continuation=first["continuation"]
            )
            assert [page["blocks"][1]["rows"][0]["cache_path"] for page in (first, second)] == names
            assert second["continuation"] is None
        finally:
            runtime.close()


def test_triton_compilation_without_autotuning_is_not_complete_negative_evidence(
    tmp_path: Path,
) -> None:
    (tmp_path / "compiled.cubin").write_bytes(b"compiled")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure, match="No native Triton autotune caches"):
            runtime.analyze(
                "inspect_triton_autotune",
                [PathSource(path=str(tmp_path), format="triton-cache")],
                {},
            )
    finally:
        runtime.close()


def test_kernel_comparator_agrees_with_numeric_order_for_every_verdict(tmp_path: Path) -> None:
    import math
    import operator
    from itertools import product

    path = tmp_path / "kernel.json"
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        for value, comparator, declared in product(
            (-1.0, 0.0, 1.0, math.inf), ("<=", ">="), ("pass", "fail")
        ):
            document: Any = _kernel_document(value, status=declared)
            metric = document["cases"][0]["outputs"][0]["metrics"][0]
            if math.isinf(value):
                metric.update(
                    name="psnr",
                    value={"kind": "positive_infinity", "reason": "zero_mse_exact_agreement"},
                )
            metric.update(comparator=comparator, threshold=0)
            path.write_text(json.dumps(document))
            result = runtime.analyze(
                "inspect_kernel_validation",
                [PathSource(path=str(path), format="kernel-validation")],
                {},
            )
            metrics = result["blocks"][0]["values"]
            comparison = {"<=": operator.le, ">=": operator.ge}[comparator]
            agrees = comparison(value, 0) == (declared == "pass")
            assert metrics["producer_status"] == declared
            assert metrics["status"] == (declared if agrees else "inconclusive")
            assert metrics["consistency_failure_count"] == int(not agrees)
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "format_name", ["kernel-validation", "triton", "triton-cache", "cache-dir"]
)
def test_kernel_and_triton_readers_use_admitted_bytes(tmp_path: Path, format_name: str) -> None:
    bundle = tmp_path / "cache"
    bundle.mkdir()
    artifact = bundle / "native.autotune.json"

    def encode(value: int) -> bytes:
        if format_name == "kernel-validation":
            document = _kernel_document(value / 10_000)
        elif format_name == "triton":
            document = _triton_event()
            document["duration_ms"] = 30 + value
        else:
            document = {"key": [1], "configs_timings": [[{"kwargs": {}}, [value, 1, 2]]]}
        return (json.dumps(document) + "\n").encode()

    original, revised = encode(2), encode(3)
    artifact.write_bytes(original)
    operation = (
        "inspect_kernel_validation"
        if format_name == "kernel-validation"
        else "inspect_triton_autotune"
    )
    sources = [
        PathSource(
            path=str(bundle if format_name == "cache-dir" else artifact),
            format="triton-cache" if format_name == "cache-dir" else format_name,
        )
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        assert_rejects_revision(
            runtime, runtime.kernel_evidence, operation, sources[0], artifact, revised
        )
        projected = []
        for payload in (original, revised):
            artifact.write_bytes(payload)
            projected.append(runtime.analyze(operation, sources, {})["blocks"][1]["rows"])
            assert artifact.read_bytes() == payload
        assert projected[0] != projected[1]
    finally:
        runtime.close()
