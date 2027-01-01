from __future__ import annotations

import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    MAX_ROWS,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from tests.support.revisions import assert_rejects_revision


def _vllm_payload(*, throughput: float = 5.0, input_tokens: int = 20) -> dict[str, object]:
    return {
        "metrics": {
            "completed": 2,
            "total_input": input_tokens,
            "total_output": 8,
            "request_throughput": throughput,
            "request_goodput": throughput,
            "output_throughput": 10.0,
            "total_token_throughput": 20.0,
            "mean_ttft_ms": 2.0,
            "median_ttft_ms": 2.0,
            "std_ttft_ms": 0.1,
            "percentiles_ttft_ms": [[95.0, 3.0]],
            "mean_tpot_ms": 1.0,
            "median_tpot_ms": 1.0,
            "std_tpot_ms": 0.1,
            "percentiles_tpot_ms": [],
            "mean_itl_ms": 1.0,
            "median_itl_ms": 1.0,
            "std_itl_ms": 0.1,
            "percentiles_itl_ms": [],
            "mean_e2el_ms": 4.0,
            "median_e2el_ms": 4.0,
            "std_e2el_ms": 0.2,
            "percentiles_e2el_ms": [],
        },
        "successful_requests": 2,
        "failed_requests": 0,
        "total_requests": 2,
        "actual_duration": 1.0,
        "time_scale": 1.0,
        "raw_prompts": ["must not escape"],
        "error_log": "private endpoint",
    }


def _serve_source(root: Path, name: str, **settings: object) -> PathSource:
    metrics = _vllm_payload(throughput=2)["metrics"]
    assert isinstance(metrics, dict)
    payload = dict(
        metrics,
        duration=1,
        model_id="model",
        tokenizer_id="tok",
        backend="vllm",
        dataset_name="synthetic",
        num_prompts=2,
        request_rate=2,
        burstiness=1,
        max_concurrency=2,
    )
    path = root / f"{name}.json"
    path.write_text(json.dumps({**payload, **settings}))
    return PathSource(path=str(path), format="vllm-benchmark")


@settings(max_examples=16, deadline=None)
@given(
    flat=st.booleans(),
    throughput=st.integers(min_value=0, max_value=2**56),
    goodput=st.integers(min_value=0, max_value=2**56),
)
@example(flat=True, throughput=2, goodput=3)
@example(flat=False, throughput=2**53, goodput=2**53 + 1)
@example(flat=False, throughput=2, goodput=0)
@example(flat=True, throughput=2, goodput=2)
def test_vllm_goodput_is_bounded_by_completed_throughput(
    flat: bool, throughput: int, goodput: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        payload = _vllm_payload(throughput=throughput)
        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        metrics["request_goodput"] = goodput
        path = root / "export.json"
        path.write_text(json.dumps(dict(metrics, duration=1) if flat else payload))
        source = PathSource(path=str(path), format="vllm-benchmark")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            if goodput > throughput:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_inference", [source], {})
                assert failure.value.code == "DECODE_FAILURE"
            else:
                result = runtime.analyze("summarize_inference", [source], {})
                rows = result["blocks"][1]["rows"]
                value = next(r["value"] for r in rows if r["name"] == "vllm.request_goodput")
                assert int(value) == goodput
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("burstiness", 0.25),
        ("burstiness", math.inf),
        ("ramp_up_strategy", "exponential"),
        ("ramp_up_start_rps", 2),
        ("ramp_up_end_rps", 30),
    ],
)
def test_vllm_traffic_identity_is_digest_only(
    tmp_path: Path, field: str, replacement: str | float
) -> None:
    ramp = dict(
        request_rate="inf", ramp_up_strategy="linear", ramp_up_start_rps=1, ramp_up_end_rps=3
    )
    sources = [
        _serve_source(tmp_path, "baseline", **ramp),
        _serve_source(tmp_path, "replay", **dict(ramp, burstiness=1.0, ramp_up_end_rps=3.0)),
        _serve_source(tmp_path, "changed", **{**ramp, field: replacement}),
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("compare_inference", sources, {})
        assert failure.value.code == "INVALID_INPUT"
        assert failure.value.details == {"differing_fields": [f"workload.{field}"]}
        result = runtime.analyze("compare_inference", sources, {"allow_heterogeneous": True})
        same, changed = result["blocks"][1]["rows"]
        assert same["compatibility"] == "compatible"
        assert changed["compatibility"] == "heterogeneous"
        digests = changed["identity_differences"][f"workload.{field}"]
        assert all(d.startswith("sha256:") for d in digests)
        assert digests[0] != digests[1]
        assert "exponential" not in json.dumps(result)
    finally:
        runtime.close()


def test_vllm_unbounded_fixed_traffic_differs_from_ramp(tmp_path: Path) -> None:
    fixed = _serve_source(tmp_path, "fixed", request_rate="inf")
    ramp = _serve_source(
        tmp_path,
        "ramp",
        request_rate="inf",
        ramp_up_strategy="linear",
        ramp_up_start_rps=1,
        ramp_up_end_rps=3,
    )
    old = _serve_source(tmp_path, "legacy", request_rate="inf", burstiness=None)
    incomplete = _serve_source(tmp_path, "partial", request_rate="inf", ramp_up_strategy="linear")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("compare_inference", [fixed, ramp], {})
        assert failure.value.details == {"differing_fields": ["workload.ramp_up_strategy"]}
        legacy = runtime.analyze("compare_inference", [old, ramp], {})
        row = legacy["blocks"][1]["rows"][0]
        assert row["compatibility"] == "partial"
        assert "workload.burstiness" in row["identity_unavailable"]
        partial = runtime.analyze("compare_inference", [incomplete, ramp], {})
        assert partial["blocks"][0]["values"]["identity_unavailable"] == [
            "workload.ramp_up_end_rps",
            "workload.ramp_up_start_rps",
        ]
        for bad in [0, False, -1, "opaque", math.nan]:
            invalid = _serve_source(tmp_path, "invalid", burstiness=bad)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_inference", [invalid], {})
            assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.parametrize("dataset", ["timed_trace", None])
def test_vllm_configured_rate_cannot_identify_a_possible_trace_schedule(
    tmp_path: Path, dataset: str | None
) -> None:
    # #1020: timestamps [0, 0.8] and --no-self-timed [0, 0] can emit the same fields.
    sources = [
        _serve_source(tmp_path, name, dataset_name=dataset, request_rate="inf")
        for name in ("default", "override")
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        summary = runtime.analyze("summarize_inference", sources[:1], {})
        values = summary["blocks"][0]["values"]
        assert "workload.ramp_up_strategy" not in values["comparison_identity"]
        for exploratory in (False, True):
            result = runtime.analyze(
                "compare_inference", sources, {"allow_heterogeneous": exploratory}
            )
            for item in (result["blocks"][0]["values"], result["blocks"][1]["rows"][0]):
                assert item["compatibility"] == "partial"
                assert "workload.self_timed" in item["identity_unavailable"]
    finally:
        runtime.close()


def test_vllm_goodput_compares_only_declared_objectives(tmp_path: Path) -> None:
    baseline = _serve_source(
        tmp_path, "base", flameox_goodput_slo_ms='{"ttft":100,"tpot":5}', request_goodput=1
    )
    same = _serve_source(tmp_path, "same", flameox_goodput_slo_ms='{"tpot":5.0,"ttft":100.0}')
    relaxed = _serve_source(tmp_path, "relaxed", flameox_goodput_slo_ms='{"ttft":200,"tpot":5}')
    unknown = _serve_source(tmp_path, "unknown", ttft_slo_ms="100")
    zero = _serve_source(tmp_path, "zero", flameox_goodput_slo_ms='{"ttft":0.0e-999}')
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    args = {"metric": "vllm.request_goodput"}
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("compare_inference", [baseline, relaxed], args)
        assert failure.value.code == "INVALID_INPUT"
        assert failure.value.details == {"differing_fields": ["objective.goodput_slo_ms"]}
        sources = [baseline, same, relaxed, unknown]
        result = runtime.analyze(
            "compare_inference", sources, {**args, "allow_heterogeneous": True}
        )
        replay, changed, missing = result["blocks"][1]["rows"]
        assert replay["compatibility"] == "compatible"
        assert changed["compatibility"] == "heterogeneous"
        summary = runtime.analyze("summarize_inference", [baseline], {})
        values = summary["blocks"][0]["values"]
        assert values["goodput_slo_ms_digest"].startswith("sha256:")
        assert (
            values["goodput_slo_ms_digest"]
            == changed["identity_differences"]["objective.goodput_slo_ms"][0]
        )
        assert changed["ratio"] == 2
        assert missing["compatibility"] == "partial"
        assert missing["identity_unavailable"] == ["objective.goodput_slo_ms"]
        assert "goodput objective" in json.dumps(result["limitations"])
        unverified = runtime.analyze("compare_inference", [unknown, unknown], args)
        assert unverified["blocks"][0]["values"]["compatibility"] == "partial"
        throughput = runtime.analyze("compare_inference", sources, {})
        assert throughput["blocks"][0]["values"]["compatibility"] == "compatible"
        assert "goodput objective" not in json.dumps(throughput)
        exact = runtime.analyze("compare_inference", [zero, zero], args)
        assert exact["blocks"][0]["values"]["compatibility"] == "compatible"
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "invalid",
    [
        "{}",
        '{"ttft":0,"ttft":1}',
        '{"ttft":-1}',
        '{"ttft":true}',
        '{"ttft":1e999}',
        '{"ttft":-1e-999}',
        '{"ttft":1E-999}',
        '{"other":5}',
        pytest.param('{"ttft":1}' + (" " * 4096), id="over-limit"),
    ],
)
def test_vllm_rejects_malformed_explicit_objectives(tmp_path: Path, invalid: str) -> None:
    source = _serve_source(tmp_path, "malformed", flameox_goodput_slo_ms=invalid)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("summarize_inference", [source], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@settings(max_examples=18, deadline=None)
@given(
    layout=st.sampled_from(("flat", "nested", "sglang")),
    completed=st.integers(0, 10),
    failed=st.integers(0, 100),
    exploratory=st.booleans(),
    extra_planned=st.integers(0, 100),
)
@example(layout="flat", completed=1, failed=99, exploratory=False, extra_planned=0)
@example(layout="sglang", completed=1, failed=99, exploratory=True, extra_planned=0)
@example(layout="nested", completed=1, failed=99, exploratory=False, extra_planned=0)
@example(layout="flat", completed=2, failed=0, exploratory=False, extra_planned=0)
@example(layout="flat", completed=2, failed=0, exploratory=False, extra_planned=98)
def test_inference_ratios_require_a_nonempty_successful_population(
    layout: str, completed: int, failed: int, exploratory: bool, extra_planned: int
) -> None:
    # #252: failed requests must not disappear from a throughput comparison.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for i, throughput in enumerate((1, 10)):
            payload = _vllm_payload(throughput=throughput)
            metrics = payload["metrics"]
            assert isinstance(metrics, dict)
            metrics["completed"] = completed
            if layout == "flat":
                payload = dict(metrics, duration=1, failed=failed)
            elif layout == "nested":
                payload.update(
                    successful_requests=completed,
                    failed_requests=failed,
                    total_requests=completed + failed,
                )
            else:
                payload = dict(
                    duration=1,
                    completed=completed,
                    num_prompts=completed + failed,
                    total_input_tokens=20,
                    total_output_tokens=8,
                    request_throughput=throughput,
                )
            if extra_planned:
                payload["num_prompts"] = completed + failed + extra_planned
            path = root / f"{i}.json"
            path.write_text(json.dumps(payload))
            fmt = "sglang-benchmark" if layout == "sglang" else "vllm-benchmark"
            sources.append(PathSource(path=str(path), format=fmt))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            options = {"allow_heterogeneous": exploratory}
            if failed or not completed or extra_planned:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("compare_inference", sources, options)
                assert failure.value.code == "INVALID_INPUT"
            else:
                result = runtime.analyze("compare_inference", sources, options)
                assert result["blocks"][1]["rows"][0]["ratio"] == 10
            summary = runtime.analyze("summarize_inference", sources[:1], {})
            assert summary["coverage"]["complete"] == (
                completed > 0 and failed == extra_planned == 0
            )
            if layout != "sglang":
                counts = summary["blocks"][0]["values"]
                assert counts["failed_requests"] == failed
                assert counts["total_requests"] == completed + failed
                assert counts["planned_requests"] == (
                    completed + failed + extra_planned if extra_planned else None
                )
        finally:
            runtime.close()


@settings(max_examples=16, deadline=None)
@given(
    selected=st.sets(
        st.sampled_from(("e2el", "client_queue_time", "e2el_including_client_queue")), min_size=1
    ),
    rank=st.sampled_from(("99", "99.5", "1e-05")),
)
@example(selected={"client_queue_time"}, rank="99")
@example(selected={"e2el", "e2el_including_client_queue"}, rank="99.5")
@example(selected={"e2el"}, rank="1e-05")
def test_vllm_flat_export_preserves_selected_queue_and_latency_metrics(
    selected: set[str], rank: str
) -> None:
    metrics = _vllm_payload()["metrics"]
    assert isinstance(metrics, dict)
    payload = {k: v for k, v in metrics.items() if not k.endswith("_ms")}
    payload.update(duration=1, queue_times=[0.001, 0.002])
    expected = {}
    for i, (family, label) in enumerate(
        (
            ("e2el", "end_to_end_latency"),
            ("client_queue_time", "client_queue_time"),
            ("e2el_including_client_queue", "end_to_end_latency_including_client_queue"),
        ),
        start=1,
    ):
        if family in selected:
            for stat, value in (("mean", i), ("median", i), ("std", 0), (f"p{rank}", i + 1)):
                payload[f"{stat}_{family}_ms"] = value
                expected[f"vllm.{label}.{stat}_ms"] = value
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "bench.json"
        path.write_text(json.dumps(payload))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_inference", [PathSource(path=str(path), format="vllm-benchmark")], {}
            )
            rows = result["blocks"][1]["rows"]
            assert {r["name"]: r["value"] for r in rows if r["unit"] == "ms"} == expected
        finally:
            runtime.close()


@settings(max_examples=12, deadline=None)
@given(
    family=st.sampled_from(("ttft", "tpot", "itl", "e2el")),
    rank=st.integers(1, 99),
    negative=st.integers(-10000, -1),
)
def test_vllm_fractional_ranks_and_invalid_aggregates(
    family: str, rank: int, negative: int
) -> None:
    # #287: two adjacent fractional ranks must survive as distinct observations.
    payload = _vllm_payload()
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    low = rank + 0.25
    high = math.nextafter(low, math.inf)
    metrics[f"percentiles_{family}_ms"] = [[low, 7], [high, 9]]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "export.json"
        source = PathSource(path=str(path), format="vllm-benchmark")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            path.write_text(json.dumps(payload))
            result = runtime.analyze("summarize_inference", [source], {})
            rows = result["blocks"][1]["rows"]
            for percentile, value in ((low, 7), (high, 9)):
                assert [r["value"] for r in rows if r["name"].endswith(f".p{percentile}_ms")] == [
                    value
                ]
            for invalid in (
                {k: v for k, v in payload.items() if k != "actual_duration"},
                dict(payload, metrics={**metrics, f"std_{family}_ms": negative}),
                dict(metrics, duration=1, failed=negative),
                dict(metrics, duration=1, failed=True),
                {k: v for k, v in dict(metrics, duration=1).items() if k != f"mean_{family}_ms"},
                dict(metrics, duration=1, **{f"p{low}_{family}_ms": 8}),
                dict(metrics, duration=1, **{f"p1e-999_{family}_ms": 8}),
            ):
                path.write_text(json.dumps(invalid))
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_inference", [source], {})
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


def test_vllm_summary_and_comparison_are_prompt_free(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(json.dumps(_vllm_payload(throughput=5.0, input_tokens=2**53 + 1)))
    candidate.write_text(json.dumps(_vllm_payload(throughput=10.0, input_tokens=2**53 + 1)))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        summary = runtime.analyze(
            "summarize_inference",
            [PathSource(path=str(baseline), format="vllm-benchmark")],
            {},
        )
        comparison = runtime.analyze(
            "compare_inference",
            [
                PathSource(path=str(baseline), format="vllm-benchmark"),
                PathSource(path=str(candidate), format="vllm-benchmark"),
            ],
            {"metric": "vllm.request_throughput"},
        )
    finally:
        runtime.close()

    assert summary["provider"]["id"] == "vllm-benchmark"
    assert next(
        row["value"]
        for row in summary["blocks"][1]["rows"]
        if row["name"] == "vllm.total_input_tokens"
    ) == str(2**53 + 1)
    assert "must not escape" not in json.dumps(summary)
    assert "private endpoint" not in json.dumps(summary)
    assert comparison["blocks"][1]["rows"][0]["ratio"] == 2.0
    assert comparison["blocks"][1]["rows"][0]["compatibility"] == "partial"
    assert comparison["blocks"][1]["rows"][0]["identity_unavailable"] == [
        "system.backend",
        "system.model",
        "system.tokenizer",
        "workload.burstiness",
        "workload.dataset_name",
        "workload.max_concurrency",
        "workload.num_prompts",
        "workload.request_rate",
        "workload.self_timed",
    ]


@settings(max_examples=12, deadline=None)
@given(
    family=st.sampled_from(
        (
            ("ttft", "time_to_first_token"),
            ("tpot", "time_per_output_token"),
            ("itl", "inter_token_latency"),
            ("e2el", "end_to_end_latency"),
        )
    ),
    rank=st.integers(0, 100),
    latency=st.integers(1, 1_000),
    conflict=st.booleans(),
)
@example(family=("ttft", "time_to_first_token"), rank=95, latency=3, conflict=False)
@example(family=("itl", "inter_token_latency"), rank=95, latency=3, conflict=True)
def test_vllm_percentile_rank_identifies_one_aggregate(
    family: tuple[str, str], rank: int, latency: int, conflict: bool
) -> None:
    field, metric_name = family
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for index in range(2):
            payload = _vllm_payload()
            metrics = payload["metrics"]
            assert isinstance(metrics, dict)
            other = "itl" if field == "ttft" else "ttft"
            metrics[f"percentiles_{other}_ms"] = [[rank, latency + 10]]
            entries: list[list[int | float]] = [[rank, latency]]
            metrics[f"percentiles_{field}_ms"] = entries
            if index == 1:
                entries.append([float(rank), latency + int(conflict)])
            path = root / f"{index}.json"
            path.write_text(json.dumps(payload))
            sources.append(PathSource(path=str(path), format="vllm-benchmark"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            metric = {"metric": f"vllm.{metric_name}.p{rank}_ms"}
            if conflict:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("compare_inference", sources, metric)
                assert failure.value.code == "DECODE_FAILURE"
            else:
                result = runtime.analyze("compare_inference", sources, metric)
                row = result["blocks"][1]["rows"][0]
                assert row["baseline_samples"] == row["candidate_samples"] == 1
                assert row["baseline_mean"] == row["candidate_mean"] == latency
        finally:
            runtime.close()


@settings(max_examples=24, deadline=None)
@given(st.integers(1, 2**62), st.integers(1, 2**62))
@example(2**53, 2**53 + 1)
@example(2**54, 2**54)
def test_vllm_comparison_keeps_native_measurements_and_time_scales(
    baseline: int, candidate: int
) -> None:
    with TemporaryDirectory() as directory:
        sources = []
        for index, value in enumerate((baseline, candidate)):
            path = Path(directory) / f"{index}.json"
            payload = _vllm_payload(throughput=value, input_tokens=value)
            scale = float(value) if index == 1 and float(value) == value else value
            payload.update(actual_duration=value, time_scale=scale)
            path.write_text(json.dumps(payload))
            sources.append(PathSource(path=str(path), format="vllm-benchmark"))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            for metric in ("total_input_tokens", "request_throughput", "duration_seconds"):
                result = runtime.analyze(
                    "compare_inference",
                    sources,
                    {"metric": f"vllm.{metric}", "allow_heterogeneous": True},
                )
                row = result["blocks"][1]["rows"][0]
                assert (int(row["baseline_mean"]), int(row["candidate_mean"])) == (
                    baseline,
                    candidate,
                )
                assert row["ratio"] == float(Fraction(candidate, baseline))
                assert ("workload.time_scale" in row["identity_differences"]) == (
                    baseline != candidate
                )
        finally:
            runtime.close()


def test_inference_comparison_rejects_unrepresentable_derived_ratio(tmp_path: Path) -> None:
    paths = [tmp_path / "baseline.json", tmp_path / "candidate.json"]
    for path, value in zip(paths, (1e-308, 1e308), strict=True):
        path.write_text(json.dumps(_vllm_payload(throughput=value)))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "compare_inference",
                [PathSource(path=str(path), format="vllm-benchmark") for path in paths],
                {},
            )
        assert failure.value.code == "LIMIT_EXCEEDED"
        for path in paths:
            assert runtime.analyze(
                "summarize_inference", [PathSource(path=str(path), format="vllm-benchmark")], {}
            )["coverage"]["complete"]
    finally:
        runtime.close()


@pytest.mark.parametrize("format_name", ["vllm-benchmark", "sglang-benchmark"])
def test_inference_rejects_unrepresentable_measured_values(
    tmp_path: Path, format_name: str
) -> None:
    artifact = tmp_path / "metrics.json"
    if format_name == "vllm-benchmark":
        payload = _vllm_payload()
        payload["metrics"]["percentiles_ttft_ms"] = [[95, 10**400]]  # type: ignore[index]
    else:
        payload = {
            "duration": 1,
            "completed": 1,
            "total_input_tokens": 2,
            "total_output_tokens": 1,
            "request_throughput": 10**400,
        }
    artifact.write_text(json.dumps(payload))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_inference", [PathSource(path=str(artifact), format=format_name)], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


def test_inference_compare_rejects_known_differences_unless_explicit(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline_payload = _vllm_payload(throughput=5.0)
    baseline_payload.update({"model": "model-a", "dataset_name": "set-a"})
    metrics = _vllm_payload(throughput=10.0)["metrics"]
    assert isinstance(metrics, dict)
    # A flat bench serve export only reports the requested latency families.
    candidate_payload = {
        **{k: v for k, v in metrics.items() if not k.endswith("_e2el_ms")},
        "model_id": "model-b",
        "dataset_name": "set-b",
        "duration": 1.0,
        "p99.5_ttft_ms": 5.0,
    }
    baseline.write_text(json.dumps(baseline_payload))
    candidate.write_text(json.dumps(candidate_payload))
    sources = [
        PathSource(path=str(baseline), format="vllm-benchmark"),
        PathSource(path=str(candidate), format="vllm-benchmark"),
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        summary = runtime.analyze("summarize_inference", sources[1:], {})
        values = {r["name"]: r["value"] for r in summary["blocks"][1]["rows"]}
        assert values["vllm.time_to_first_token.p99.5_ms"] == 5.0
        assert not any("end_to_end_latency" in name for name in values)
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "compare_inference",
                sources,
                {"metric": "vllm.request_throughput"},
            )
        exploratory = runtime.analyze(
            "compare_inference",
            sources,
            {"metric": "vllm.request_throughput", "allow_heterogeneous": True},
        )
    finally:
        runtime.close()

    assert failure.value.code == "INVALID_INPUT"
    assert failure.value.details == {"differing_fields": ["system.model", "workload.dataset_name"]}
    row = exploratory["blocks"][1]["rows"][0]
    assert row["ratio"] == 2.0
    assert row["compatibility"] == "heterogeneous"
    assert set(row["identity_differences"]) == {"system.model", "workload.dataset_name"}
    assert "model-a" not in json.dumps(exploratory)
    assert "model-b" not in json.dumps(exploratory)


@settings(max_examples=20, deadline=None)
@given(
    backends=st.lists(st.sampled_from((None, "local", "remote")), min_size=3, max_size=3),
    baseline_index=st.integers(0, 2),
)
@example(backends=["local", "local", "remote"], baseline_index=0)
@example(backends=["local", None, "remote"], baseline_index=2)
def test_inference_row_compatibility_depends_on_its_pair(
    backends: list[str | None], baseline_index: int
) -> None:
    with TemporaryDirectory() as directory:
        sources = []
        for index, backend in enumerate(backends):
            payload = _vllm_payload()
            payload.update(
                model="model-a",
                tokenizer="t",
                dataset_name="d",
                request_rate=1,
                burstiness=1,
                max_concurrency=1,
                num_prompts=2,
            )
            if backend is not None:
                payload["backend"] = backend
            path = Path(directory) / f"{index}.json"
            path.write_text(json.dumps(payload))
            sources.append(PathSource(path=str(path), format="vllm-benchmark"))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            result = runtime.analyze(
                "compare_inference",
                sources,
                {"baseline_index": baseline_index, "allow_heterogeneous": True},
            )
        finally:
            runtime.close()
    baseline = backends[baseline_index]
    for row in result["blocks"][1]["rows"]:
        candidate = backends[row["candidate_index"]]
        unavailable = baseline is None or candidate is None
        different = not unavailable and baseline != candidate
        expected = "partial" if unavailable else "heterogeneous" if different else "compatible"
        assert row["compatibility"] == expected
        assert row["identity_unavailable"] == (["system.backend"] if unavailable else [])
        assert set(row["identity_differences"]) == ({"system.backend"} if different else set())
        if different:
            all_digests = result["blocks"][0]["values"]["identity_differences"]["system.backend"]
            assert row["identity_differences"]["system.backend"] == [
                all_digests[baseline_index],
                all_digests[row["candidate_index"]],
            ]


@pytest.mark.parametrize(
    ("format_name", "metric"),
    [("vllm-benchmark", "value"), ("sglang-benchmark", "value"), ("mooncake-trace", "line_index")],
)
def test_inference_metric_must_identify_a_measurement(
    tmp_path: Path, format_name: str, metric: str
) -> None:
    payload = {
        "vllm-benchmark": _vllm_payload(),
        "sglang-benchmark": {
            "duration": 1,
            "completed": 1,
            "total_input_tokens": 2,
            "total_output_tokens": 3,
        },
        "mooncake-trace": {"timestamp": 11, "input_length": 2, "output_length": 3},
    }[format_name]
    artifact = tmp_path / "input.json"
    artifact.write_text(json.dumps(payload))
    source = PathSource(path=str(artifact), format=format_name)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("compare_inference", [source, source], {"metric": metric})
        assert failure.value.code == "INVALID_INPUT"
    finally:
        runtime.close()


@given(baseline=st.integers(1, 16), candidate=st.integers(1, 16), change_cap=st.booleans())
@example(baseline=4, candidate=8, change_cap=False)
@example(baseline=4, candidate=4, change_cap=True)
@settings(max_examples=12, deadline=None)
def test_sglang_comparison_separates_measured_concurrency_from_the_configured_cap(
    baseline: int, candidate: int, change_cap: bool
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for name, measured, cap in (
            ("baseline", baseline, 4),
            ("candidate", candidate, 5 if change_cap else 4),
        ):
            path = root / f"{name}.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "duration": 1,
                        "num_prompts": 8,
                        "completed": 8,
                        "total_input_tokens": 16,
                        "total_output_tokens": 24,
                        "model": "m",
                        "tokenizer": "t",
                        "backend": "b",
                        "dataset_name": "d",
                        "request_rate": 8,
                        "max_concurrency": cap,
                        "concurrency": measured / 4,
                    }
                )
                + "\n"
            )
            sources.append(PathSource(path=str(path), format="sglang-benchmark"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            if change_cap:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("compare_inference", sources, {"metric": "sglang.concurrency"})
                assert failure.value.code == "INVALID_INPUT"
                assert failure.value.details == {"differing_fields": ["workload.max_concurrency"]}
            else:
                result = runtime.analyze(
                    "compare_inference", sources, {"metric": "sglang.concurrency"}
                )
                (row,) = result["blocks"][1]["rows"]
                assert row["compatibility"] == "compatible"
                assert (row["baseline_mean"], row["candidate_mean"], row["ratio"]) == (
                    baseline / 4,
                    candidate / 4,
                    candidate / baseline,
                )
        finally:
            runtime.close()


@pytest.mark.parametrize("accept_length", [None, 0, 2.5])
def test_sglang_rejects_detailed_output_and_projects_scalars(
    tmp_path: Path, accept_length: float | None
) -> None:
    # #203: check the entire supported aggregate vocabulary, including lookalike fields.
    units = {
        ("s", "aggregate"): ["duration"],
        ("requests", "count"): ["completed", "num_prompts"],
        ("tokens", "sum"): ["total_input_tokens", "total_output_tokens"],
        ("requests/sec", "rate"): ["request_throughput"],
        ("tokens/sec", "rate"): ["input_throughput", "output_throughput", "total_throughput"],
        ("dimensionless", "mean"): ["concurrency"],
    }
    if accept_length is not None:
        units["tokens", "mean"] = ["accept_length"]
    for statistic in ("mean", "median", "std", "p90", "p95", "p99"):
        aggregation = "percentile" if statistic.startswith("p") else statistic
        units.setdefault(("ms", aggregation), []).extend(
            f"{statistic}_{family}_ms" for family in ("e2e_latency", "ttft", "tpot", "itl")
        )
    expected = {f"sglang.{name}": pair for pair, names in units.items() for name in names}
    payload: dict[str, Any] = {name: 2 for names in units.values() for name in names}
    payload.update(
        total_input_tokens=2**53 + 1,
        accept_length=accept_length,
        request_rate=math.inf,
        unknown_throughput=99,
        p99_unknown_ms=55,
    )
    if accept_length != 0:
        for section in ("server_info", "steady_state", "cache_report"):
            payload[section] = {"args": ["private-marker"]}
    path = tmp_path / "export.jsonl"
    path.write_text(json.dumps(payload) + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    source = PathSource(path=str(path), format="sglang-benchmark")
    try:
        result = runtime.analyze("summarize_inference", [source], {})
        rows = result["blocks"][1]["rows"]
        assert len(rows) == len(expected)
        assert {row["name"]: (row["unit"], row["aggregation"]) for row in rows} == expected
        assert "private-marker" not in json.dumps(result)
        assert "workload.request_rate" in result["blocks"][0]["values"]["comparison_identity"]
        for row in rows:
            value = payload[row["name"].removeprefix("sglang.")]
            assert row["value"] == (str(value) if value > 2**53 - 1 else value)
        for field in ("generated_texts", "unknown_detail"):
            path.write_text(json.dumps({**payload, field: ["secret"]}))
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_inference", [source], {})
            assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


def test_mooncake_trace_is_streamed_without_sensitive_payloads(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "timestamp": 0,
                    "input_length": 2**53 + 1,
                    "output_length": 2,
                    "hash_ids": [1, 2],
                    "messages": [{"content": "secret prompt"}],
                },
                {
                    "timestamp": 5,
                    "input_length": 20,
                    "output_length": 4,
                    "hash_ids": [3],
                },
            )
        )
        + "\n"
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "summarize_inference",
            [PathSource(path=str(trace), format="mooncake-trace")],
            {},
        )
    finally:
        runtime.close()

    assert result["blocks"][0]["values"]["request_count"] == 2
    assert result["blocks"][1]["rows"][0]["prefix_hash_count"] == 2
    assert result["blocks"][1]["rows"][0]["input_length"] == str(2**53 + 1)
    assert "secret prompt" not in json.dumps(result)
    assert not (tmp_path / ".flameox").exists()


@settings(max_examples=20, deadline=None)
@given(st.lists(st.integers(0, 100), min_size=2, max_size=40))
@example([0, 8, 7, 6, 5])
def test_mooncake_summary_counts_all_requests_and_bounds_timestamp_diagnostics(
    timestamps: list[int],
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        trace = root / "trace.jsonl"
        # Empty lines are valid separators. Report native line indices so the
        # first regression can be located even when it falls outside the page.
        trace.write_text(
            "\n\n".join(
                json.dumps({"timestamp": stamp, "input_length": i, "output_length": i * 2})
                for i, stamp in enumerate(timestamps)
            )
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "summarize_inference",
                [PathSource(path=str(trace), format="mooncake-trace")],
                {},
                limits=RequestLimits(max_rows=1),
            )
        finally:
            runtime.close()

    regressions = [i for i in range(1, len(timestamps)) if timestamps[i] < timestamps[i - 1]]
    metrics = result["blocks"][0]["values"]
    assert metrics["request_count"] == len(timestamps)
    assert metrics["max_input_length"] == len(timestamps) - 1
    assert metrics["max_output_length"] == 2 * (len(timestamps) - 1)
    assert result["coverage"]["complete"] is False
    warnings = [item for item in result["limitations"] if "regress" in item]
    if regressions:
        assert len(warnings) == 1
        assert f"line index {2 * regressions[0]}." in warnings[0]
    else:
        assert warnings == []
    assert metrics["timestamp_regressions"] == len(regressions)


@pytest.mark.optional
@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(last_tokens=st.integers(min_value=2, max_value=10_000))
@example(last_tokens=2)
def test_aiperf_workload_identity_requires_the_full_request_population(last_tokens: int) -> None:
    pytest.importorskip("aiperf")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        export = root / "profile_export.jsonl"
        record: dict[str, Any] = {
            "metadata": {
                "session_num": 1,
                "request_start_ns": 1,
                "request_end_ns": 2,
                "worker_id": "0",
                "record_processor_id": "0",
                "benchmark_phase": "profiling",
            },
            "metrics": {
                "input_sequence_length": {"value": 1, "unit": "tokens"},
                "output_sequence_length": {"value": 1, "unit": "tokens"},
            },
        }
        native = json.dumps(record) + "\n"
        record["metadata"]["credit_issued_ns"] = 1
        record["metrics"]["input_sequence_length"]["value"] = last_tokens
        suffix = json.dumps(record) + "\n"
        population = MAX_ROWS + 2
        export.write_text(native * (population - 1) + suffix)
        source = PathSource(path=str(export), format="aiperf")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            clipped = runtime.analyze(
                "summarize_inference", [source], {}, limits=RequestLimits(max_rows=1)
            )
            metrics = clipped["blocks"][0]["values"]
            projected = metrics["request_count"]
            assert 0 < projected < population
            assert metrics["comparison_identity"] == {}
            assert "workload" in metrics["comparison_identity_unavailable"]
            assert metrics["request_metrics_scope"] == "projected_requests"
            assert metrics["input_tokens"] == projected
            export.write_text(native + suffix)
            page = runtime.analyze(
                "summarize_inference", [source], {}, limits=RequestLimits(max_rows=1)
            )
            metrics = page["blocks"][0]["values"]
            assert page["continuation"] is not None
            assert metrics["request_metrics_scope"] == "all_requests"
            assert metrics["input_tokens"] == 1 + last_tokens
            identity = metrics["comparison_identity"]["workload"]
            export.write_text(suffix + native)
            reordered = runtime.analyze("summarize_inference", [source], {})
            assert [r["input_tokens"] for r in reordered["blocks"][1]["rows"]] == [last_tokens, 1]
            assert reordered["blocks"][0]["values"]["comparison_identity"]["workload"] == identity
            export.write_text(suffix + native + native)
            repeated = runtime.analyze("summarize_inference", [source], {})
            assert repeated["blocks"][0]["values"]["comparison_identity"]["workload"] != identity
            assert "workload" in metrics["comparison_identity"]
            assert "workload" not in metrics["comparison_identity_unavailable"]
        finally:
            runtime.close()


@pytest.mark.optional
@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(last_tokens=st.integers(2, 10_000), ttft=st.integers(0, 2**55), gap=st.integers(0, 3))
@example(last_tokens=2, ttft=2**53 + 1, gap=0)
@example(last_tokens=2, ttft=2**52, gap=1)
@example(last_tokens=2, ttft=0, gap=1)
def test_aiperf_summary_uses_exact_values_from_the_projected_population(
    last_tokens: int, ttft: int, gap: int
) -> None:
    pytest.importorskip("aiperf")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        export = root / "profile_export.jsonl"
        record: dict[str, Any] = {
            "metadata": {
                "session_num": 1,
                "request_start_ns": 1,
                "request_end_ns": 2,
                "worker_id": "0",
                "record_processor_id": "0",
                "benchmark_phase": "profiling",
            },
            "metrics": {
                "input_sequence_length": {"value": 1, "unit": "tokens"},
                "output_sequence_length": {"value": 1, "unit": "tokens"},
                "time_to_first_token": {"value": ttft, "unit": "ns"},
            },
        }
        native = json.dumps(record) + "\n"
        record["metrics"]["input_sequence_length"]["value"] = last_tokens
        record["metrics"]["time_to_first_token"]["value"] += gap
        suffix = json.dumps(record) + "\n"
        population = MAX_ROWS + 2
        export.write_text(native * (population - 1) + suffix)
        source = PathSource(path=str(export), format="aiperf")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            clipped = runtime.analyze(
                "summarize_inference", [source], {}, limits=RequestLimits(max_rows=1)
            )
            metrics = clipped["blocks"][0]["values"]
            projected = metrics["request_count"]
            assert 0 < projected < population
            assert metrics["comparison_identity"] == {}
            assert "workload" in metrics["comparison_identity_unavailable"]
            assert metrics["request_metrics_scope"] == "projected_requests"
            assert Fraction(metrics["median_ttft_ns"]) == ttft
            assert metrics["input_tokens"] == projected
            export.write_text(native + suffix)
            page = runtime.analyze(
                "summarize_inference", [source], {}, limits=RequestLimits(max_rows=1)
            )
            metrics = page["blocks"][0]["values"]
            assert page["continuation"] is not None
            assert metrics["request_metrics_scope"] == "all_requests"
            assert Fraction(metrics["median_ttft_ns"]) == Fraction(2 * ttft + gap, 2)
            assert metrics["input_tokens"] == 1 + last_tokens
            assert "workload" in metrics["comparison_identity"]
            assert "workload" not in metrics["comparison_identity_unavailable"]
        finally:
            runtime.close()


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_aiperf_retains_empty_metric_failures_without_inventing_counts(
    tmp_path: Path, cancelled: bool, mixed: bool
) -> None:
    pytest.importorskip("aiperf")
    export = tmp_path / "native.jsonl"
    metadata = {
        "session_num": 7,
        "request_start_ns": 125,
        "request_end_ns": 250,
        "worker_id": "worker-0",
        "record_processor_id": "processor-0",
        "benchmark_phase": "profiling",
        "was_cancelled": cancelled,
    }
    records: list[dict[str, Any]] = [
        {
            "metadata": metadata,
            "metrics": {},
            "error": None
            if cancelled
            else {"type": "TimeoutError", "code": 408, "message": "PRIVATE_ERROR_TEXT"},
            "raw_prompt": "PRIVATE_PROMPT",
        }
    ]
    if mixed:
        records.append(
            {
                "metadata": {**metadata, "session_num": 8, "was_cancelled": False},
                "metrics": {
                    "input_sequence_length": {"value": 20, "unit": "tokens"},
                    "output_sequence_length": {"value": 3, "unit": "tokens"},
                    "request_latency": {"value": 10, "unit": "ms"},
                },
                "error": None,
            }
        )
    export.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        sources = [PathSource(path=str(export), format="aiperf")]
        result = runtime.analyze("summarize_inference", sources, {})
        metrics = result["blocks"][0]["values"]
        assert metrics["request_count"] == len(records)
        assert metrics["successful_requests"] == int(mixed)
        assert metrics["input_tokens"] is None
        assert metrics["output_tokens"] is None
        assert metrics["requests_missing_input_tokens"] == 1
        assert metrics["comparison_identity"] == {}
        assert set(metrics["comparison_identity_unavailable"]) == {"system", "workload"}
        row = result["blocks"][1]["rows"][0]
        assert row["outcome"] == ("cancelled" if cancelled else "failed")
        assert row["input_tokens"] is None and row["output_tokens"] is None
        assert row["latency_ns"] is None and row["tpot_ns"] is None
        assert "PRIVATE_" not in json.dumps(result)
        if mixed:
            compared = runtime.analyze("compare_inference", sources * 2, {})
            comparison = compared["blocks"][1]["rows"][0]
            assert comparison["ratio"] == 1
            assert comparison["baseline_samples"] == 1
            assert comparison["compatibility"] == "partial"
            assert "workload" in comparison["identity_unavailable"]
    finally:
        runtime.close()


def _aiperf_record() -> dict[str, Any]:
    return {
        "metadata": {
            "session_num": 7,
            "x_request_id": "request-7",
            "conversation_id": "conversation-a",
            "turn_index": 2,
            "request_start_ns": 125,
            "request_end_ns": 10_000_125,
            "worker_id": "worker-0",
            "record_processor_id": "processor-0",
            "benchmark_phase": "profiling",
            "was_cancelled": False,
        },
        "metrics": {
            "input_sequence_length": {"value": 20, "unit": "tokens"},
            "output_sequence_length": {"value": 3, "unit": "tokens"},
            "time_to_first_token": {"value": 2, "unit": "ms"},
            "request_latency": {"value": 10, "unit": "ms"},
        },
        "error": None,
        "raw_prompt": "must never leave the isolated reader",
    }


@pytest.mark.optional
@pytest.mark.process
def test_aiperf_runtime_comparison_uses_prompt_free_request_metrics(tmp_path: Path) -> None:
    pytest.importorskip("aiperf")

    def write_export(path: Path, latencies_ms: tuple[int, int]) -> None:
        records = []
        for index, latency_ms in enumerate(latencies_ms):
            record = _aiperf_record()
            record["metadata"].update(
                session_num=index + 1,
                x_request_id=f"request-{index}",
                conversation_id=f"conversation-{index}",
                turn_index=index,
                request_start_ns=1_000 + index,
                request_end_ns=1_000_000 + latency_ms * 1_000_000,
            )
            record["metrics"]["request_latency"]["value"] = latency_ms
            records.append(record)
        path.write_text("\n".join(json.dumps(record) for record in records) + "\n")

    baseline = tmp_path / "baseline.aiperf.jsonl"
    candidate = tmp_path / "candidate.aiperf.jsonl"
    write_export(baseline, (10, 14))
    write_export(candidate, (5, 7))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "compare_inference",
            [
                PathSource(path=str(baseline), format="aiperf", producer="aiperf"),
                PathSource(path=str(candidate), format="aiperf", producer="aiperf"),
            ],
            {"metric": "latency_ns"},
        )
    finally:
        runtime.close()

    assert result["provider"]["id"] == "aiperf"
    assert result["blocks"][1]["rows"] == [
        {
            "metric": "latency_ns",
            "baseline_index": 0,
            "candidate_index": 1,
            "baseline_mean": 12_000_000,
            "candidate_mean": 6_000_000,
            "ratio": 0.5,
            "baseline_samples": 2,
            "candidate_samples": 2,
            "compatibility": "partial",
            "identity_differences": {},
            "identity_unavailable": ["system"],
        }
    ]
    assert "must never leave the isolated reader" not in json.dumps(result)
    assert not (tmp_path / ".flameox").exists()


def test_aiperf_rejects_records_with_duplicate_members(tmp_path: Path) -> None:
    pytest.importorskip("aiperf")
    text = json.dumps(_aiperf_record()).replace(
        '"request_latency": {"value": 10, "unit": "ms"}',
        '"request_latency": {"value": 10, "unit": "ms"}, '
        '"request_latency": {"value": 99, "unit": "ms"}',
    )
    assert text.count("request_latency") == 2
    export = tmp_path / "duplicate.aiperf.jsonl"
    export.write_text(text + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_inference",
                [PathSource(path=str(export), format="aiperf", producer="aiperf")],
                {},
            )
    finally:
        runtime.close()
    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.process
def test_aiperf_analysis_reports_missing_optional_package_as_unavailable(
    tmp_path: Path,
) -> None:
    if importlib.util.find_spec("aiperf") is not None:
        pytest.skip("AIPerf is installed; its successful analysis path is covered separately")

    export = tmp_path / "missing-reader.aiperf.jsonl"
    export.write_text(json.dumps(_aiperf_record()) + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_inference",
                [PathSource(path=str(export), format="aiperf", producer="aiperf")],
                {},
            )
    finally:
        runtime.close()

    assert failure.value.code == "UNAVAILABLE_CAPABILITY"
    assert "uv sync --extra inference" in failure.value.message


@pytest.mark.optional
@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(whole=st.integers(0, 1_000_000), unit=st.sampled_from(["us", "µs", "ms", "s"]))
@example(whole=100_004, unit="us")
def test_aiperf_unit_conversion_rounds_once_to_nearest_nanosecond(whole: int, unit: str) -> None:
    pytest.importorskip("aiperf")
    factor = {"us": 1000, "µs": 1000, "ms": 10**6, "s": 10**9}[unit]
    midpoint = (whole + 0.5) / factor
    values = [math.nextafter(midpoint, 0), midpoint, math.nextafter(midpoint, math.inf)]
    records = []
    for value in values:
        record = _aiperf_record()
        record["metrics"].update(
            request_latency={"value": value, "unit": unit},
            time_to_first_token={"value": 0, "unit": "ns"},
            output_sequence_length={"value": 2, "unit": "tokens"},
        )
        records.append(json.dumps(record))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "requests.jsonl"
        path.write_text("\n".join(records))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            page = runtime.analyze(
                "summarize_inference", [PathSource(path=str(path), format="aiperf")], {}
            )
        finally:
            runtime.close()
    for row, value in zip(page["blocks"][1]["rows"], values, strict=True):
        observed = row["latency_ns"]
        error = abs(Fraction(value) * factor - observed)
        assert error <= Fraction(1, 2)
        if error == Fraction(1, 2):
            assert observed % 2 == 0
        assert row["tpot_ns"] == observed


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("mode", ["exact", "scaled_overflow", "giant_tokens", "giant_duration"])
def test_aiperf_export_is_projected_without_prompts_or_repository(
    tmp_path: Path, mode: str
) -> None:
    pytest.importorskip("aiperf")
    export = tmp_path / "profile_export.jsonl"
    payload = _aiperf_record()
    metrics = payload["metrics"]
    if mode == "exact":
        metrics["input_sequence_length"]["value"] = 2**53 + 1
        metrics["output_sequence_length"]["value"] = 2
        metrics["request_latency"] = {"value": 2**53 + 1, "unit": "ns"}
    elif mode == "scaled_overflow":
        metrics["request_latency"] = {"value": 1e308, "unit": "s"}
    elif mode == "giant_tokens":
        metrics["input_sequence_length"]["value"] = 10**400
    else:
        metrics["request_latency"] = {"value": 10**400, "unit": "ns"}
    export.write_text(json.dumps(payload) + "\n")
    native = export.read_bytes()
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        if mode in {"scaled_overflow", "giant_duration"}:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_inference", [PathSource(path=str(export), format="aiperf")], {}
                )
            assert failure.value.code == "DECODE_FAILURE"
            assert export.read_bytes() == native
            assert not (tmp_path / ".flameox").exists()
            return
        result = runtime.analyze(
            "summarize_inference",
            [PathSource(path=str(export), format="aiperf", producer="aiperf")],
            {},
        )
        if mode == "exact":
            candidate = tmp_path / "candidate.jsonl"
            metrics["input_sequence_length"]["value"] = 2**53 + 3
            candidate.write_text(json.dumps(payload) + "\n")
            compared = runtime.analyze(
                "compare_inference",
                [PathSource(path=str(path), format="aiperf") for path in (export, candidate)],
                {"metric": "input_tokens", "allow_heterogeneous": True},
            )
            compared_row = compared["blocks"][1]["rows"][0]
            assert compared_row["baseline_mean"] == str(2**53 + 1)
            assert compared_row["candidate_mean"] == str(2**53 + 3)
            assert compared_row["ratio"] == float(Fraction(2**53 + 3, 2**53 + 1))
        if mode == "giant_tokens":
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "compare_inference",
                    [PathSource(path=str(export), format="aiperf")] * 2,
                    {"metric": "input_tokens"},
                )
            assert failure.value.code == "LIMIT_EXCEEDED"
    finally:
        runtime.close()

    row = result["blocks"][1]["rows"][0]
    assert row["input_tokens"] == str(2**53 + 1 if mode == "exact" else 10**400)
    if mode == "exact":
        assert row["latency_ns"] == str(2**53 + 1)
        assert row["tpot_ns"] == 2**53 + 1 - 2_000_000
    assert export.read_bytes() == native
    assert result["provider"]["id"] == "aiperf"
    assert result["blocks"][0]["values"]["median_ttft_ns"] == 2_000_000
    assert result["blocks"][1]["rows"][0]["source_request_id"] == "conversation-a:2"
    assert "raw_prompt" not in json.dumps(result)
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.parametrize("format_name", ["vllm-benchmark", "sglang-benchmark"])
def test_inference_rejects_invalid_unicode_identity_without_leaking_native_text(
    tmp_path: Path, format_name: str
) -> None:
    payload: dict[str, object] = (
        _vllm_payload()
        if format_name == "vllm-benchmark"
        else {"duration": 1, "completed": 1, "total_input_tokens": 1, "total_output_tokens": 1}
    )
    payload["model"] = "\ud800"
    artifact = tmp_path / "native.json"
    artifact.write_text(json.dumps(payload))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_inference", [PathSource(path=str(artifact), format=format_name)], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("format_name,line_limit", [("mooncake", 65_536), ("aiperf", 1_048_576)])
@pytest.mark.parametrize("prefix", ["", "\n", " "])
def test_inference_line_bounds_apply_before_whitespace_skipping(
    tmp_path: Path, format_name: str, line_limit: int, prefix: str
) -> None:
    if format_name == "aiperf":
        pytest.importorskip("aiperf")
        native = {
            "metadata": {
                "session_num": 0,
                "was_cancelled": False,
                "request_start_ns": 1,
                "request_end_ns": 2,
                "worker_id": "worker-0",
                "record_processor_id": "processor-0",
                "benchmark_phase": "profiling",
            },
            "metrics": {},
            "error": {"type": "TimeoutError", "message": "timeout"},
        }
    else:
        native = {"timestamp": 0, "input_length": 1, "output_length": 1}
    artifact = tmp_path / "native.jsonl"
    artifact.write_text(json.dumps(native) + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        sources = [
            PathSource(
                path=str(artifact), format="aiperf" if format_name == "aiperf" else "mooncake-trace"
            )
        ]
        admitted = runtime.analyze("summarize_inference", sources, {})
        assert admitted["blocks"][1]["rows"][0]["line_index"] == 0
        artifact.write_text(prefix + " " * (line_limit + 1) + json.dumps(native) + "\n")
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_inference",
                sources,
                {},
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "candidate_prefix", [[1234567, 2345678], [2345678, 1234567], [3456789, 4567890]]
)
def test_mooncake_comparison_preserves_prefix_reuse_identity(
    tmp_path: Path, candidate_prefix: list[int]
) -> None:
    sources = []
    changed_prefixes = candidate_prefix != [1234567, 2345678]
    for name, prefixes in (
        ("baseline", [[1234567, 2345678], [1234567, 2345678]]),
        (
            "candidate",
            [[1234567, 2345678], candidate_prefix],
        ),
    ):
        trace = tmp_path / f"{name}.jsonl"
        trace.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp": index,
                        "input_length": 1024,
                        "output_length": 2,
                        "hash_ids": hashes,
                    }
                )
                for index, hashes in enumerate(prefixes)
            )
            + "\n"
        )
        sources.append(PathSource(path=str(trace), format="mooncake-trace"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if changed_prefixes:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("compare_inference", sources, {})
            assert failure.value.code == "INVALID_INPUT"
            assert failure.value.details == {"differing_fields": ["workload"]}
        comparison = runtime.analyze(
            "compare_inference", sources, {"allow_heterogeneous": changed_prefixes}
        )
        row = comparison["blocks"][1]["rows"][0]
        assert row["compatibility"] == ("heterogeneous" if changed_prefixes else "partial")
        assert set(row["identity_differences"]) == ({"workload"} if changed_prefixes else set())
        assert "hash_ids" not in json.dumps(comparison)
        assert "1234567" not in json.dumps(comparison)
    finally:
        runtime.close()


@given(
    measurement=st.one_of(
        st.just(sys.float_info.max), st.floats(min_value=0, allow_infinity=False)
    ),
    count=st.integers(2, 16),
    baseline=st.integers(0, 1),
)
@example(measurement=5e-324, count=3, baseline=0)
def test_repeating_a_measurement_preserves_its_mean_and_ratio(
    measurement: float, count: int, baseline: int
) -> None:
    from flameox.providers.inference_comparison import mean_ratios

    expected = (measurement, 1.0 if measurement else None)
    assert mean_ratios([[measurement] * count, [measurement]], baseline) == [expected, expected]
    diluted = [measurement] + [0.0] * (count - 1)
    ratios = mean_ratios([diluted, diluted], baseline)
    assert all(ratio == expected[1] for _, ratio in ratios)


@given(
    separators=st.text(alphabet="\u0085\u2028\u2029", min_size=1, max_size=6),
    newline=st.sampled_from(("\n", "\r\n")),
)
@settings(max_examples=12, deadline=None)
def test_sglang_unicode_escaping_preserves_aggregate_evidence(
    separators: str, newline: str
) -> None:
    record = {
        "duration": 1,
        "completed": 1,
        "total_input_tokens": 4,
        "total_output_tokens": 2,
        "model": f"model{separators}v1",
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        export = root / "aggregate.jsonl"
        sources = [PathSource(path=str(export), format="sglang-benchmark")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            escaped = json.dumps(record, ensure_ascii=True)
            literal = json.dumps(record, ensure_ascii=False)
            export.write_bytes((escaped + newline).encode())
            expected = runtime.analyze("summarize_inference", sources, {})
            export.write_bytes((literal + newline).encode())
            actual = runtime.analyze("summarize_inference", sources, {})
            assert actual["blocks"] == expected["blocks"]
            export.write_bytes((literal + newline + escaped).encode())
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_inference", sources, {})
            assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.parametrize("format_name", ["vllm-benchmark", "sglang-benchmark", "mooncake-trace"])
def test_inference_export_readers_use_admitted_bytes(tmp_path: Path, format_name: str) -> None:
    def encode(value: int) -> bytes:
        if format_name == "vllm-benchmark":
            document = _vllm_payload(throughput=float(value))
        elif format_name == "sglang-benchmark":
            document = {
                "duration": 1.0,
                "completed": 2,
                "total_input_tokens": 3,
                "total_output_tokens": 4,
                "request_throughput": float(value),
            }
        else:
            document = {"timestamp": 0, "input_length": value, "output_length": 2}
        return (json.dumps(document) + "\n").encode()

    artifact = tmp_path / "native.json"
    original, revised = encode(2), encode(3)
    artifact.write_bytes(original)
    sources = [PathSource(path=str(artifact), format=format_name)]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        assert_rejects_revision(
            runtime, runtime.inference_exports, "summarize_inference", sources[0], artifact, revised
        )
        projected = []
        for payload in (original, revised):
            artifact.write_bytes(payload)
            result = runtime.analyze("summarize_inference", sources, {})
            projected.append(result["blocks"][1]["rows"])
            assert artifact.read_bytes() == payload
        assert projected[0] != projected[1]
    finally:
        runtime.close()
