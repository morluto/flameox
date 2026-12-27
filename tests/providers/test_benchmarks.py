from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pyperf
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    MAX_ROWS,
    CaptureTarget,
    EvidenceSource,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)


def _write_pyperf_suite(
    path: Path,
    values: list[float],
    *,
    unit: str = "second",
    warmups: Sequence[tuple[int, float]] = (),
) -> None:
    run = pyperf.Run(
        values,
        warmups=warmups,
        metadata={"name": "workload", "unit": unit, "loops": 1},
        collect_metadata=False,
    )
    pyperf.BenchmarkSuite([pyperf.Benchmark([run])]).dump(str(path), replace=True)


def _write_benchmark_samples(
    path: Path, values: Sequence[int | float], *, series_fields: dict[str, object] | None = None
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "flameox.benchmark-samples.v1",
                "producer": "example-benchmark",
                "producer_version": "1.0",
                "benchmarks": [
                    {
                        "name": "operation",
                        "unit": "ns",
                        "measurement_clock": "host_monotonic",
                        "synchronization": "not_required",
                        "samples": values,
                        **(series_fields or {}),
                    }
                ],
            }
        )
    )


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(
    member=st.sampled_from(["samples", "elements"]),
    value=st.integers(min_value=0, max_value=2**63 - 1),
)
@example(member="samples", value=303)
@example(member="elements", value=20)
def test_ambiguous_benchmark_measurements_fail_import(member: str, value: int) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ambiguous.samples.json"
        _write_benchmark_samples(path, [303], series_fields={"dimensions": {"elements": "10"}})
        # Even another valid observation or dimension with an equivalent escaped key is ambiguous.
        duplicate = (
            rf'"s\u0061mples": [{value}], '
            if member == "samples"
            else rf'"\u0065lements": "{value}", '
        )
        key = f'"{member}":'
        path.write_text(path.read_text().replace(key, duplicate + key))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_benchmarks", [PathSource(path=str(path), format="samples")], {}
                )
            assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize(
    ("axis", "baseline_value", "candidate_value"),
    [
        ("scope", "process", "thread"),
        ("phase", "startup", "steady_state"),
        ("loop_count", 1, 2),
        ("intra_op_threads", 1, 2),
        ("intra_op_threads", None, 1),
        ("worker_id", "worker-a", "worker-b"),
        ("variant_id", "variant-a", "variant-b"),
    ],
)
def test_benchmark_comparison_and_scaling_keep_semantic_axes_distinct(
    tmp_path: Path, axis: str, baseline_value: str | int | None, candidate_value: str | int
) -> None:
    baseline = tmp_path / "baseline.samples.json"
    candidate = tmp_path / "candidate.samples.json"
    _write_benchmark_samples(
        baseline,
        [100],
        series_fields={
            **({axis: baseline_value} if baseline_value is not None else {}),
            "dimensions": {"elements": "10"},
        },
    )
    _write_benchmark_samples(
        candidate, [400], series_fields={axis: candidate_value, "dimensions": {"elements": "10"}}
    )
    scaling = tmp_path / "scaling.samples.json"
    document = json.loads(baseline.read_text())
    larger = json.loads(candidate.read_text())["benchmarks"][0]
    larger["dimensions"]["elements"] = "20"
    document["benchmarks"].append(larger)
    scaling.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        compared = runtime.analyze(
            "compare_benchmarks",
            [PathSource(path=str(path), format="samples") for path in (baseline, candidate)],
            {},
        )
        scaled = runtime.analyze(
            "analyze_benchmark_scaling",
            [PathSource(path=str(scaling), format="samples")],
            {"input_dimension": "elements"},
        )
    finally:
        runtime.close()
    assert compared["blocks"][0]["values"]["compatible_metric_count"] == 0
    assert compared["blocks"][0]["values"]["unmatched_identity_count"] == 2
    assert compared["blocks"][1]["rows"] == []
    rows = scaled["blocks"][1]["rows"]
    assert {row.get(axis) for row in rows} == {baseline_value, candidate_value}
    assert all(row["status"] == "inconclusive" and row["point_count"] == 1 for row in rows)


@pytest.mark.process
def test_benchmark_repeated_trials_and_blocks_pool_within_semantic_identity(tmp_path: Path) -> None:
    paths = [tmp_path / "baseline.samples.json", tmp_path / "candidate.samples.json"]
    for path, multiplier in zip(paths, (1, 2), strict=True):
        _write_benchmark_samples(path, [100])
        document = json.loads(path.read_text())
        template = document["benchmarks"][0]
        document["benchmarks"] = [
            {
                **template,
                "worker_id": "worker-a",
                "variant_id": "variant-a",
                "worker_run_index": block,
                "trial_id": f"trial-{multiplier}-{block}",
                "block_id": f"block-{block}",
                "order_in_block": multiplier,
                "dimensions": {"elements": str(elements)},
                "samples": [value * multiplier],
            }
            for elements, block, value in ((10, 0, 100), (10, 1, 300), (20, 0, 400), (20, 1, 1200))
        ]
        path.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        compared = runtime.analyze(
            "compare_benchmarks",
            [PathSource(path=str(path), format="samples") for path in paths],
            {},
        )
        scaled = runtime.analyze(
            "analyze_benchmark_scaling",
            [PathSource(path=str(paths[0]), format="samples")],
            {"input_dimension": "elements"},
        )
    finally:
        runtime.close()
    assert compared["blocks"][0]["values"]["compatible_metric_count"] == 2
    assert all(row["ratio"] == 2 for row in compared["blocks"][1]["rows"])
    assert scaled["blocks"][0]["values"]["series_count"] == 1
    row = scaled["blocks"][1]["rows"][0]
    assert row["exponent"] == pytest.approx(2)
    assert row["worker_id"] == "worker-a"
    assert row["variant_id"] == "variant-a"


def _write_scaling_samples(path: Path, scale: int = 1) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "flameox.benchmark-samples.v1",
                "producer": "example-benchmark",
                "producer_version": "1.0",
                "benchmarks": [
                    {
                        "name": "operation",
                        "unit": "ns",
                        "measurement_clock": "host_monotonic",
                        "synchronization": "not_required",
                        "dimensions": {"elements": str(elements)},
                        "samples": [scale * duration] * 1_001 + [scale * duration * 1_001],
                    }
                    for elements, duration in ((10, 100), (20, 400), (40, 1_600))
                ],
            }
        )
    )


@pytest.mark.process
@given(
    samples=st.lists(st.integers(1, 1_000_000_000), min_size=1, max_size=5),
    compressed=st.booleans(),
    near_half=st.sampled_from([None, False, True]),
)
@example(samples=[10_000_000, 12_000_000], compressed=True, near_half=None)
@example(samples=[10_000_000, 12_000_000], compressed=False, near_half=None)
@example(samples=[42], compressed=False, near_half=True)
@example(samples=[42], compressed=True, near_half=False)
@settings(max_examples=5, deadline=None)
def test_pyperf_summary_replays_native_bytes_after_restart(
    samples: list[int], compressed: bool, near_half: bool | None
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / ("benchmark.json.gz" if compressed else "benchmark.json")
        values = [
            n / 10**9
            if near_half is None
            else math.nextafter((n + 0.5) / 10**9, math.inf if near_half else 0)
            for n in samples
        ]
        _write_pyperf_suite(artifact, values)
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            result = runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(artifact), format="pyperf")], {}
            )
            assert not store.exists()
            reference = runtime.preserve_evidence(result["analysis_id"])
        finally:
            runtime.close()
        artifact.unlink()
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            replay = runtime.analyze(
                "summarize_benchmarks",
                [EvidenceSource(kind="evidence", evidence_id=reference["evidence_id"])],
                {},
            )
        finally:
            runtime.close()
    assert replay["blocks"] == result["blocks"]
    assert result["provider"]["id"] == "pyperf"
    assert result["blocks"][0]["values"]["measurement_count"] == len(samples)
    assert [row["value_int"] for row in result["blocks"][1]["rows"]] == [
        round(Fraction(value) * 10**9) for value in values
    ]


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(
    unit=st.sampled_from(["integer", "byte"]), quarters=st.integers(0, 100), extra=st.integers(1, 6)
)
@example(unit="byte", quarters=1, extra=1)
def test_pyperf_fractional_counts_survive_summary_and_comparison(
    unit: str, quarters: int, extra: int
) -> None:
    baseline = quarters + 0.25
    candidate = quarters + 0.75
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # Worker and value ordinals are local to each suite. The unmatched
        # tail must contribute to the mean, even across unequal run sizes.
        paths = [root / "base.json", root / "candidate.json"]
        _write_pyperf_suite(paths[0], [baseline, baseline], unit=unit)
        runs = [
            pyperf.Run(
                values,
                metadata={"name": "workload", "unit": unit, "loops": 1},
                collect_metadata=False,
            )
            for values in ([candidate - 0.25] * 2, [candidate + 0.25] * extra)
        ]
        pyperf.BenchmarkSuite([pyperf.Benchmark(runs)]).dump(str(paths[1]))
        sources = [PathSource(path=str(path), format="pyperf") for path in paths]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            single = runtime.analyze("summarize_benchmarks", sources[:1], {})
            comparison = runtime.analyze("compare_benchmarks", sources, {})
        finally:
            runtime.close()
    samples = single["blocks"][1]["rows"]
    assert [(r["value_int"], r["value_float"]) for r in samples] == [(None, baseline)] * 2
    (row,) = comparison["blocks"][1]["rows"]
    expected = Fraction(2 * (candidate - 0.25) + extra * (candidate + 0.25)) / (2 + extra)
    assert (row["baseline_mean"], row["candidate_mean"], row["ratio"]) == (
        baseline,
        float(expected),
        float(expected / Fraction(baseline)),
    )


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(
    position=st.sampled_from((0, MAX_ROWS, MAX_ROWS + 1, MAX_ROWS + 2)),
    operation=st.sampled_from(("summarize_benchmarks", "compare_benchmarks")),
    invalid=st.sampled_from((float("inf"), 1e300)),
)
@example(position=MAX_ROWS + 1, operation="summarize_benchmarks", invalid=float("inf"))
@example(position=0, operation="compare_benchmarks", invalid=float("inf"))
def test_pyperf_admission_checks_warmups_outside_the_requested_projection(
    position: int, operation: str, invalid: float
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "candidate.json"
        warmups = [(1, 0.01)] * (MAX_ROWS + 3)
        warmups[position] = (1, invalid)
        _write_pyperf_suite(path, [0.01], warmups=warmups)
        sources = [PathSource(path=str(path), format="pyperf")]
        if operation == "compare_benchmarks":
            baseline = root / "baseline.json"
            _write_pyperf_suite(baseline, [0.02])
            sources.insert(0, PathSource(path=str(baseline), format="pyperf"))
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(operation, sources, {}, limits=RequestLimits(max_rows=1))
            assert failure.value.code == (
                "DECODE_FAILURE" if invalid == float("inf") else "LIMIT_EXCEEDED"
            )
            assert not store.exists()
        finally:
            runtime.close()


@pytest.mark.process
def test_pyperf_compare_reads_explicit_artifacts_directly(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    overflowing_baseline = tmp_path / "overflowing-baseline.json"
    overflowing_candidate = tmp_path / "overflowing-candidate.json"
    _write_pyperf_suite(baseline, [0.010, 0.012])
    _write_pyperf_suite(candidate, [0.005, 0.006])
    _write_pyperf_suite(overflowing_baseline, [1.7e299, 1.7e299])
    _write_pyperf_suite(overflowing_candidate, [1.7e299, 1.7e299])
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "compare_benchmarks",
            [
                PathSource(path=str(baseline), format="pyperf"),
                PathSource(path=str(candidate), format="pyperf"),
            ],
            {"metric": "workload", "baseline_index": 0},
        )
        assert not (tmp_path / ".flameox").exists()
        preserved = runtime.preserve_evidence(result["analysis_id"])
        reanalyzed = runtime.analyze(
            "compare_benchmarks",
            [
                EvidenceSource.model_validate(source)
                for source in runtime.read_evidence_agent_projection(preserved["evidence_id"])[
                    "analysis_sources"
                ]
            ],
            {"metric": "workload", "baseline_index": 0},
        )
        with pytest.raises(RuntimeFailure) as overflow_failure:
            runtime.analyze(
                "compare_benchmarks",
                [
                    PathSource(path=str(overflowing_baseline), format="pyperf"),
                    PathSource(path=str(overflowing_candidate), format="pyperf"),
                ],
                {"metric": "workload"},
            )
        _write_pyperf_suite(overflowing_baseline, [1e300])
        with pytest.raises(RuntimeFailure) as sample_failure:
            runtime.analyze(
                "summarize_benchmarks",
                [PathSource(path=str(overflowing_baseline), format="pyperf")],
                {},
            )
        assert sample_failure.value.code == "LIMIT_EXCEEDED"
    finally:
        runtime.close()

    row = result["blocks"][1]["rows"][0]
    assert row["benchmark"] == "workload"
    assert row["baseline_mean"] == 11_000_000
    assert row["candidate_mean"] == 5_500_000
    assert row["ratio"] == 0.5
    assert reanalyzed["blocks"][1]["rows"][0]["ratio"] == 0.5
    assert overflow_failure.value.code == "LIMIT_EXCEEDED"
    assert "sample sum" in overflow_failure.value.message
    assert (tmp_path / ".flameox" / "repository.json").is_file()


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(
    integer=st.integers(-(10**350), 10**350),
    fraction=st.floats(allow_nan=False, allow_infinity=False),
)
@example(integer=2**53 + 1, fraction=0.5)
@example(integer=10**350, fraction=-0.5)
def test_ratio_sample_rows_preserve_native_numbers(integer: int, fraction: float) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "ratio.samples.json"
        _write_benchmark_samples(
            path, [integer], series_fields={"unit": "ratio", "warmups": [fraction]}
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            summary = runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(path), format="samples")], {}
            )
        finally:
            runtime.close()
    warmup, measurement = summary["blocks"][1]["rows"]
    assert warmup["value_float"] == fraction and warmup["value_int"] is None
    assert int(measurement["value_int"]) == integer and measurement["value_float"] is None


@pytest.mark.process
def test_structured_benchmark_samples_are_isolated_and_comparable(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.samples.json"
    candidate = tmp_path / "candidate.samples.json"
    _write_benchmark_samples(baseline, [10, 12])
    _write_benchmark_samples(candidate, [5, 6])
    sum_overflow = tmp_path / "sum-overflow.samples.json"
    mixed_overflow = tmp_path / "mixed-overflow.samples.json"
    ratio_baseline = tmp_path / "ratio-baseline.samples.json"
    ratio_candidate = tmp_path / "ratio-candidate.samples.json"

    def write_ratio(path: Path, values: list[float]) -> None:
        path.write_text(
            json.dumps(
                {
                    "schema_version": "flameox.benchmark-samples.v1",
                    "producer": "example-benchmark",
                    "producer_version": "1.0",
                    "benchmarks": [
                        {
                            "name": "operation",
                            "unit": "ratio",
                            "measurement_clock": "host_monotonic",
                            "synchronization": "not_required",
                            "samples": values,
                        }
                    ],
                }
            )
        )

    write_ratio(sum_overflow, [1.7e308, 1.7e308])
    write_ratio(mixed_overflow, [10**350, 1.0])
    write_ratio(ratio_baseline, [1e-308])
    write_ratio(ratio_candidate, [1e308])
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        summary = runtime.analyze(
            "summarize_benchmarks",
            [PathSource(path=str(baseline), format="samples")],
            {},
        )
        comparison = runtime.analyze(
            "compare_benchmarks",
            [
                PathSource(path=str(baseline), format="samples"),
                PathSource(path=str(candidate), format="samples"),
            ],
            {"metric": "operation"},
        )
        for overflowing in (sum_overflow, mixed_overflow):
            source = PathSource(path=str(overflowing), format="samples")
            with pytest.raises(RuntimeFailure) as sum_failure:
                runtime.analyze("compare_benchmarks", [source, source], {"metric": "operation"})
            assert sum_failure.value.code == "LIMIT_EXCEEDED"
            assert "sample sum" in sum_failure.value.message
        with pytest.raises(RuntimeFailure) as ratio_failure:
            runtime.analyze(
                "compare_benchmarks",
                [
                    PathSource(path=str(ratio_baseline), format="samples"),
                    PathSource(path=str(ratio_candidate), format="samples"),
                ],
                {"metric": "operation"},
            )
    finally:
        runtime.close()

    assert summary["provider"]["id"] == "benchmark-samples"
    assert summary["blocks"][0]["values"]["measurement_count"] == 2
    assert comparison["blocks"][1]["rows"][0]["ratio"] == 0.5
    assert ratio_failure.value.code == "LIMIT_EXCEEDED"
    assert "ratio" in ratio_failure.value.message
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(clock=st.sampled_from(("hip_event", "device_event")), scale=st.integers(1, 10**6))
@example(clock="cuda_event", scale=1)
def test_benchmark_compare_retains_series_dimensions_and_timing_protocol(
    clock: str, scale: int
) -> None:
    with TemporaryDirectory() as directory:
        _check_timing_protocol(Path(directory), clock, scale)


def _check_timing_protocol(tmp_path: Path, device_clock: str, scale: int) -> None:
    baseline = tmp_path / "baseline.samples.json"
    candidate = tmp_path / "candidate.samples.json"

    def write(path: Path, small: int, large: int, *, clock: str = "host_monotonic") -> None:
        path.write_text(
            json.dumps(
                {
                    "schema_version": "flameox.benchmark-samples.v1",
                    "producer": "example-benchmark",
                    "benchmarks": [
                        {
                            "name": "operation",
                            "unit": "ns",
                            "measurement_clock": clock,
                            "synchronization": "not_required",
                            "dimensions": {"size": size},
                            "samples": [value],
                        }
                        for size, value in (("small", small), ("large", large))
                    ],
                }
            )
        )

    write(baseline, scale, 100 * scale)
    write(candidate, 2 * scale, 50 * scale)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        sources = [PathSource(path=str(path), format="samples") for path in (baseline, candidate)]
        comparison = runtime.analyze("compare_benchmarks", sources, {"metric": "operation"})
        write(candidate, 2 * scale, 50 * scale, clock=device_clock)
        incompatible = runtime.analyze("compare_benchmarks", sources, {"metric": "operation"})
        events = runtime.analyze("summarize_benchmarks", sources[1:], {})
        for result in (events, incompatible):
            assert any("recording stream" in note for note in result["limitations"])
        assert not any("recording stream" in note for note in comparison["limitations"])
    finally:
        runtime.close()

    rows = comparison["blocks"][1]["rows"]
    assert {row["dimensions"]["size"]: row["ratio"] for row in rows} == {
        "small": 2.0,
        "large": 0.5,
    }
    assert all(row["dimensions"]["measurement_clock"] == "host_monotonic" for row in rows)
    assert incompatible["blocks"][1]["rows"] == []
    assert incompatible["blocks"][0]["values"]["unmatched_identity_count"] == 4


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(small_count=st.integers(1, 16))
@example(small_count=1)
@pytest.mark.parametrize(
    ("expected", "rest", "power"),
    [(1, 0.25, 2), (10**308, 1, 0), (1.7e308, 1.7e308, 0)],
    ids=["fractional", "wide-integer", "large-float"],
)
def test_scaling_pools_positive_samples_before_converting_the_axis_mean(
    small_count: int, expected: int | float, rest: int | float, power: int
) -> None:
    first = expected if expected == rest else (small_count + 1) * expected - small_count * rest
    with TemporaryDirectory() as directory:
        root = Path(directory)
        template = {
            "name": "operation",
            "unit": "ratio",
            "measurement_clock": "host_monotonic",
            "synchronization": "not_required",
        }
        one = {**template, "dimensions": {"N": "1"}}
        two: dict[str, object] = {
            **template,
            "dimensions": {"N": "2"},
            "samples": [expected * 2**power, -1],
        }
        rest_samples = [rest] * small_count + [0, -1] * small_count
        missing = {**template, "samples": [0, 1, 2]}
        pooled = [[{**one, "samples": [first, *rest_samples]}, two, missing]]
        split = [[{**one, "samples": [first]}], [{**one, "samples": rest_samples}, two, missing]]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for bundles in (pooled, split):
                sources = []
                for index, benchmarks in enumerate(bundles):
                    path = root / f"{index}.json"
                    path.write_text(
                        json.dumps(
                            {
                                "schema_version": "flameox.benchmark-samples.v1",
                                "producer": "control",
                                "producer_version": "1",
                                "benchmarks": benchmarks,
                            }
                        )
                    )
                    sources.append(PathSource(path=str(path), format="samples"))
                result = runtime.analyze(
                    "analyze_benchmark_scaling", sources, {"input_dimension": "N"}
                )
                (row,) = result["blocks"][1]["rows"]
                assert result["coverage"]["complete"] is True
                assert (
                    result["blocks"][0]["values"]["scaling_status"] == row["status"] == "estimated"
                )
                assert any(
                    item.startswith(f"{2 * small_count + 4} measurement(s) lacked")
                    for item in result["limitations"]
                )
                assert row["point_count"] == 2
                assert row["dimensions"] == {
                    "measurement_clock": "host_monotonic",
                    "synchronization": "not_required",
                }
                assert row["exponent"] == pytest.approx(power)
                assert row["coefficient"] == pytest.approx(float(expected), rel=1e-12)
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.anyio
@settings(max_examples=3, deadline=None)
@given(scale=st.integers(1, 100))
@example(scale=1)
async def test_benchmark_scaling_estimates_power_law_from_declared_numeric_dimension(
    scale: int,
) -> None:
    from flameox.mcp.request_contracts import capture_example
    from flameox.runtime_contracts import OPERATION_BY_NAME

    operation = "analyze_benchmark_scaling"
    example = capture_example(OPERATION_BY_NAME[operation])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "scaling.samples.json"
        _write_scaling_samples(artifact, scale)
        (root / "workload.py").write_text(
            "import os, shutil\n"
            "shutil.copyfile('scaling.samples.json', os.environ['FLAMEOX_BENCHMARK_OUTPUT'])"
        )
        target = example.pop("target")
        target["argv"][0] = sys.executable
        target["cwd"] = directory
        provider = example.pop("provider")
        capture = CaptureTarget(
            **target,
            provider_id=provider["kind"],
            analysis_arguments={**example, "metric": "operation"},
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = await runtime.capture_and_analyze(capture, operation)
        finally:
            runtime.close()

    metrics = result["blocks"][0]["values"]
    assert metrics["scaling_status"] == "estimated"
    assert metrics["input_dimension"] == "elements"
    row = result["blocks"][1]["rows"][0]
    assert row["benchmark"] == "operation"
    assert row["point_count"] == 3
    assert row["exponent"] == pytest.approx(2.0)
    assert row["coefficient"] == pytest.approx(scale * 2_002 / 1_002)
    assert row["r_squared"] == pytest.approx(1.0)
    assert result["coverage"]["complete"] is True


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@pytest.mark.parametrize(
    ("format_name", "unit"),
    [("samples", "count"), ("samples", "ratio"), ("pyperf", "integer"), ("pyperf", "byte")],
)
@given(base=st.integers(2**53, 2**60), delta=st.integers(0, 8))
@example(base=2**53 + 1, delta=0)
@example(base=2**53, delta=0)
@example(base=2**53 + 1, delta=1)
def test_native_benchmark_mean_and_ratio_preserve_integral_means(
    base: int, delta: int, format_name: str, unit: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = [root / "base.json", root / "candidate.json"]
        for path, value in zip(paths, (base, base + delta), strict=True):
            if format_name == "pyperf":
                _write_pyperf_suite(path, [value, value], unit=unit)
            elif unit == "ratio":
                zero = 0 if path == paths[0] else 0.0
                _write_benchmark_samples(path, [2 * value, zero], series_fields={"unit": unit})
            else:
                _write_benchmark_samples(path, [value, value])
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "compare_benchmarks",
                [PathSource(path=str(path), format=format_name) for path in paths],
                {},
            )
        finally:
            runtime.close()
    row = result["blocks"][1]["rows"][0]
    assert int(row["baseline_mean"]) == base and int(row["candidate_mean"]) == base + delta
    if unit == "ratio" and float(base + delta) == base + delta:
        assert isinstance(row["candidate_mean"], float)
    assert row["ratio"] == float(Fraction(base + delta, base))


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(bits=st.integers(55, 250), gap=st.integers(1, 3))
@example(bits=53, gap=1)
def test_scaling_distinguishes_wide_input_coordinates_that_have_the_same_log(
    bits: int, gap: int
) -> None:
    minimum = 1 << bits
    maximum = minimum + gap
    # These distinct native axes land in the same binary64 bin before taking logs.
    assert float(minimum) == float(maximum)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = [root / "baseline.json", root / "candidate.json"]
        for index, (path, axis) in enumerate(zip(paths, (minimum, maximum), strict=True)):
            _write_benchmark_samples(
                path, [10 + index], series_fields={"dimensions": {"N": str(axis)}}
            )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "analyze_benchmark_scaling",
                [PathSource(path=str(path), format="samples") for path in paths],
                {"input_dimension": "N"},
            )
        finally:
            runtime.close()
    (row,) = result["blocks"][1]["rows"]
    assert row["point_count"] == 2
    assert (int(row["input_min"]), int(row["input_max"])) == (minimum, maximum)
    assert row["status"] == "inconclusive" and "separation" in row["reason"]
    assert "widely spaced" in row["recovery"] and "'N'" in row["recovery"]
    assert all("No benchmark series had two distinct" not in item for item in result["limitations"])


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(exponent=st.integers(309, 425), offset=st.integers(0, 31))
@example(exponent=400, offset=0)
def test_benchmark_aggregates_report_inconclusive_or_limit_for_exact_large_integers(
    exponent: int, offset: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "large.samples.json"
        _write_scaling_samples(artifact)
        document = json.loads(artifact.read_text())
        for benchmark in document["benchmarks"]:
            benchmark["samples"] = [10**exponent + offset]
        artifact.write_text(json.dumps(document))
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        source = PathSource(path=str(artifact), format="samples")
        try:
            scaling = runtime.analyze(
                "analyze_benchmark_scaling", [source], {"input_dimension": "elements"}
            )
            (row,) = scaling["blocks"][1]["rows"]
            assert row["status"] == "inconclusive" and row["point_count"] == 0
            assert any("3 pooled coordinate mean(s)" in value for value in scaling["limitations"])
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("compare_benchmarks", [source, source], {"metric": "operation"})
            assert failure.value.code == "LIMIT_EXCEEDED"
            assert "finite numeric range" in failure.value.message
            assert not store.exists()
        finally:
            runtime.close()


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(count=st.integers(1002, 1200), tail=st.integers(1, 200))
@example(count=1002, tail=5)
def test_benchmark_compare_aggregates_beyond_the_sample_row_ceiling(count: int, tail: int) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        baseline = tmp_path / "baseline.samples.json"
        candidate = tmp_path / "candidate.samples.json"
        _write_benchmark_samples(baseline, [10] * count)
        _write_benchmark_samples(candidate, [5] * (count - 1) + [tail])
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                "compare_benchmarks",
                [
                    PathSource(path=str(baseline), format="samples"),
                    PathSource(path=str(candidate), format="samples"),
                ],
                {"metric": "operation"},
            )
        finally:
            runtime.close()

        row = result["blocks"][1]["rows"][0]
        assert row["baseline_mean"] == 10
        total = 5 * (count - 1) + tail
        assert row["candidate_mean"] == total / count
        assert row["ratio"] == pytest.approx(total / (10 * count))


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(power=st.integers(1, 3), order=st.permutations((2, 4, 8)))
def test_pyperf_scaling_uses_the_selected_run_metadata_before_pooling(
    power: int, order: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "native.json"
        runs = [
            pyperf.Run(
                [size**power],
                metadata={"name": "work", "unit": "integer", "loops": 1, "elements": size},
                collect_metadata=False,
            )
            for size in order
        ]
        pyperf.BenchmarkSuite([pyperf.Benchmark(runs)]).dump(str(artifact))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "analyze_benchmark_scaling",
                [PathSource(path=str(artifact), format="pyperf")],
                {"input_dimension": "elements"},
            )
        finally:
            runtime.close()
    (row,) = result["blocks"][1]["rows"]
    assert (row["point_count"], row["input_min"], row["input_max"]) == (3, 2, 8)
    assert row["exponent"] == pytest.approx(power)


@pytest.mark.process
def test_benchmark_scaling_reports_inconclusive_without_declared_dimension_values(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "benchmark.json"
    _write_pyperf_suite(artifact, [0.01, 0.02])
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "analyze_benchmark_scaling",
            [PathSource(path=str(artifact), format="pyperf")],
            {"input_dimension": "elements"},
        )
        missing = runtime.analyze(
            "analyze_benchmark_scaling",
            [PathSource(path=str(artifact), format="pyperf")],
            {"input_dimension": "elements", "metric": "absent"},
        )
        assert not missing["blocks"][1]["rows"]
        assert any("omit metric" in item for item in missing["limitations"])
    finally:
        runtime.close()

    assert result["blocks"][0]["values"]["scaling_status"] == "inconclusive"
    assert result["blocks"][1]["rows"][0]["status"] == "inconclusive"
    assert result["blocks"][1]["rows"][0]["exponent"] is None
    recovery = result["blocks"][1]["rows"][0]["recovery"]
    assert "two or more" in recovery and "'elements'" in recovery
    assert any(item.startswith("2 measurement(s) lacked") for item in result["limitations"])


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(value=st.integers(1, 1_000_000), sizes=st.permutations((1, 2, 4)), device=st.integers(0, 6))
@example(value=6, sizes=(1, 2, 4), device=0)
def test_benchmark_scaling_keeps_non_axis_dimensions_as_distinct_series(
    value: int, sizes: Sequence[int], device: int
) -> None:
    # Same dtype on two devices, and two dtypes on the same device (#262).
    powers = {("float32", device): 2, ("float64", device): 1, ("float32", device + 1): 0}
    series = [
        {
            "name": "operation",
            "unit": "ns",
            "measurement_clock": "host_monotonic",
            "synchronization": "not_required",
            "device": {"type": "cuda", "index": index},
            "dimensions": {"elements": str(size), "dtype": dtype},
            "samples": [value * size**power],
        }
        for (dtype, index), power in powers.items()
        for size in sizes
    ]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "variants.samples.json"
        artifact.write_text(
            json.dumps(
                {
                    "schema_version": "flameox.benchmark-samples.v1",
                    "producer": "example-benchmark",
                    "benchmarks": series,
                }
            )
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "analyze_benchmark_scaling",
                [PathSource(path=str(artifact), format="samples")],
                {"input_dimension": "elements"},
            )
        finally:
            runtime.close()

    rows = result["blocks"][1]["rows"]
    assert len(rows) == len(powers)
    for row in rows:
        dimensions = row["dimensions"]
        power = powers.pop((dimensions["dtype"], int(dimensions["device.index"])))
        assert row["exponent"] == pytest.approx(power)
        assert row["coefficient"] == pytest.approx(value)
        assert row["r_squared"] == pytest.approx(1.0)


@pytest.mark.process
def test_pyperf_capture_binds_native_output_before_analysis(tmp_path: Path) -> None:
    program = (
        "import json, os\nfrom pathlib import Path\n"
        "values = [os.environ.get('FLX,variant'), os.environ.get('FLX label')]\n"
        "Path('measured.json').write_text(json.dumps(values))"
    )
    argv = [sys.executable, "-c", program]

    async def exercise() -> None:
        runtime = AnalysisRuntime(
            evidence_directory=tmp_path / ".flameox", limits=RequestLimits(timeout_seconds=20)
        )
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=argv,
                    environment={"FLX,variant": "warm", "FLX label": "trial,one"},
                    cwd=str(tmp_path),
                    provider_id="pyperf",
                    capture_arguments={
                        "processes": 1,
                        "values": 1,
                        "warmups": 0,
                        "loops": 1,
                        "min_time": 0.001,
                        "name": "startup - warm",
                    },
                ),
                "summarize_benchmarks",
            )
            assert result["provider"]["id"] == "pyperf"
            assert result["blocks"][1]["rows"][0]["benchmark"] == "startup - warm"
            assert result["blocks"][0]["values"]["measurement_count"] == 1
            assert result["inputs"][0]["format"] == "pyperf"
            assert result["capture"]["executions"][0]["argv"] == argv
            assert json.loads((tmp_path / "measured.json").read_text()) == ["warm", "trial,one"]
            assert result["capture"]["executions"][0]["status"] == "succeeded"
            assert result["capture"]["executions"][0]["capture_argv"][1:4] == [
                "-m",
                "pyperf",
                "command",
            ]
            preserved = runtime.preserve_evidence(result["analysis_id"])
            assert list(runtime.scratch.glob("capture-*")) == []
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert {item["role"] for item in manifest["body"]["artifacts"]} == {
                "capture-0001/benchmark",
            }
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(order=st.lists(st.integers(0, 1), min_size=2, max_size=4))
@example(order=[0, 1])
@example(order=[1, 0, 1])
def test_composed_evidence_namespaces_colliding_source_roles(order: list[int]) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        first_path = tmp_path / "first.json"
        second_path = tmp_path / "second.json"
        _write_pyperf_suite(first_path, [0.01])
        _write_pyperf_suite(second_path, [0.02])
        digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (first_path, second_path)]
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            evidence_ids = []
            for path in (first_path, second_path):
                analysis = runtime.analyze(
                    "summarize_benchmarks", [PathSource(path=str(path), format="pyperf")], {}
                )
                evidence_ids.append(
                    runtime.preserve_evidence(analysis["analysis_id"])["evidence_id"]
                )
            composed = runtime.analyze(
                "analyze_benchmark_scaling",
                [
                    EvidenceSource(kind="evidence", evidence_id=evidence_ids[index])
                    for index in order
                ],
                {"input_dimension": "elements"},
            )
            preserved = runtime.preserve_evidence(composed["analysis_id"])
            manifest = runtime.read_evidence(preserved["evidence_id"])
        finally:
            runtime.close()

    artifacts = manifest["body"]["artifacts"]
    assert sorted(item["role"] for item in artifacts) == [
        f"source-{i:04d}/input" for i in range(1, len(order) + 1)
    ]
    assert [item["role"] for item in manifest["body"]["inputs"]] == ["input"] * len(order)
    assert [item["sha256"] for item in manifest["body"]["inputs"]] == [
        digests[index] for index in order
    ]


@pytest.mark.process
def test_failed_provider_capture_returns_preservable_diagnostics(tmp_path: Path) -> None:
    async def exercise() -> None:
        runtime = AnalysisRuntime(
            evidence_directory=tmp_path / ".flameox", limits=RequestLimits(timeout_seconds=20)
        )
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; print('before-failure'); raise SystemExit(7)",
                    ],
                    cwd=str(tmp_path),
                    provider_id="pyperf",
                    capture_arguments={
                        "processes": 1,
                        "values": 1,
                        "warmups": 0,
                        "loops": 1,
                        "min_time": 0.001,
                    },
                ),
                "summarize_benchmarks",
            )
            assert result["capture"]["requested_operation"] == "summarize_benchmarks"
            assert result["capture"]["executions"][0]["status"] == "failed"
            assert result["operation"] == "summarize_benchmarks"
            assert result["analysis_failure"] is not None
            assert result["blocks"][1]["rows"] == []
            diagnostics = result["capture"]["executions"][0]["console_diagnostics"]
            assert diagnostics["stderr_observed_bytes"] > 0
            preserved = runtime.preserve_evidence(result["analysis_id"])
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["artifacts"] == []
            stored = manifest["body"]["capture_request"]["executions"][0]
            assert stored["console_diagnostics"] == diagnostics
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(native=st.sampled_from(["[", "{", '{"benchmarks":[', '{"name":"incomplete']))
@example(native="{")
def test_unpreserved_capture_analysis_failure_can_be_preserved_later(native: str) -> None:
    code = (
        "import os,pathlib; pathlib.Path(os.environ['FLAMEOX_BENCHMARK_OUTPUT'])"
        f".write_text({native!r})"
    )

    async def exercise(tmp_path: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", code],
                    cwd=str(tmp_path),
                    provider_id="benchmark-samples",
                ),
                "summarize_benchmarks",
                preserve=False,
            )
            assert result["analysis_failure"]["code"] == "DECODE_FAILURE"
            assert result["capture"]["outcome"]["status"] == "succeeded"
            assert list(runtime.scratch.glob("capture-*"))
            assert not (tmp_path / ".flameox").exists()
            preserved = runtime.preserve_evidence(result["analysis_id"])
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["analysis_request"]["failure"]["code"] == "DECODE_FAILURE"
            assert list(runtime.scratch.glob("capture-*")) == []
            assert any(
                item["sha256"] == hashlib.sha256(native.encode()).hexdigest()
                for item in manifest["body"]["artifacts"]
            )
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@given(
    cohorts=st.lists(
        st.dictionaries(
            st.sampled_from(("read", "write", "sort")), st.lists(st.integers(0, 100), max_size=8)
        ),
        min_size=2,
        max_size=5,
    ),
    selected=st.integers(0, 4),
    row_limit=st.integers(1, 8),
)
def test_pooled_comparison_emits_only_series_measured_in_every_input(
    cohorts: list[dict[str, list[int]]], selected: int, row_limit: int
) -> None:
    from fractions import Fraction

    from flameox.providers.benchmark_comparison import AggregateSeries, compare_series

    baseline = selected % len(cohorts)
    series: list[AggregateSeries] = [
        {
            name.encode(): ({"benchmark": name}, sum(values), len(values))
            for name, values in group.items()
        }
        for group in cohorts
    ]
    report = compare_series(
        series,
        {"baseline_index": baseline},
        max_rows=row_limit,
        provider_id="benchmark",
        provider_version="1",
    )
    expected = []
    names = sorted({name for group in cohorts for name, values in group.items() if values})
    common = [name for name in names if all(group.get(name) for group in cohorts)]
    for name in common:
        means = [Fraction(sum(group[name]), len(group[name])) for group in cohorts]
        for index, mean in enumerate(means):
            if index != baseline:
                expected.append((name, baseline, index, float(means[baseline]), float(mean)))
    metrics = report.blocks[0]["values"]
    assert metrics["compatible_metric_count"] == len(common)
    assert metrics["unmatched_identity_count"] == len(names) - len(common)
    assert report.rows_observed == len(expected)
    assert report.complete == (len(expected) <= row_limit)
    rows = report.blocks[1]["rows"]
    assert [
        (
            row["benchmark"],
            row["baseline_index"],
            row["candidate_index"],
            row["baseline_mean"],
            row["candidate_mean"],
        )
        for row in rows
    ] == expected[:row_limit]
    for row in rows:
        name = row["benchmark"]
        left = cohorts[baseline][name]
        right = cohorts[row["candidate_index"]][name]
        assert row["ratio"] == (
            float(Fraction(sum(right) * len(left), sum(left) * len(right))) if sum(left) else None
        )


@pytest.mark.process
@given(exponent=st.integers(54, 100), remainder=st.floats(0.125, 3.0))
@example(exponent=54, remainder=1.0)
@example(exponent=54, remainder=2.0**-1074)
@settings(max_examples=5, deadline=None)
def test_benchmark_comparison_is_invariant_to_sample_grouping(
    exponent: int, remainder: float
) -> None:
    large = float(2**exponent)
    samples = [large, remainder, -large]
    expected_mean = float(sum(map(Fraction, samples)) / len(samples))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for index, groups in enumerate(
            ([samples], [samples[:2], samples[2:]], [[samples[0]], [samples[2]], [samples[1]]])
        ):
            path = root / f"{index}.samples.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "flameox.benchmark-samples.v1",
                        "producer": "example",
                        "benchmarks": [
                            {
                                "name": "work",
                                "unit": "ratio",
                                "measurement_clock": "unknown",
                                "synchronization": "unknown",
                                "samples": group,
                            }
                            for group in groups
                        ],
                    }
                )
            )
            sources.append(PathSource(path=str(path), format="samples"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("compare_benchmarks", sources, {})
        finally:
            runtime.close()
    rows = result["blocks"][-1]["rows"]
    assert len(rows) == 2
    assert all(row["baseline_mean"] == row["candidate_mean"] == expected_mean for row in rows)
    assert all(row["ratio"] == 1.0 for row in rows)


@pytest.mark.process
@pytest.mark.skipif(sys.platform == "win32", reason="requires an executable script with a shebang")
@settings(max_examples=3, deadline=None)
@given(
    separators=st.integers(1, 4),
    loops=st.integers(1, 3),
    tail=st.lists(st.sampled_from(["", "λ", "-o", "--", "two words", "line\nbreak"]), max_size=4),
)
@example(separators=1, loops=1, tail=["abc"])
@example(separators=2, loops=2, tail=["abc"])
def test_pyperf_workload_receives_literal_argument_separators(
    separators: int, loops: int, tail: list[str]
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        script = root / "work"
        script.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "with open('received', 'a') as output:\n"
            "    print(json.dumps([os.getpid(), sys.argv[1:]]), file=output)"
        )
        script.chmod(0o755)
        args = ["--"] * separators + tail
        target = CaptureTarget(
            argv=[str(script), *args],
            cwd=directory,
            provider_id="pyperf",
            capture_arguments={"values": 1, "warmups": 0, "loops": loops},
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = anyio.run(runtime.capture_and_analyze, target, "summarize_benchmarks")
            assert result["capture"]["executions"][0]["status"] == "succeeded"
            runs = [json.loads(line) for line in (root / "received").read_text().splitlines()]
            assert len(runs) == len({pid for pid, _ in runs}) == loops
            assert all(received == args for _, received in runs)
        finally:
            runtime.close()
