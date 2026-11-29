from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    PathSource,
    RuntimeFailure,
)


def _bundle(
    root: Path,
    samples: list[float],
    *,
    elements: int = 65_536,
    axis_values: list[dict[str, str]] | None = None,
    state_name: str | None = None,
    type_config_index: int | None = None,
) -> Path:
    root.mkdir()
    sidecar = root / "results.json-bin" / "0.bin"
    sidecar.parent.mkdir()
    sidecar.write_bytes(struct.pack(f"<{len(samples)}f", *samples))
    (root / "results.json").write_text(
        json.dumps(
            {
                "meta": {
                    "version": {
                        "json": {"major": 1, "minor": 0, "patch": 0},
                        "nvbench": {"major": 0, "minor": 1, "patch": 0, "string": "0.1.0"},
                    }
                },
                "benchmarks": [
                    {
                        "name": "cub.scan",
                        "states": [
                            {
                                "name": state_name
                                if state_name is not None
                                else f"elements={elements}",
                                **({"axis_values": axis_values} if axis_values is not None else {}),
                                "device": 0,
                                "type_config_index": type_config_index,
                                "is_skipped": False,
                                "summaries": [
                                    {
                                        "tag": "nv/json/bin:sample_times",
                                        "hint": "file/sample_times",
                                        "data": [
                                            {
                                                "name": "filename",
                                                "type": "string",
                                                "value": "results.json-bin/0.bin",
                                            },
                                            {
                                                "name": "size",
                                                "type": "int64",
                                                "value": str(len(samples)),
                                            },
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        )
    )
    return root


@pytest.mark.parametrize("type_config_index", [None, 2**63 + 42])
def test_nvbench_directory_preserves_native_sample_values_and_compares(
    tmp_path: Path, type_config_index: int | None
) -> None:
    baseline = _bundle(tmp_path / "baseline", [0.004, 0.006], type_config_index=type_config_index)
    candidate = _bundle(tmp_path / "candidate", [0.002, 0.003], type_config_index=type_config_index)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        summary = runtime.analyze(
            "summarize_benchmarks",
            [PathSource(path=str(baseline), format="nvbench")],
            {},
        )
        comparison = runtime.analyze(
            "compare_benchmarks",
            [
                PathSource(path=str(baseline), format="nvbench"),
                PathSource(path=str(candidate), format="nvbench"),
            ],
            {"metric": "cub.scan.sample_times"},
        )
        preserved = runtime.preserve_evidence(summary["analysis_id"])
        manifest = runtime.read_evidence(preserved["evidence_id"])
        scaling = runtime.analyze(
            "analyze_benchmark_scaling",
            [PathSource(path=str(baseline), format="nvbench")],
            {"input_dimension": "elements"},
        )
        assert scaling["blocks"][1]["rows"][0]["dimensions"]["type_config_index"] == (
            str(type_config_index) if type_config_index is not None else None
        )
    finally:
        runtime.close()

    assert summary["provider"] == {"id": "nvbench", "version": "0.1.0"}
    assert summary["blocks"][1]["rows"][0]["value_float"] == pytest.approx(0.004)
    assert comparison["blocks"][1]["rows"][0]["ratio"] == pytest.approx(0.5)
    assert {item["role"] for item in manifest["body"]["artifacts"]} == {
        "input:results.json",
        "input:results.json-bin/0.bin",
    }


def test_nvbench_comparison_preserves_an_undefined_ratio_for_zero_baselines(tmp_path: Path) -> None:
    baseline = _bundle(tmp_path / "baseline", [0.0])
    candidate = _bundle(tmp_path / "candidate", [1.0])
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    sources = [PathSource(path=str(path), format="nvbench") for path in (baseline, candidate)]
    try:
        result = runtime.analyze("compare_benchmarks", sources, {})
        assert result["blocks"][1]["rows"][0]["ratio"] is None
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "candidate_model,sm_version,compatible",
    [("GPU", 900, True), ("other GPU", 900, False), ("GPU", 890, False)],
)
@pytest.mark.parametrize("reverse_inventory", [False, True])
def test_nvbench_comparison_binds_the_device_ordinal_to_its_declared_model(
    tmp_path: Path, candidate_model: str, sm_version: int, compatible: bool, reverse_inventory: bool
) -> None:
    sources = []
    for n, model in enumerate(("GPU", candidate_model)):
        root = _bundle(
            tmp_path / str(n),
            [1.0 + n],
            axis_values=[{"name": "device_model", "type": "int64", "value": "8"}],
        )
        path = root / "results.json"
        doc = json.loads(path.read_bytes())
        devices = [
            {"id": 0, "name": model, "sm_version": sm_version if n else 900},
            {"id": 1, "name": f"unselected-{n}", "sm_version": 800},
        ]
        doc["devices"] = devices[::-1] if n and reverse_inventory else devices
        path.write_text(json.dumps(doc))
        sources.append(PathSource(path=str(root), format="nvbench"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("compare_benchmarks", sources, {})
    finally:
        runtime.close()
    rows = result["blocks"][1]["rows"]
    assert result["blocks"][0]["values"]["compatible_metric_count"] == int(compatible)
    assert [row["ratio"] for row in rows] == ([2.0] if compatible else [])
    if compatible:
        assert rows[0]["dimensions"]["device_model"] == {"name": "GPU", "sm_version": 900}
        assert rows[0]["dimensions"]["axis.device_model"] == "8"


@pytest.mark.parametrize("device_ids", [[], [1], [0, 0], [False]])
def test_sampled_nvbench_device_must_resolve_unambiguously_in_an_existing_inventory(
    tmp_path: Path, device_ids: list[object]
) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0])
    path = bundle / "results.json"
    doc = json.loads(path.read_bytes())
    doc["devices"] = [{"id": ordinal, "name": "GPU"} for ordinal in device_ids]
    path.write_text(json.dumps(doc))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


def test_nvbench_compare_does_not_pair_different_states(tmp_path: Path) -> None:
    baseline = _bundle(tmp_path / "baseline", [1.0], elements=16)
    candidate = _bundle(tmp_path / "candidate", [2.0], elements=1_024)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "compare_benchmarks",
            [
                PathSource(path=str(baseline), format="nvbench"),
                PathSource(path=str(candidate), format="nvbench"),
            ],
            {"metric": "cub.scan.sample_times"},
        )
    finally:
        runtime.close()

    assert result["blocks"][1]["rows"] == []
    assert result["blocks"][0]["values"] == {
        "input_count": 2,
        "compatible_metric_count": 0,
        "unmatched_identity_count": 2,
    }


@pytest.mark.parametrize(
    ("baseline_samples", "candidate_samples"), [([], [1.0]), ([1.0], []), ([], [])]
)
def test_nvbench_comparison_does_not_match_series_without_observations(
    tmp_path: Path, baseline_samples: list[float], candidate_samples: list[float]
) -> None:
    bundles = [
        _bundle(tmp_path / "baseline", baseline_samples),
        _bundle(tmp_path / "candidate", candidate_samples),
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        for bundle, samples in zip(bundles, (baseline_samples, candidate_samples), strict=True):
            if samples:
                continue
            source = PathSource(path=str(bundle), format="nvbench")
            summary = runtime.analyze("summarize_benchmarks", [source], {})
            scaling = runtime.analyze(
                "analyze_benchmark_scaling", [source], {"input_dimension": "elements"}
            )
            assert summary["blocks"][0]["values"]["measurement_count"] == 0
            assert scaling["blocks"][0]["values"]["inconclusive_series_count"] == 1
            assert scaling["blocks"][1]["rows"][0]["point_count"] == 0
        result = runtime.analyze(
            "compare_benchmarks",
            [PathSource(path=str(path), format="nvbench") for path in bundles],
            {},
        )
    finally:
        runtime.close()
    assert result["blocks"][1]["rows"] == []
    assert result["blocks"][0]["values"] == {
        "input_count": 2,
        "compatible_metric_count": 0,
        "unmatched_identity_count": int(bool(baseline_samples or candidate_samples)),
    }


@pytest.mark.parametrize(
    ("baseline_name", "candidate_name"),
    [
        ("variant-a,elements=16", "variant-b,elements=16"),
        ("elements=16,elements=32", "elements=16,elements=64"),
        ("device=1,elements=16", "device=2,elements=16"),
    ],
)
def test_nvbench_comparison_and_scaling_retain_partly_decoded_native_labels(
    tmp_path: Path, baseline_name: str, candidate_name: str
) -> None:
    baseline = _bundle(tmp_path / "baseline", [1.0], state_name=baseline_name)
    candidate = _bundle(tmp_path / "candidate", [4.0], state_name=candidate_name)
    larger_name = candidate_name.replace("elements=16", "elements=32")
    larger = _bundle(tmp_path / "larger", [4.0], state_name=larger_name)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    sources = [PathSource(path=str(path), format="nvbench") for path in (baseline, candidate)]
    try:
        compared = runtime.analyze("compare_benchmarks", sources, {})
        scaled = runtime.analyze(
            "analyze_benchmark_scaling",
            [sources[0], PathSource(path=str(larger), format="nvbench")],
            {"input_dimension": "elements"},
        )
    finally:
        runtime.close()
    assert compared["blocks"][0]["values"]["compatible_metric_count"] == 0
    assert compared["blocks"][0]["values"]["unmatched_identity_count"] == 2
    assert compared["blocks"][1]["rows"] == []
    rows = scaled["blocks"][1]["rows"]
    assert {row["dimensions"]["state"] for row in rows} == {baseline_name, larger_name}
    assert all(row["status"] == "inconclusive" for row in rows)


@pytest.mark.parametrize("native_axes", [False, True], ids=["label-only", "native-axes"])
def test_nvbench_scaling_uses_numeric_state_dimensions(tmp_path: Path, native_axes: bool) -> None:
    sources = []
    for exponent in (6, 7, 8):
        elements = 2**exponent
        axes = [
            {"name": "elements", "type": "int64", "value": str(elements)},
            {"name": "mode", "type": "string", "value": "copy, set=1"},
        ]
        path = _bundle(
            tmp_path / f"size-{elements}",
            ([0.0, -1.0] if exponent == 6 else []) + [float(elements**2)],
            elements=elements,
            state_name=f"Device=0 elements=2^{exponent} mode=copy, set=1" if native_axes else None,
            axis_values=axes if native_axes else None,
        )
        sources.append(PathSource(path=str(path), format="nvbench"))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "analyze_benchmark_scaling",
            sources,
            {"input_dimension": "elements", "metric": "cub.scan.sample_times"},
        )
    finally:
        runtime.close()

    [row] = result["blocks"][1]["rows"]
    assert row["status"] == "estimated"
    assert row["point_count"] == 3
    assert row["exponent"] == pytest.approx(2.0)
    if native_axes:
        assert row["dimensions"]["mode"] == "copy, set=1"


@pytest.mark.parametrize(
    ("other_type", "other_value", "matches"),
    [("float64", "1.000001", True), ("float64", "1.000002", False), ("string", "1", False)],
)
def test_nvbench_comparison_uses_typed_axes_even_when_labels_coincide(
    tmp_path: Path, other_type: str, other_value: str, matches: bool
) -> None:
    base_value = "1" if other_type == "string" else "1.000001"
    baseline_axes = [
        {"name": "device", "type": "float64", "value": base_value},
        {"name": "axis.device", "type": "string", "value": "x"},
    ]
    candidate_axes = [
        {"name": "device", "type": other_type, "value": other_value},
        baseline_axes[1],
    ]
    if matches:
        candidate_axes.reverse()
    sources = [
        PathSource(
            path=str(
                _bundle(
                    tmp_path / str(i),
                    [1.0],
                    state_name="Device=0 axis.device=x device=1"
                    if matches and i == 1
                    else "Device=0 device=1 axis.device=x",
                    axis_values=axes,
                )
            ),
            format="nvbench",
        )
        for i, axes in enumerate([baseline_axes, candidate_axes])
    ]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("compare_benchmarks", sources, {})
        assert result["blocks"][0]["values"]["compatible_metric_count"] == int(matches)
        if matches:
            [row] = result["blocks"][1]["rows"]
            assert row["dimensions"]["device"] == 0
            assert row["dimensions"]["axis.device"] == "1.000001"
            assert row["dimensions"]["axis.axis.device"] == "x"
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "axes",
    [
        [{"name": "N", "type": "int64", "value": "9223372036854775808"}],
        [{"name": "N", "type": "float64", "value": "1e999"}],
        [{"name": "N", "type": "string", "value": "a"}] * 2,
    ],
)
def test_nvbench_rejects_invalid_native_coordinates(
    tmp_path: Path, axes: list[dict[str, str]]
) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0], axis_values=axes)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


def test_nvbench_rejects_unbound_sidecars_and_nonfinite_samples(tmp_path: Path) -> None:
    standalone = tmp_path / "results.json"
    standalone.write_text("{}")
    invalid = _bundle(tmp_path / "invalid", [float("nan")])
    malformed_hint = _bundle(tmp_path / "malformed-hint", [1.0])
    primary = malformed_hint / "results.json"
    document = json.loads(primary.read_text())
    document["benchmarks"][0]["states"][0]["summaries"][0]["hint"] = []
    primary.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as unbound:
            runtime.analyze(
                "summarize_benchmarks",
                [PathSource(path=str(standalone), format="nvbench")],
                {},
            )
        with pytest.raises(RuntimeFailure) as malformed:
            runtime.analyze(
                "summarize_benchmarks",
                [PathSource(path=str(invalid), format="nvbench")],
                {},
            )
        with pytest.raises(RuntimeFailure) as hint_failure:
            runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(malformed_hint), format="nvbench")], {}
            )
        assert hint_failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()

    assert unbound.value.code == "UNSUPPORTED_FORMAT"
    assert malformed.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize("count", ["9" * 5_000, "0" * 5_000 + "2"])
def test_nvbench_checks_size_bounds_before_decimal_conversion(tmp_path: Path, count: str) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0, 2.0])
    primary = bundle / "results.json"
    document = json.loads(primary.read_text())
    document["benchmarks"][0]["states"][0]["summaries"][0]["data"][1]["value"] = count
    primary.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if count.startswith("9"):
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
                )
            assert failure.value.code == "LIMIT_EXCEEDED"
        else:
            summary = runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
            )
            assert summary["blocks"][0]["values"]["measurement_count"] == 2
    finally:
        runtime.close()


@pytest.mark.parametrize("index", [float("nan"), float("inf")])
def test_nvbench_rejects_nonfinite_state_identity(tmp_path: Path, index: float) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0])
    primary = bundle / "results.json"
    document = json.loads(primary.read_text())
    document["benchmarks"][0]["states"][0]["type_config_index"] = index
    primary.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@given(
    samples=st.lists(
        st.floats(width=32, min_value=0, allow_infinity=False), min_size=1, max_size=12
    ),
    change=st.sampled_from((-1, 0, 1)),
    leading_zeros=st.integers(0, 32),
)
@settings(max_examples=30, deadline=None)
def test_nvbench_decodes_exact_declared_sidecar_population(
    samples: list[float], change: int, leading_zeros: int
) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = _bundle(root / "bundle", samples)
        metadata = bundle / "results.json"
        document = json.loads(metadata.read_bytes())
        fields = document["benchmarks"][0]["states"][0]["summaries"][0]["data"]
        fields[1]["value"] = "0" * leading_zeros + str(len(samples) + change)
        metadata.write_text(json.dumps(document))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        source = PathSource(path=str(bundle), format="nvbench")
        try:
            if change:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_benchmarks", [source], {})
                assert failure.value.code == "DECODE_FAILURE"
            else:
                result = runtime.analyze("summarize_benchmarks", [source], {})
                assert [row["value_float"] for row in result["blocks"][1]["rows"]] == samples
        finally:
            runtime.close()


def test_nvbench_pooled_mean_is_independent_of_sidecar_sample_order(tmp_path: Path) -> None:
    samples = [float(2**54), 1.0, 1.0, 1.0, 1.0]
    paths = [_bundle(tmp_path / "baseline", samples), _bundle(tmp_path / "permuted", samples[::-1])]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "compare_benchmarks",
            [PathSource(path=str(path), format="nvbench") for path in paths],
            {},
        )
    finally:
        runtime.close()
    row = result["blocks"][-1]["rows"][0]
    assert row["baseline_mean"] == row["candidate_mean"] == (2**54 + 4) / 5
    assert row["ratio"] == 1.0
