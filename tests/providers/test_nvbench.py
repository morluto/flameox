from __future__ import annotations

import contextlib
import json
import os
import shutil
import struct
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from sys import executable
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.pagination import analysis_continuation
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    ExperimentCase,
    ExperimentDesign,
    PathSource,
    RequestLimits,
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


@given(
    stem=st.text(alphabet="abcdefgh", min_size=1, max_size=8),
    extension=st.sampled_from([".json", ".JSON", ".JsOn"]),
)
@settings(max_examples=8, deadline=None)
def test_nvbench_report_membership_survives_preservation_and_restart(
    stem: str, extension: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = _bundle(root / "bundle", [0.25, 0.5])
        primary = bundle / ("results" + extension)
        (bundle / "results.json").rename(primary)
        source = PathSource(path=str(bundle), format="nvbench")
        options = RequestLimits(max_rows=1)
        operation = "summarize_benchmarks"
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            first = runtime.analyze(operation, [source], {}, limits=options)
            saved = runtime.preserve_evidence(first["analysis_id"])
        finally:
            runtime.close()

        (bundle / (stem + ".json")).mkdir()
        (bundle / stem).mkdir()
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            second = runtime.analyze(
                operation, [source], {}, limits=options, continuation=first["continuation"]
            )
            shutil.copyfile(primary, bundle / stem / "nested.json")
            assert (
                runtime.analyze(operation, [source], {}, limits=options)["blocks"]
                == first["blocks"]
            )
            duplicate = bundle / "unrelated.JSON"
            shutil.copyfile(primary, duplicate)
            with pytest.raises(RuntimeFailure) as error:
                runtime.analyze(operation, [source], {}, limits=options)
            assert error.value.code == "UNSUPPORTED_FORMAT"
            shutil.rmtree(bundle)
            replay = runtime.analyze(
                operation,
                [EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])],
                {},
                limits=options,
                continuation=first["continuation"],
            )
        finally:
            runtime.close()
        assert second["blocks"] == replay["blocks"]
        assert second["blocks"][1]["rows"][0]["value_float"] == 0.5


def _assert_decode_failure(bundle: Path) -> None:
    runtime = AnalysisRuntime(evidence_directory=bundle.parent / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_benchmarks", [PathSource(path=str(bundle), format="nvbench")], {}
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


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


@pytest.mark.parametrize("change", ["none", "name", "sm-version", "missing-sm-version"])
@settings(max_examples=5, deadline=None)
@given(
    ordinal=st.integers(0, 255),
    sm_version=st.integers(0, 999),
    suffix=st.text(alphabet="abcdef", min_size=1, max_size=8),
    reverse_candidate=st.booleans(),
)
def test_nvbench_comparison_binds_the_device_ordinal_to_its_declared_model(
    change: str, ordinal: int, sm_version: int, suffix: str, reverse_candidate: bool
) -> None:
    baseline: dict[str, str | int] = {"name": f"GPU-{suffix}", "sm_version": sm_version}
    candidate = baseline.copy()
    if change == "name":
        candidate["name"] = f"other-GPU-{suffix}"
    elif change == "sm-version":
        candidate["sm_version"] = sm_version + 1
    elif change == "missing-sm-version":
        del candidate["sm_version"]

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        sources = []
        for index, model in enumerate((baseline, candidate)):
            bundle = _bundle(
                root / str(index),
                [1.0 + index],
                axis_values=[{"name": "device_model", "type": "int64", "value": "8"}],
            )
            path = bundle / "results.json"
            report = json.loads(path.read_bytes())
            report["benchmarks"][0]["states"][0]["device"] = ordinal
            inventory = [
                {"id": ordinal, **model},
                {"id": ordinal + 1, "name": f"unselected-{index}", "sm_version": 800},
            ]
            report["devices"] = inventory
            if index and reverse_candidate:
                inventory.reverse()
            path.write_text(json.dumps(report))
            sources.append(PathSource(path=str(bundle), format="nvbench"))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("compare_benchmarks", sources, {})
        finally:
            runtime.close()

        matches = change == "none"
        assert result["blocks"][0]["values"]["compatible_metric_count"] == int(matches)
        rows = result["blocks"][1]["rows"]
        assert [row["ratio"] for row in rows] == ([2.0] if matches else [])
        if matches:
            assert rows[0]["dimensions"]["device"] == ordinal
            assert rows[0]["dimensions"]["device_model"] == baseline
            assert rows[0]["dimensions"]["axis.device_model"] == "8"


@pytest.mark.parametrize("kind", ["empty", "missing", "duplicate", "boolean"])
@settings(max_examples=4, deadline=None)
@given(ordinal=st.integers(0, 255))
def test_sampled_nvbench_device_must_resolve_unambiguously_in_an_existing_inventory(
    kind: str, ordinal: int
) -> None:
    ids: dict[str, list[int | bool]] = {
        "empty": [],
        "missing": [ordinal + 1],
        "duplicate": [ordinal, ordinal],
        "boolean": [False],
    }
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        bundle = _bundle(root / "bundle", [1.0])
        path = bundle / "results.json"
        report = json.loads(path.read_bytes())
        report["benchmarks"][0]["states"][0]["device"] = ordinal
        report["devices"] = [{"id": value, "name": "GPU"} for value in ids[kind]]
        path.write_text(json.dumps(report))
        _assert_decode_failure(bundle)


@pytest.mark.parametrize("reserved", ["device_model", "axis_types"])
@pytest.mark.parametrize("has_inventory", [False, True])
@settings(max_examples=4, deadline=None)
@given(label=st.text(alphabet="abcdef", min_size=1, max_size=8))
def test_nvbench_legacy_label_cannot_supply_reserved_metadata(
    reserved: str, has_inventory: bool, label: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        state_name = f"{reserved}={label}, elements=16"
        bundle = _bundle(root / "bundle", [1.0, 2.0], state_name=state_name)
        model = {"name": "declared GPU", "sm_version": 900}
        if has_inventory:
            report = bundle / "results.json"
            document = json.loads(report.read_bytes())
            document["devices"] = [{"id": 0, **model}]
            report.write_text(json.dumps(document))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [PathSource(path=str(bundle), format="nvbench")]
        limits = RequestLimits(max_rows=1)
        try:
            first = runtime.analyze("summarize_benchmarks", sources, {}, limits=limits)
            dimensions = first["blocks"][1]["rows"][0]["dimensions"]
            assert dimensions["state"] == state_name
            assert dimensions["elements"] == "16"
            if has_inventory:
                assert dimensions["device_model"] == model
            else:
                assert "device_model" not in dimensions
            assert "axis_types" not in dimensions

            evidence = runtime.preserve_evidence(first["analysis_id"])
            manifest = runtime.read_evidence(evidence["evidence_id"])
            legacy = dict(manifest["body"]["analysis_request"])
            legacy.pop("offset")
            legacy["projection_implementation"].pop("nvbench_state_label", None)
            old_cursor = analysis_continuation(legacy, 1)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_benchmarks", sources, {}, limits=limits, continuation=old_cursor
                )
            assert failure.value.code == "INVALID_INPUT"

            resumed = runtime.analyze(
                "summarize_benchmarks",
                sources,
                {},
                limits=limits,
                continuation=first["continuation"],
            )
            assert resumed["blocks"][1]["rows"][0]["dimensions"] == dimensions
            assert resumed["blocks"][1]["rows"][0]["value_float"] == 2.0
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


@settings(max_examples=5, deadline=None)
@given(samples=st.lists(st.integers(1, 65536).map(float), min_size=1, max_size=6))
@example(samples=[1.0])
@example(samples=[])
def test_nvbench_comparison_does_not_match_series_without_observations(
    samples: list[float],
) -> None:
    for baseline, candidate in (([], samples), (samples, [])) if samples else (([], []),):
        with TemporaryDirectory() as directory:
            _check_empty_series(Path(directory), baseline, candidate)


def _check_empty_series(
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
    assert any(item.startswith("2 measurement(s) lacked") for item in result["limitations"])
    assert row["point_count"] == 3
    assert row["exponent"] == pytest.approx(2.0)
    if native_axes:
        assert row["dimensions"]["mode"] == "copy, set=1"


@pytest.mark.parametrize("change", ["order", "value", "type"])
@settings(max_examples=7, deadline=None)
@given(
    digits=st.integers(1, 2_000),
    reserved=st.sampled_from(["device", "type_config_index", "axis_types"]),
    prefixes=st.integers(1, 6),
)
def test_nvbench_comparison_uses_typed_axes_even_when_labels_coincide(
    change: str, digits: int, reserved: str, prefixes: int
) -> None:
    value = f"1.{digits:06d}"
    prefixed = "axis." * prefixes + reserved
    baseline_axes = [
        {"name": reserved, "type": "float64", "value": value},
        {"name": prefixed, "type": "string", "value": "x"},
    ]
    candidate = dict(baseline_axes[0])
    if change == "value":
        candidate["value"] = f"1.{digits + 1:06d}"
    if change == "type":
        candidate["type"] = "string"
    candidate_axes = [baseline_axes[1], candidate]

    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = [
            PathSource(
                path=str(
                    _bundle(
                        root / str(index),
                        [1.0],
                        state_name=(
                            "reordered display label"
                            if index == 1 and change == "order"
                            else "same display label"
                        ),
                        axis_values=axes,
                    )
                ),
                format="nvbench",
            )
            for index, axes in enumerate([baseline_axes, candidate_axes])
        ]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("compare_benchmarks", sources, {})
        finally:
            runtime.close()
    assert result["blocks"][0]["values"]["compatible_metric_count"] == int(change == "order")
    if change == "order":
        [row] = result["blocks"][1]["rows"]
        dimensions = row["dimensions"]
        assert dimensions["device"] == 0
        assert dimensions["type_config_index"] is None
        assert dimensions[f"axis.{reserved}"] == value
        assert dimensions[f"axis.{prefixed}"] == "x"
        assert dimensions["axis_types"] == {
            f"axis.{reserved}": "float64",
            f"axis.{prefixed}": "string",
        }


def test_nvbench_explicitly_empty_axes_ignore_different_display_labels(tmp_path: Path) -> None:
    baseline = _bundle(tmp_path / "baseline", [2.0], state_name="elements=4", axis_values=[])
    candidate = _bundle(tmp_path / "candidate", [1.0], state_name="elements=8", axis_values=[])
    report = candidate / "results.json"
    document = json.loads(report.read_text())
    document["benchmarks"][0]["states"][0]["axis_values"] = None
    report.write_text(json.dumps(document))

    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "compare_benchmarks",
            [PathSource(path=str(path), format="nvbench") for path in (baseline, candidate)],
            {},
        )
    finally:
        runtime.close()
    [row] = result["blocks"][1]["rows"]
    assert row["dimensions"] == {"device": 0, "type_config_index": None}
    assert row["ratio"] == 0.5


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
    _assert_decode_failure(bundle)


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


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("major", 1.0, None),
        ("major", 1.5, "DECODE_FAILURE"),
        ("major", True, "DECODE_FAILURE"),
        ("major", 2, "UNSUPPORTED_FORMAT"),
        ("is_skipped", "true", "DECODE_FAILURE"),
        ("is_skipped", None, "DECODE_FAILURE"),
        ("benchmarks", {}, "DECODE_FAILURE"),
        ("summaries", None, "DECODE_FAILURE"),
        ("summaries", [{}] * 1001, "LIMIT_EXCEEDED"),
    ],
    ids=(
        "equivalent-version",
        "fractional-version",
        "boolean-version",
        "future-version",
        "string-skip",
        "null-skip",
        "benchmark-object",
        "null-summaries",
        "summary-limit",
    ),
)
def test_nvbench_validates_native_discriminators_and_collection_shapes(
    tmp_path: Path, field: str, value: object, code: str | None
) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0])
    primary = bundle / "results.json"
    document = json.loads(primary.read_bytes())
    owner = {
        "major": document["meta"]["version"]["json"],
        "benchmarks": document,
        "summaries": document["benchmarks"][0]["states"][0],
        "is_skipped": document["benchmarks"][0]["states"][0],
    }[field]
    owner[field] = value
    primary.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    sources = [PathSource(path=str(bundle), format="nvbench")]
    try:
        if code is None:
            result = runtime.analyze("summarize_benchmarks", sources, {})
            assert result["blocks"][0]["values"]["measurement_count"] == 1
        else:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("summarize_benchmarks", sources, {})
            assert failure.value.code == code
    finally:
        runtime.close()


@pytest.mark.parametrize("index", [float("nan"), float("inf")])
def test_nvbench_rejects_nonfinite_state_identity(tmp_path: Path, index: float) -> None:
    bundle = _bundle(tmp_path / "bundle", [1.0])
    primary = bundle / "results.json"
    document = json.loads(primary.read_text())
    document["benchmarks"][0]["states"][0]["type_config_index"] = index
    primary.write_text(json.dumps(document))
    _assert_decode_failure(bundle)


@given(
    samples=st.lists(
        st.floats(width=32, min_value=0, allow_infinity=False), min_size=1, max_size=12
    ),
    change=st.sampled_from((-1, 0, 1)),
    leading_zeros=st.one_of(st.integers(0, 32), st.integers(4301, 5200)),
)
@example(samples=[1.0, 2.0], change=0, leading_zeros=5000)
@example(samples=[1.0, 2.0], change="huge", leading_zeros=0)
@example(samples=[1.0], change="limit", leading_zeros=5000)
@example(samples=[1.0], change="overflow", leading_zeros=5000)
@settings(max_examples=30, deadline=None)
def test_nvbench_decodes_exact_declared_sidecar_population(
    samples: list[float], change: int | str, leading_zeros: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = _bundle(root / "bundle", samples)
        metadata = bundle / "results.json"
        document = json.loads(metadata.read_bytes())
        fields = document["benchmarks"][0]["states"][0]["summaries"][0]["data"]
        digits = (
            str(len(samples) + change)
            if isinstance(change, int)
            else {"limit": "1000000", "overflow": "1000001", "huge": "9" * 5000}[change]
        )
        fields[1]["value"] = "0" * leading_zeros + digits
        metadata.write_text(json.dumps(document))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        source = PathSource(path=str(bundle), format="nvbench")
        try:
            if change:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_benchmarks", [source], {})
                expected = "LIMIT_EXCEEDED" if change in ("overflow", "huge") else "DECODE_FAILURE"
                assert failure.value.code == expected
            else:
                result = runtime.analyze("summarize_benchmarks", [source], {})
                assert [row["value_float"] for row in result["blocks"][1]["rows"]] == samples
        finally:
            runtime.close()


@pytest.mark.parametrize("field", ["filename", "size"])
@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_nvbench_ambiguous_sidecar_fields_fail_in_any_order(
    tmp_path: Path, field: str, order: tuple[int, ...]
) -> None:
    bundle = _bundle(tmp_path / "bundle", [3.0])
    metadata = bundle / "results.json"
    document = json.loads(metadata.read_bytes())
    summary = document["benchmarks"][0]["states"][0]["summaries"][0]
    fields = summary["data"]
    (bundle / "alternate.bin").write_bytes(struct.pack("<f", 9.0))
    original = next(datum for datum in fields if datum["name"] == field)
    fields.append({**original, "value": "alternate.bin" if field == "filename" else "2"})
    summary["data"] = [fields[index] for index in order]
    metadata.write_text(json.dumps(document))
    _assert_decode_failure(bundle)


@pytest.mark.parametrize("member", ["value", "data"])
def test_nvbench_duplicate_json_members_fail_closed(tmp_path: Path, member: str) -> None:
    bundle = _bundle(tmp_path / "bundle", [3.0])
    metadata = bundle / "results.json"
    (bundle / "alternate.bin").write_bytes(struct.pack("<f", 9.0))
    document = json.loads(metadata.read_bytes())
    summary = document["benchmarks"][0]["states"][0]["summaries"][0]
    if member == "value":
        datum = next(datum for datum in summary["data"] if datum["name"] == "filename")
        marker = json.dumps(datum["value"])
        datum["value"] = "__duplicate__"
        text = json.dumps(document).replace(
            '"__duplicate__"', f'{marker}, "value": "alternate.bin"'
        )
    else:
        data = json.dumps(summary["data"])
        summary["data"] = "__duplicate__"
        alternate = [
            {**datum, "value": "alternate.bin"} if datum["name"] == "filename" else datum
            for datum in json.loads(data)
        ]
        text = json.dumps(document).replace(
            '"__duplicate__"', f'{data}, "data": {json.dumps(alternate)}'
        )
    metadata.write_text(text)
    _assert_decode_failure(bundle)


@settings(max_examples=12, deadline=None)
@given(exponent=st.integers(53, 65), order=st.permutations([0, 1, 2, 3, 4]))
@example(exponent=54, order=[4, 3, 2, 1, 0])
@example(exponent=60, order=[1, 2, 3, 4, 0])
def test_nvbench_pooled_mean_is_independent_of_sidecar_sample_order(
    exponent: int, order: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        samples = [float(2**exponent), 1.0, 1.0, 1.0, 1.0]
        paths = [
            _bundle(tmp_path / "baseline", samples),
            _bundle(tmp_path / "permuted", [samples[i] for i in order]),
        ]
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
        assert row["baseline_mean"] == row["candidate_mean"]
        exact = Fraction(2**exponent + 4, 5)
        observed = row["baseline_mean"]
        if exact.denominator == 1:
            assert Fraction(observed) == exact
        else:
            assert observed == float(exact)
        assert row["ratio"] == 1.0


@pytest.mark.parametrize("member_name", ["results.json", "results.json-bin/0.bin"])
@settings(max_examples=8, deadline=None)
@given(sample=st.integers(1, 2**20))
def test_nvbench_decodes_only_admitted_bundle_members(member_name: str, sample: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = _bundle(root / "bundle", [float(sample)])
        member = path / member_name
        original = member.read_bytes()
        revised = (
            original.replace(b"cub.scan", b"cub.sort")
            if member_name.endswith(".json")
            else struct.pack("<f", sample + 1)
        )
        assert len(revised) == len(original) and revised != original
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        analyze = runtime.nvbench.analyze

        def read_during_revision(*args: Any, **kwargs: Any) -> Any:
            member.write_bytes(revised)
            try:
                return analyze(*args, **kwargs)
            finally:
                member.write_bytes(original)

        source = PathSource(path=str(path), format="nvbench")
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.nvbench, "analyze", read_during_revision)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_benchmarks", [source], {})
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"

            for payload, benchmark, value in (
                (original, "cub.scan.sample_times", sample),
                (
                    revised,
                    "cub.sort.sample_times"
                    if member_name.endswith(".json")
                    else "cub.scan.sample_times",
                    sample if member_name.endswith(".json") else sample + 1,
                ),
            ):
                member.write_bytes(payload)
                result = runtime.analyze("summarize_benchmarks", [source], {})
                [row] = result["blocks"][1]["rows"]
                assert row["benchmark"] == benchmark
                assert row["value_float"] == value
                assert member.read_bytes() == payload
        finally:
            runtime.close()


@settings(max_examples=5, deadline=None)
@given(times=st.integers(1, 1001), tail_size=st.integers(1, 8))
@example(times=1, tail_size=2)
@example(times=1001, tail_size=1)
def test_nvbench_resume_across_inputs_preserves_native_positions(
    times: int, tail_size: int
) -> None:
    with TemporaryDirectory() as directory:
        _resume_samples(Path(directory), times, tail_size)


def _resume_samples(tmp_path: Path, times: int, tail_size: int) -> None:
    # A bounded native projection holds 1001 rows. Move the source boundary
    # through the projection, including an exact split between inputs.
    split = 1001 - times
    freqs = split + tail_size
    first = _bundle(tmp_path / "times", [0.125] * times)
    second = _bundle(tmp_path / "freqs", [float(i) for i in range(freqs)])
    report = second / "results.json"
    report.write_text(report.read_text().replace("file/sample_times", "file/sample_freqs"))
    sources = [PathSource(path=str(path), format="nvbench") for path in (first, second)]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        first_page = runtime.analyze("summarize_benchmarks", sources, {})
        metrics = first_page["blocks"][0]["values"]
        assert metrics["sample_counts"] == {"sample_times": times, "sample_freqs": freqs}
        assert metrics["next_nvbench_offset"] == 1001
        args = {"nvbench_offset": metrics["next_nvbench_offset"]}
        tail = runtime.analyze("summarize_benchmarks", sources, args)
        assert tail["coverage"] == {
            "complete": True,
            "rows_returned": tail_size,
            "rows_observed": tail_size,
        }
        assert [
            (r["input_index"], r["value_index"], r["value_float"])
            for r in tail["blocks"][1]["rows"]
        ] == [(1, i, float(i)) for i in range(split, freqs)]
        assert metrics["projected_sample_counts"] == (
            {"sample_times": times, "sample_freqs": split} if split else {"sample_times": times}
        )
        args = {"nvbench_series": "sample_freqs", "nvbench_offset": freqs - 1}
        selected = runtime.analyze("summarize_benchmarks", sources, args)
        assert selected["blocks"][1]["rows"] == tail["blocks"][1]["rows"][-1:]
        for end in ({"nvbench_offset": times + freqs}, {**args, "nvbench_offset": freqs}):
            with pytest.raises(RuntimeFailure) as boundary:
                runtime.analyze("summarize_benchmarks", sources, end)
            assert boundary.value.code == "INVALID_INPUT"
        next(first.rglob("*.bin")).write_bytes(struct.pack("<f", float("nan")) * times)
        with pytest.raises(RuntimeFailure) as error:
            runtime.analyze("summarize_benchmarks", sources, args)
        assert error.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("mode", ["python", "shell", "conflict"])
def test_nvbench_never_injects_output_into_an_unqualified_command(
    tmp_path: Path, mode: str
) -> None:
    command = [executable, "-c", "from pathlib import Path; Path('ran').touch()"]
    if mode == "shell":
        if not (shell := shutil.which("sh")):
            pytest.skip("Requires sh")
        command = [shell, "-c", "touch ran"]
    if mode == "conflict":
        command.extend(["--jsonbin", "other.json"])
    target = CaptureTarget(argv=command, cwd=str(tmp_path), provider_id="nvbench")
    with (
        contextlib.closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime,
        pytest.raises(RuntimeFailure, match="NVBench") as error,
    ):
        anyio.run(runtime.capture_and_analyze, target, "summarize_benchmarks")
    assert error.value.code == ("INVALID_INPUT" if mode == "conflict" else "UNAVAILABLE_CAPABILITY")
    assert not (tmp_path / "ran").exists()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses an executable NVBench CLI fixture")
@pytest.mark.parametrize("mode", ["valid", "unrelated", "failure", "changed", "oversized", "case"])
@settings(max_examples=3, deadline=None)
@given(minor=st.integers(0, 1_000))
def test_nvbench_binds_the_version_check_to_the_measured_command(mode: str, minor: int) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        _bundle(root / "fixture", [0.004])
        benchmark = root / "benchmark"
        benchmark.write_text(
            f"#!{executable}\n"
            "import os, shutil, sys\nfrom pathlib import Path\n"
            "if sys.argv[1:] == ['--version']:\n"
            "    mode = os.environ['TEST_MODE']\n"
            "    Path('checked').touch()\n"
            "    if mode == 'changed': Path(__file__).write_text('#!/bin/sh\\ntouch ran\\n')\n"
            f"    banner = 'NVBench v1.{minor}.0 (main:abc)'\n"
            "    if mode == 'unrelated': banner = 'Other ' + banner\n"
            "    if mode == 'oversized': banner += ' ' * 2000\n"
            "    print(banner)\n"
            "    sys.exit(int(mode == 'failure'))\n"
            "Path('ran').touch()\n"
            "assert sys.argv[1:-1] == ['--benchmark', 'cub.scan', '--jsonbin']\n"
            "shutil.copytree('fixture', Path(sys.argv[-1]).parent, dirs_exist_ok=True)\n"
        )
        benchmark.chmod(0o700)
        target = CaptureTarget(
            argv=[str(benchmark), "--benchmark", "cub.scan"],
            cwd=folder,
            environment={"TEST_MODE": "valid" if mode == "case" else mode},
            provider_id="nvbench",
        )
        with contextlib.closing(
            AnalysisRuntime(
                evidence_directory=root / "store", limits=RequestLimits(max_output_bytes=1024)
            )
        ) as runtime:
            if mode == "valid":
                result = anyio.run(runtime.capture_and_analyze, target, "summarize_benchmarks")
                assert result["blocks"][1]["rows"][0]["value_float"] == pytest.approx(0.004)
            else:

                async def capture() -> None:
                    experiment = None
                    if mode == "case":
                        experiment = ExperimentDesign(
                            cases=[
                                ExperimentCase(name="baseline"),
                                ExperimentCase(
                                    name="candidate", environment={"TEST_MODE": "failure"}
                                ),
                            ],
                            blocks=1,
                            seed=0,
                            metric="wall_time_ns",
                            estimand="median_difference",
                            practical_threshold=0,
                        )
                    await runtime.capture_and_analyze(
                        target, "summarize_benchmarks", experiment=experiment
                    )

                with pytest.raises(RuntimeFailure) as error:
                    anyio.run(capture)
                assert error.value.code == (
                    "MISSING_OR_CHANGED_INPUT" if mode == "changed" else "UNAVAILABLE_CAPABILITY"
                )
        assert (root / "checked").exists()
        assert (root / "ran").exists() == (mode == "valid")
