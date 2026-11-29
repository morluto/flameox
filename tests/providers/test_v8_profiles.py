from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.v8_profiles_contract import V8_PROFILE_WORKER, V8ProfileRequest


@pytest.mark.process
@pytest.mark.golden
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
def test_v8_profiles_rank_globally_without_merging_artifact_weights(
    tmp_path: Path, profile_kind: str
) -> None:
    cpu = profile_kind == "cpu"
    format_name = "cpuprofile" if cpu else "heapprofile"
    operation = "rank_cpu_hotspots" if cpu else "rank_allocation_hotspots"
    sources = []
    digests = []
    # Each profile fits the provider bound. Together their 1,002 rows exceed it.
    leaf_ids = list(range(2, 502))
    for weight in (1, 3):
        leaves = [
            {
                "id": node_id,
                "callFrame": {"functionName": f"work-{node_id}"},
                "selfSize": 10 * weight,
                "children": [],
            }
            for node_id in leaf_ids
        ]
        root = {
            "id": 1,
            "callFrame": {"functionName": "root"},
            "selfSize": 0,
            "children": leaf_ids if cpu else leaves,
        }
        payload = (
            {"nodes": [root, *leaves], "samples": leaf_ids * weight}
            if cpu
            else {
                "head": root,
                "samples": [{"nodeId": node_id, "size": 10 * weight} for node_id in leaf_ids],
            }
        )
        path = tmp_path / f"profile-{weight}.{format_name}"
        data = json.dumps(payload).encode()
        path.write_bytes(data)
        sources.append(PathSource(path=str(path)))
        digests.append(hashlib.sha256(data).hexdigest())

    runtime = AnalysisRuntime(
        evidence_directory=tmp_path / "store", limits=RequestLimits(max_rows=1000)
    )
    try:
        with pytest.raises(RuntimeFailure) as too_many:
            runtime.analyze(operation, sources * 17, {})
        assert too_many.value.code == "INVALID_INPUT"
        with pytest.raises(RuntimeFailure) as mixed:
            runtime.analyze(
                operation,
                [
                    PathSource(path=str(tmp_path / "missing")),
                    sources[1].model_copy(update={"format": "pstats" if cpu else "memray"}),
                ],
                {},
            )
        assert mixed.value.code == "INVALID_INPUT"

        first = runtime.analyze(operation, sources, {})
        second = runtime.analyze(operation, sources, {}, continuation=first["continuation"])
        assert first["blocks"][0]["values"] == (
            {"profile_count": 2, "node_count": 1002, "sample_count": 2000}
            if cpu
            else {
                "profile_count": 2,
                "node_count": 1002,
                "sample_count": 1000,
                "total_sampled_bytes": 20000,
            }
        )
        assert first["coverage"] == {
            "rows_observed": 1002,
            "rows_returned": 1000,
            "complete": False,
        }
        rows = first["blocks"][1]["rows"]
        high, low = rows[:500], rows[500:]
        assert {(r["artifact_id"], r["self_value"]) for r in high} == {
            (digests[1], 3 if cpu else 30)
        }
        assert {(r["artifact_id"], r["self_value"]) for r in low} == {
            (digests[0], 1 if cpu else 10)
        }
        assert {r["function"] for r in high} == {f"work-{node_id}" for node_id in leaf_ids}
        assert {r["function"]: r["frame_id"] for r in high} == {
            r["function"]: r["frame_id"] for r in low
        }

        assert second["coverage"] == {"rows_observed": 1002, "rows_returned": 1, "complete": False}
        (last,) = second["blocks"][1]["rows"]
        assert (last["function"], last["artifact_id"], last["self_value"]) == (
            "root",
            digests[1],
            0,
        )
        assert second["truncation"]["reason"] == "provider_limit"
        assert second["continuation"] is None
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@pytest.mark.parametrize("field", ["tree", "samples"])
@pytest.mark.parametrize("invalid", [None, {}, 1, "invalid"])
def test_v8_profiles_reject_malformed_required_fields(
    tmp_path: Path, profile_kind: str, field: str, invalid: object
) -> None:
    node = {"id": 1, "callFrame": {"functionName": "work"}, "children": [], "selfSize": 0}
    tree_field = "nodes" if profile_kind == "cpu" else "head"
    payload: dict[str, object] = {
        tree_field: [node] if profile_kind == "cpu" else node,
        "samples": [],
    }
    payload[tree_field if field == "tree" else field] = invalid
    format_name = "cpuprofile" if profile_kind == "cpu" else "heapprofile"
    profile = tmp_path / f"profile.{format_name}"
    profile.write_text(json.dumps(payload))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "rank_cpu_hotspots" if profile_kind == "cpu" else "rank_allocation_hotspots",
                [PathSource(path=str(profile), format=format_name)],
                {},
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
def test_v8_profiles_accept_empty_sample_arrays(tmp_path: Path, profile_kind: str) -> None:
    node = {"id": 1, "callFrame": {"functionName": "work"}, "children": [], "selfSize": 0}
    payload = (
        {"nodes": [node], "samples": []} if profile_kind == "cpu" else {"head": node, "samples": []}
    )
    format_name = "cpuprofile" if profile_kind == "cpu" else "heapprofile"
    profile = tmp_path / f"profile.{format_name}"
    profile.write_text(json.dumps(payload))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots" if profile_kind == "cpu" else "rank_allocation_hotspots",
            [PathSource(path=str(profile), format=format_name)],
            {},
        )
        assert result["coverage"]["complete"] is True
        assert result["blocks"][0]["values"]["sample_count"] == 0
    finally:
        runtime.close()


@pytest.mark.process
def test_cpu_profile_uses_explicit_isolated_worker_without_repository(tmp_path: Path) -> None:
    profile = tmp_path / "cpu.cpuprofile"
    profile.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": 1,
                        "callFrame": {
                            "functionName": "main",
                            "url": (tmp_path / "index.js").as_uri(),
                            "scriptId": "1",
                            "lineNumber": 1,
                            "columnNumber": 0,
                        },
                        "hitCount": 2,
                        "children": [],
                    }
                ],
                "samples": [1, 1],
                "startTime": 0,
                "endTime": 100,
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="cpuprofile")],
            {},
        )
    finally:
        runtime.close()

    assert result["provider"]["id"] == "v8-cpu-profile"
    assert result["blocks"][0]["values"]["sample_count"] == 2
    row = result["blocks"][1]["rows"][0]
    assert row["function"] == "main"
    assert row["file"] == (tmp_path / "index.js").as_uri()
    assert (row["line"], row["column"]) == (1, 0)
    assert row["symbolization"] == "complete"
    assert row["self_value"] == 2
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@given(
    coordinates=st.dictionaries(
        st.sampled_from(("lineNumber", "columnNumber")),
        st.one_of(st.integers(-1000, 1000), st.sampled_from([False, True, None, "1", 1.5, {}, []])),
        max_size=2,
    )
)
@example(coordinates={})
@example(coordinates={"lineNumber": 0})
@example(coordinates={"columnNumber": 0})
@example(coordinates={"lineNumber": -1, "columnNumber": -1})
@example(coordinates={"lineNumber": -2})
@example(coordinates={"columnNumber": -2})
@example(coordinates={"lineNumber": 0, "columnNumber": 0})
@example(coordinates={"lineNumber": True})
@example(coordinates={"columnNumber": False})
@example(coordinates={"lineNumber": {}})
@example(coordinates={"columnNumber": []})
@example(coordinates={"lineNumber": None})
@example(coordinates={"columnNumber": "1"})
@example(coordinates={"lineNumber": 1.5})
@settings(max_examples=14, deadline=None)
def test_v8_hotspots_preserve_native_coordinates_and_reject_invalid_positions(
    profile_kind: str, coordinates: dict[str, object]
) -> None:
    frame = {"functionName": "work", "url": "app.js", **coordinates}
    if profile_kind == "cpu":
        payload = {
            "nodes": [{"id": 1, "callFrame": frame, "children": []}],
            "samples": [1],
        }
        operation, format_name = "rank_cpu_hotspots", "cpuprofile"
    else:
        payload = {
            "head": {"id": 1, "callFrame": frame, "selfSize": 64, "children": []},
            "samples": [{"size": 64, "nodeId": 1}],
        }
        operation, format_name = "rank_allocation_hotspots", "heapprofile"
    with TemporaryDirectory() as directory:
        profile = Path(directory) / f"profile.{format_name}"
        profile.write_text(json.dumps(payload))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            source = PathSource(path=str(profile), format=format_name)
            if any(type(value) is not int or value < -1 for value in coordinates.values()):
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, [source], {})
                assert failure.value.code == "DECODE_FAILURE"
                return
            result = runtime.analyze(operation, [source], {})
        finally:
            runtime.close()
    row = result["blocks"][1]["rows"][0]
    assert (row["line"], row["column"]) == (
        coordinates.get("lineNumber", -1),
        coordinates.get("columnNumber", -1),
    )
    assert row["function"] == "work"
    assert row["file"] == "app.js"


@pytest.mark.process
@pytest.mark.parametrize("hit_count", [None, 99])
def test_cpu_hotspots_count_exported_samples_when_hit_metadata_differs(
    tmp_path: Path, hit_count: int | None
) -> None:
    root = {
        "id": 1,
        "callFrame": {"functionName": "root", "url": "app.js"},
        "children": [2],
    }
    leaf = {
        "id": 2,
        "callFrame": {"functionName": "leaf", "url": "app.js"},
        "children": [],
    }
    if hit_count is not None:
        root["hitCount"] = hit_count
        leaf["hitCount"] = hit_count
    profile = tmp_path / "cpu.cpuprofile"
    profile.write_text(json.dumps({"nodes": [root, leaf], "samples": [1, 2, 2]}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots", [PathSource(path=str(profile), format="cpuprofile")], {}
        )
    finally:
        runtime.close()
    rows = {row["function"]: row for row in result["blocks"][1]["rows"]}
    assert result["blocks"][0]["values"]["sample_count"] == 3
    assert rows["root"]["self_value"] == rows["root"]["sample_count"] == 1
    assert rows["root"]["inclusive_value"] == 3
    assert rows["leaf"]["self_value"] == rows["leaf"]["sample_count"] == 2
    assert sum(row["self_value"] for row in rows.values()) == 3


@pytest.mark.process
def test_cpu_profile_rejects_samples_for_unknown_nodes(tmp_path: Path) -> None:
    profile = tmp_path / "cpu.cpuprofile"
    profile.write_text(
        json.dumps(
            {
                "nodes": [
                    {
                        "id": 1,
                        "callFrame": {
                            "functionName": "main",
                            "url": "app.js",
                            "scriptId": "1",
                            "lineNumber": 1,
                            "columnNumber": 0,
                        },
                        "hitCount": 1,
                        "children": [],
                    }
                ],
                "samples": [2],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "rank_cpu_hotspots",
                [PathSource(path=str(profile), format="cpuprofile")],
                {},
            )
    finally:
        runtime.close()

    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.process
@pytest.mark.parametrize("kind", ["cpu", "heap"])
@given(
    script_ids=st.lists(st.integers(1, 999), min_size=2, max_size=2, unique=True),
    samples=st.lists(st.integers(2, 5), min_size=1, max_size=12),
    sizes=st.lists(st.integers(1, 1024), min_size=4, max_size=4),
)
@settings(max_examples=6, deadline=None)
def test_v8_assigns_repeated_locations_to_their_native_scripts(
    kind: str, script_ids: list[int], samples: list[int], sizes: list[int]
) -> None:
    from tempfile import TemporaryDirectory

    # Two call paths use the first script, one uses the second, and one has no ID.
    scripts = [str(script_ids[0]), str(script_ids[0]), str(script_ids[1]), None]
    locations = [
        {
            "id": node,
            "callFrame": {
                "functionName": "work",
                "url": "app.js",
                "lineNumber": 3,
                "columnNumber": 2,
                **({"scriptId": script} if script is not None else {}),
            },
            "children": [],
            "selfSize": size,
        }
        for node, (script, size) in enumerate(zip(scripts, sizes, strict=True), start=2)
    ]
    expected = {}
    for script in set(scripts):
        ids = [node for node, assigned in enumerate(scripts, start=2) if assigned == script]
        count = sum(samples.count(node) for node in ids)
        value = count if kind == "cpu" else sum(sizes[node - 2] for node in ids)
        expected[f"v8-script:{script}" if script else None] = (count, value)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources = []
        for capture in (1, 2):
            root_node = {
                "id": 1,
                "callFrame": {"functionName": "root", "url": "app.js", "scriptId": str(capture)},
                "selfSize": 0,
            }
            if kind == "cpu":
                body = {
                    "nodes": [{**root_node, "children": [2, 3, 4, 5]}, *locations],
                    "samples": samples,
                }
                operation, suffix = "rank_cpu_hotspots", "cpuprofile"
            else:
                body = {
                    "head": {**root_node, "children": locations},
                    "samples": [{"size": 64, "nodeId": node} for node in samples],
                }
                operation, suffix = "rank_allocation_hotspots", "heapprofile"
            path = root / f"{capture}.{suffix}"
            path.write_text(json.dumps(body))
            sources.append(PathSource(path=str(path)))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(operation, sources, {})
        finally:
            runtime.close()
    rows = result["blocks"][1]["rows"]
    assert result["blocks"][0]["values"]["sample_count"] == 2 * len(samples)
    assert len({row["frame_id"] for row in rows if row["function"] == "root"}) == 1
    work = [row for row in rows if row["function"] == "work"]
    assert len({row["frame_id"] for row in work}) == len(work) == 6
    for artifact in {row["artifact_id"] for row in work}:
        assert {
            row["module"]: (row["sample_count"], row["self_value"])
            for row in work
            if row["artifact_id"] == artifact
        } == expected
    assert all((row["line"], row["column"]) == (3, 2) for row in work)


@pytest.mark.process
@pytest.mark.parametrize("kind", ["cpu", "heap"])
@given(weight=st.integers(1, 8))
@settings(max_examples=3, deadline=None)
def test_v8_anonymous_display_label_preserves_native_attribution(kind: str, weight: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        children = [
            {
                "id": node,
                "children": [],
                "selfSize": size,
                "callFrame": {"functionName": name, "url": "work.js", "scriptId": "1"},
            }
            for node, name, size in ((2, "", weight), (3, "(anonymous)", weight + 1))
        ]
        parent = {"id": 1, "selfSize": 0, "callFrame": {"functionName": "root", "url": "work.js"}}
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        identities = []
        try:
            for order in (children, children[::-1]):
                if kind == "cpu":
                    path = root / "work.cpuprofile"
                    operation = "rank_cpu_hotspots"
                    profile = {
                        "nodes": [{**parent, "children": [item["id"] for item in order]}, *order],
                        "samples": [2] * weight + [3] * (weight + 1),
                    }
                else:
                    path = root / "work.heapprofile"
                    operation = "rank_allocation_hotspots"
                    profile = {"head": {**parent, "children": order}, "samples": []}
                path.write_text(json.dumps(profile))
                result = runtime.analyze(operation, [PathSource(path=str(path))], {})
                rows = [r for r in result["blocks"][1]["rows"] if r["function"] == "(anonymous)"]
                assert {r["symbolization"]: r["self_value"] for r in rows} == {
                    "partial": weight,
                    "complete": weight + 1,
                }
                assert len({r["frame_id"] for r in rows}) == 2
                identities.append({r["symbolization"]: r["frame_id"] for r in rows})
        finally:
            runtime.close()
        assert identities[0] == identities[1]


@pytest.mark.process
def test_v8_heap_profile_reports_unresolved_samples_without_guessing_frames(tmp_path: Path) -> None:
    profile = tmp_path / "memory.heapprofile"
    profile.write_text(
        json.dumps(
            {
                "head": {
                    "callFrame": {"functionName": "allocate", "url": "app.js"},
                    "selfSize": 64,
                    "id": 1,
                    "children": [],
                },
                "samples": [{"size": 64, "nodeId": 2}],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("rank_allocation_hotspots", [PathSource(path=str(profile))], {})
    finally:
        runtime.close()

    metrics = result["blocks"][0]["values"]
    assert metrics["unresolved_sample_count"] == 1
    assert metrics["unresolved_sampled_bytes"] == 64
    assert metrics["sample_count"] == 1
    assert result["blocks"][1]["rows"][0]["sample_count"] == 0
    assert result["coverage"]["complete"] is False
    assert result["truncation"] is None
    assert result["continuation"] is None
    assert any("frame attribution is unavailable" in item for item in result["limitations"])


@pytest.mark.process
def test_v8_heap_profile_rejects_malformed_sample_size(tmp_path: Path) -> None:
    profile = tmp_path / "memory.heapprofile"
    profile.write_text(
        json.dumps(
            {
                "head": {
                    "callFrame": {"functionName": "root", "url": "app.js"},
                    "selfSize": 0,
                    "id": 1,
                    "children": [],
                },
                "samples": [{"size": -1, "nodeId": 2}],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("rank_allocation_hotspots", [PathSource(path=str(profile))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
def test_v8_raw_node_bound_is_independent_from_hotspot_row_limit(tmp_path: Path) -> None:
    profile = tmp_path / "large.cpuprofile"
    nodes = [
        {
            "id": index,
            "callFrame": {
                "functionName": "shared",
                "url": "app.js",
                "scriptId": "1",
                "lineNumber": 1,
                "columnNumber": 0,
            },
            "hitCount": 1 if index == 1 else 0,
            "children": [index + 1] if index < 1_002 else [],
        }
        for index in range(1, 1_003)
    ]
    profile.write_text(json.dumps({"nodes": nodes, "samples": [1]}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="cpuprofile")],
            {},
            limits=RequestLimits(max_rows=10),
        )
    finally:
        runtime.close()

    assert result["blocks"][0]["values"] == {"node_count": 1_002, "sample_count": 1}
    assert len(result["blocks"][1]["rows"]) == 1
    assert result["coverage"] == {"rows_returned": 1, "rows_observed": 1, "complete": True}


@pytest.mark.process
def test_v8_hotspot_projection_bounds_distinct_aggregated_frames(tmp_path: Path) -> None:
    profile = tmp_path / "many-frames.cpuprofile"
    nodes = [
        {
            "id": index,
            "callFrame": {
                "functionName": f"frame-{index}",
                "url": "app.js",
                "scriptId": "1",
                "lineNumber": index,
                "columnNumber": 0,
            },
            "hitCount": 1 if index == 1 else 0,
            "children": [index + 1] if index < 1_002 else [],
        }
        for index in range(1, 1_003)
    ]
    profile.write_text(json.dumps({"nodes": nodes, "samples": [1]}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="cpuprofile")],
            {},
            limits=RequestLimits(max_rows=10),
        )
    finally:
        runtime.close()

    assert result["coverage"] == {
        "rows_returned": 10,
        "rows_observed": 1_002,
        "complete": False,
    }
    assert result["blocks"][1]["rows"][0]["self_value"] == 1


@pytest.mark.process
@pytest.mark.parametrize("children", [[42], [[]], [None], {}, False])
def test_v8_heap_rejects_malformed_child_nodes(tmp_path: Path, children: object) -> None:
    profile = tmp_path / "memory.heapprofile"
    profile.write_text(
        json.dumps(
            {
                "head": {
                    "id": 1,
                    "selfSize": 12,
                    "callFrame": {"functionName": "work", "url": "work.js"},
                    "children": children,
                },
                "samples": [],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze("rank_allocation_hotspots", [PathSource(path=str(profile))], {})
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
def test_v8_heap_ignores_unrelated_nested_measurement_fields(tmp_path: Path) -> None:
    profile = tmp_path / "memory.heapprofile"
    profile.write_text(
        json.dumps(
            {
                "head": {
                    "id": 1,
                    "selfSize": 12,
                    "callFrame": {"functionName": "work", "url": "work.js"},
                    "children": [],
                    "extra": {"id": 99, "selfSize": 999, "children": []},
                },
                "samples": [{"size": 12, "nodeId": 1, "extra": {"size": 999, "nodeId": 2}}],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("rank_allocation_hotspots", [PathSource(path=str(profile))], {})
        assert result["blocks"][0]["values"]["total_sampled_bytes"] == 12
        row = result["blocks"][1]["rows"][0]
        assert row["sample_count"] == 1
        assert row["self_value"] == 12
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@pytest.mark.parametrize("extra", ['"samples.item": 1', '"extra": {"id": 1, "id": 2}'])
def test_v8_validates_literal_native_object_fields(
    tmp_path: Path, profile_kind: str, extra: str
) -> None:
    if profile_kind == "cpu":
        payload: dict[str, object] = {
            "nodes": [{"id": 1, "callFrame": {"functionName": "work"}}],
            "samples": [],
        }
        operation, format_name = "rank_cpu_hotspots", "cpuprofile"
    else:
        payload = {
            "head": {
                "id": 1,
                "selfSize": 12,
                "callFrame": {"functionName": "work"},
                "children": [],
            },
            "samples": [],
        }
        operation, format_name = "rank_allocation_hotspots", "heapprofile"
    artifact = tmp_path / f"native.{format_name}"
    artifact.write_text(json.dumps(payload)[:-1] + "," + extra + "}")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if "samples.item" in extra:
            result = runtime.analyze(operation, [PathSource(path=str(artifact))], {})
            assert result["blocks"][0]["values"]["sample_count"] == 0
        else:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(operation, [PathSource(path=str(artifact))], {})
            assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@given(data=st.data(), node_count=st.integers(1, 10))
@settings(max_examples=15, deadline=None)
@pytest.mark.process
def test_native_v8_tree_attributes_each_sample_to_its_call_path(
    data: st.DataObject, node_count: int
) -> None:
    from collections import Counter

    parents = [data.draw(st.integers(0, child - 1)) for child in range(1, node_count)]
    names = data.draw(
        st.lists(st.sampled_from(("a", "b", "c")), min_size=node_count, max_size=node_count)
    )
    samples = data.draw(st.lists(st.integers(0, node_count - 1), max_size=16))
    order = data.draw(st.permutations(tuple(range(node_count))))
    self_counts = Counter(names[leaf] for leaf in samples)
    inclusive: Counter[str] = Counter()
    for leaf in samples:
        while True:
            inclusive[names[leaf]] += 1
            if leaf == 0:
                break
            leaf = parents[leaf - 1]
    nodes = [
        {
            "id": i + 1,
            "children": [j + 1 for j in range(1, node_count) if parents[j - 1] == i],
            "callFrame": {"functionName": names[i], "url": "work.js"},
            "hitCount": 123,
        }
        for i in order
    ]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "native.cpuprofile"
        path.write_text(json.dumps({"samples": [i + 1 for i in samples], "nodes": nodes}))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("rank_cpu_hotspots", [PathSource(path=str(path))], {})
            detached = {"id": node_count + 1, "callFrame": {"functionName": "detached"}}
            path.write_text(
                json.dumps({"samples": [i + 1 for i in samples], "nodes": [*nodes, detached]})
            )
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "rank_cpu_hotspots", [PathSource(path=str(path), format="cpuprofile")], {}
                )
            assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()
    assert result["blocks"][0]["values"]["sample_count"] == len(samples)
    assert len(result["blocks"][1]["rows"]) == len(set(names))
    assert {
        row["function"]: (row["self_value"], row["inclusive_value"])
        for row in result["blocks"][1]["rows"]
    } == {name: (self_counts[name], inclusive[name]) for name in names}


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@settings(max_examples=4, deadline=None)
@given(
    parents=st.lists(st.integers(0, 9), min_size=1, max_size=8),
    samples=st.lists(st.integers(0, 9), min_size=2, max_size=10),
)
@example(parents=[0, 0, 1], samples=[3, 1])
def test_v8_reader_enforces_node_and_sample_budgets_before_frame_aggregation(
    profile_kind: Literal["cpu", "heap"], parents: list[int], samples: list[int]
) -> None:
    nodes: list[dict[str, Any]] = [
        {"id": index + 1, "callFrame": {"functionName": "shared"}, "selfSize": 0, "children": []}
        for index in range(len(parents) + 1)
    ]
    for child, parent in enumerate(parents, 1):
        nodes[parent % child]["children"].append(
            nodes[child]["id"] if profile_kind == "cpu" else nodes[child]
        )
    sampled_ids = [nodes[i % len(nodes)]["id"] for i in samples]
    payload = (
        {"nodes": nodes, "samples": sampled_ids}
        if profile_kind == "cpu"
        else {"head": nodes[0], "samples": [{"nodeId": i, "size": 1} for i in sampled_ids]}
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.json"
        path.write_text(json.dumps(payload))
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        request = V8ProfileRequest(
            profile_kind=profile_kind,
            source=WorkerInputFile(
                path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                byte_length=path.stat().st_size,
            ),
            max_nodes=len(nodes),
            max_samples=len(samples),
            max_rows=1,
        )
        result = harness.run_typed_sync(V8_PROFILE_WORKER, request)
        assert (result.node_count, result.sample_count) == (len(nodes), len(samples))
        assert result.frame_count == 1 and not result.truncated
        for bound, count in (("max_nodes", len(nodes)), ("max_samples", len(samples))):
            with pytest.raises(DomainError) as failure:
                harness.run_typed_sync(
                    V8_PROFILE_WORKER, request.validated_copy(update={bound: count - 1})
                )
            assert failure.value.code == ErrorCode.LIMIT_EXCEEDED


@pytest.mark.parametrize("duplicate", [False, True], ids=["name-budget", "duplicate-member"])
def test_v8_root_validation_shares_the_checked_member_stream(
    tmp_path: Path, duplicate: bool
) -> None:
    from flameox.workers.v8_profiles import _validate_profile_root

    path = tmp_path / "profile.cpuprofile"
    if duplicate:
        path.write_text('{"nodes":[],"samples":[],"timeDeltas":[],"x":{"a":1,"a":2}}')
    else:
        # Distinct names in one open object must stop the first pass at the shared budget.
        members = ",".join(f'"k{index}":0' for index in range(70_000))
        path.write_text('{"nodes":[],"samples":[],"timeDeltas":[],"x":{' + members + "}}")
    with pytest.raises(DomainError) as failure:
        _validate_profile_root(
            WorkerInputFile(
                path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                byte_length=path.stat().st_size,
            ),
            {"nodes": "start_array", "samples": "start_array"},
        )
    expected = ErrorCode.DECODE_FAILURE if duplicate else ErrorCode.LIMIT_EXCEEDED
    assert failure.value.code == expected


@pytest.mark.process
@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@settings(max_examples=6, deadline=None)
@given(
    padding=st.integers(min_value=1, max_value=24),
    mutation=st.sampled_from(["grow", "shrink", "same-size"]),
)
def test_v8_workers_reject_a_profile_changed_after_admission(
    profile_kind: str, padding: int, mutation: str
) -> None:
    cpu = profile_kind == "cpu"
    node = {"id": 1, "callFrame": {"functionName": "root"}, "selfSize": 1, "children": []}
    content = (
        {"nodes": [node], "samples": [1]}
        if cpu
        else {"head": node, "samples": [{"nodeId": 1, "size": 1}]}
    )
    base = json.dumps(content).encode()
    admitted = base + b" " * padding
    updated = {
        "grow": admitted + b" ",
        "shrink": admitted[:-1],
        "same-size": admitted[:-1] + b"\t",
    }[mutation]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / ("profile.cpuprofile" if cpu else "profile.heapprofile")
        path.write_bytes(admitted)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        original = runtime.workers.run_typed_sync_session

        def change_input(*args: Any, **kwargs: Any) -> Any:
            path.write_bytes(updated)
            return original(*args, **kwargs)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.workers, "run_typed_sync_session", change_input)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(
                        "rank_cpu_hotspots" if cpu else "rank_allocation_hotspots",
                        [PathSource(path=str(path))],
                        {},
                    )
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            assert failure.value.message == "The worker input changed after admission."
        finally:
            runtime.close()


@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
def test_v8_parser_rejects_a_same_length_revision_between_passes(
    profile_kind: Literal["cpu", "heap"], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from flameox.workers.input_file import open_verified_worker_input
    from flameox.workers.v8_profiles import _parse_cpu, _parse_heap

    def profile(name: str) -> bytes:
        node = {
            "id": 1,
            "callFrame": {"functionName": name},
            "selfSize": 1,
            "children": [],
        }
        if profile_kind == "cpu":
            return json.dumps({"nodes": [node], "samples": [1]}).encode()
        return json.dumps({"head": node, "samples": [{"nodeId": 1, "size": 1}]}).encode()

    admitted = profile("root")
    revised = profile("leaf")
    assert len(admitted) == len(revised) and admitted != revised
    path = tmp_path / ("profile.cpuprofile" if profile_kind == "cpu" else "profile.heapprofile")
    path.write_bytes(admitted)
    request = V8ProfileRequest(
        profile_kind=profile_kind,
        source=WorkerInputFile(
            path=str(path),
            sha256=hashlib.sha256(admitted).hexdigest(),
            byte_length=len(admitted),
        ),
        max_nodes=8,
        max_samples=8,
        max_rows=8,
    )
    original = open_verified_worker_input
    opens = 0

    @contextmanager
    def rewrite_after_first_pass(source: WorkerInputFile) -> Any:
        nonlocal opens
        opens += 1
        with original(source) as stream:
            yield stream
        if opens == 1:
            path.write_bytes(revised)

    monkeypatch.setattr(
        "flameox.workers.v8_profiles.open_verified_worker_input",
        rewrite_after_first_pass,
    )
    parse = _parse_cpu if profile_kind == "cpu" else _parse_heap
    with pytest.raises(DomainError) as failure:
        parse(request)
    assert failure.value.code == ErrorCode.MISSING_OR_CHANGED_INPUT
    assert failure.value.message == "The worker input changed after admission."
    assert opens >= 2
