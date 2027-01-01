from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Any, cast

import anyio
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from mcp import StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from pydantic import ValidationError

from flameox.providers.paired_metrics import _median_interval
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PairedMetricArguments, PathSource, RuntimeFailure

_OPERATION = "compare_paired_metrics"
_ARGUMENTS = {
    "metric": "latency",
    "unit": "ns",
    "direction": "lower",
    "work_counters": ["completed"],
    "block_ids": ["a", "b", "c"],
}


def _series(block: str, variant: str, samples: list[int]) -> dict[str, Any]:
    return {
        "name": "latency",
        "unit": "ns",
        "block_id": block,
        "variant_id": variant,
        "dimensions": {"completed": str(len(samples)), "model": "example"},
        "measurement_clock": "host_monotonic",
        "synchronization": "not_required",
        "warmups": [1000 if variant == "new" else 1],
        "samples": samples,
    }


def _sources(root: Path) -> list[PathSource]:
    sources = []
    for variant in ("base", "new"):
        document: dict[str, Any] = {
            "schema_version": "flameox.benchmark-samples.v1",
            "producer": "demo",
            "producer_version": "1",
            "benchmarks": [
                _series("a", variant, [9 if variant == "new" else 10] * 100),
                _series("b", variant, [20 if variant == "new" else 10]),
                _series("c", variant, [20 if variant == "new" else 10]),
            ],
        }
        if variant == "new":
            document["benchmarks"].reverse()
        path = root / f"{variant}.samples.json"
        path.write_text(json.dumps(document))
        sources.append(PathSource(path=str(path), format="samples"))
    return sources


@pytest.mark.process
def test_inner_samples_never_outvote_blocks(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(_OPERATION, sources, _ARGUMENTS)
    finally:
        runtime.close()
    summary = result["blocks"][0]["values"]
    assert summary["median_improvement"] == -10
    assert summary["paired_blocks"] == 3
    assert summary["distinct_work_profiles"] == 2
    assert summary["aggregate_exclusions"] == []
    assert any("Declared work varies" in note for note in result["limitations"])
    assert summary["interval"] is None
    assert [row["improvement"] for row in result["blocks"][1]["rows"]] == [1, -10, -10]


@given(st.integers(1, 1000))
def test_exact_sign_interval_has_tight_conservative_coverage(size: int) -> None:
    interval = _median_interval([Fraction(i) for i in range(size)])
    if size < 6:
        assert interval is None
        return
    assert interval is not None
    index = interval["low"]
    assert interval["high"] == size - 1 - index
    tail = sum(math.comb(size, i) for i in range(index + 1))
    assert 40 * tail <= 2**size < 40 * (tail + math.comb(size, index + 1))


@pytest.mark.process
@settings(max_examples=8, deadline=None)
@given(
    blocks=st.lists(
        st.tuples(st.integers(1, 10), st.integers(-1000, 1000)), min_size=6, max_size=25
    ),
    higher=st.booleans(),
)
def test_exact_effect_is_independent_of_multiplicity_and_order(
    blocks: list[tuple[int, int]], higher: bool
) -> None:
    with TemporaryDirectory() as directory:
        sources = _sources(Path(directory))
        for index, source in enumerate(sources):
            path = Path(source.path)
            document = json.loads(path.read_text())
            rows = [
                _series(str(i), f"v{index}", [2**60 + delta * index] * repeats)
                for i, (repeats, delta) in enumerate(blocks)
            ]
            document["benchmarks"] = rows if index == 0 else rows[::-1]
            path.write_text(json.dumps(document))
        arguments = dict(
            _ARGUMENTS,
            block_ids=[str(i) for i in range(len(blocks))],
            direction="higher" if higher else "lower",
        )
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            result = runtime.analyze(_OPERATION, sources, arguments)
        finally:
            runtime.close()
    effects = [delta if higher else -delta for _, delta in blocks]
    summary = result["blocks"][0]["values"]
    assert summary["median_improvement"] == median(effects)
    assert summary["interval"]["low"] <= median(effects) <= summary["interval"]["high"]
    assert [row["improvement"] for row in result["blocks"][1]["rows"]] == effects


@pytest.mark.process
def test_missing_and_mismatched_work_suppress_even_a_partial_estimate(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    candidate = Path(sources[1].path)
    document = json.loads(candidate.read_text())
    c, b, a = document["benchmarks"]
    c["dimensions"]["completed"] = "0"
    del b["dimensions"]["completed"]
    document["benchmarks"].remove(a)
    candidate.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(_OPERATION, sources, dict(_ARGUMENTS, block_ids=list("abcd")))
    finally:
        runtime.close()
    assert not result["coverage"]["complete"]
    assert result["blocks"][0]["values"]["median_improvement"] is None
    assert result["blocks"][0]["values"]["excluded_blocks"] == 4
    assert [row["exclusions"] for row in result["blocks"][1]["rows"]] == [
        ["missing_candidate"],
        ["candidate.missing_work.completed"],
        ["candidate.empty_work", "mismatched_work.completed"],
        ["missing_baseline", "missing_candidate"],
    ]


@pytest.mark.process
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"phase": "startup"}, "incompatible_identity"),
        ({"loop_count": 2}, "incompatible_identity"),
        ({"samples": [5, 0]}, "candidate.nonpositive_measurement"),
        ({"warmups": []}, "mismatched_warmup_count"),
        ({"synchronization": "unknown"}, "candidate.unverified_timing"),
        ({"dimensions": {"completed": "1.0"}}, "candidate.invalid_work.completed"),
    ],
)
def test_a_single_exclusion_withholds_the_overall_effect(
    tmp_path: Path, change: dict[str, Any], reason: str
) -> None:
    sources = _sources(tmp_path)
    path = Path(sources[1].path)
    document = json.loads(path.read_text())
    for series in document["benchmarks"]:
        if series["block_id"] == "c" or "synchronization" in change:
            series.update(change)
    path.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(_OPERATION, sources, _ARGUMENTS)
    finally:
        runtime.close()
    assert result["blocks"][0]["values"]["median_improvement"] is None
    assert reason in result["blocks"][1]["rows"][-1]["exclusions"]


@pytest.mark.process
@pytest.mark.parametrize("block_id", ["a", "unplanned", None])
def test_ambiguous_or_unplanned_series_fail(tmp_path: Path, block_id: str | None) -> None:
    sources = _sources(tmp_path)
    path = Path(sources[1].path)
    document = json.loads(path.read_text())
    document["benchmarks"][0]["block_id"] = block_id
    path.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(_OPERATION, sources, _ARGUMENTS)
        assert failure.value.code == "INVALID_INPUT"
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.e2e
def test_cli_and_stdio_replay_the_complete_pair_population(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    env = {**os.environ, "FLAMEOX_DATA_DIR": str(tmp_path / "store")}
    executable = str(Path(sys.executable).with_name("flameox"))
    argv = ["analyze", _OPERATION, *(source.path for source in sources), "--format", "samples"]

    def cli(*args: str) -> dict[str, Any]:
        output = subprocess.check_output([executable, *args], env=env, timeout=30)
        return cast(dict[str, Any], json.loads(output))

    first = cli(*argv, "--arguments", json.dumps(_ARGUMENTS), "--limits", '{"max_rows":2}')
    expected = cli(*first["next_page"]["argv"])
    assert expected["blocks"][1]["rows"][0]["block_id"] == "c"
    invalid = subprocess.run(
        [executable, *argv, "--arguments", json.dumps(dict(_ARGUMENTS, block_ids=["a", "a"]))],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert invalid.returncode == 1
    assert json.loads(invalid.stderr)["code"] == "INVALID_INPUT"

    async def exercise() -> None:
        parameters = StdioServerParameters(command=executable, args=["mcp", "serve"], env=env)
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()

            async def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                result = await session.call_tool(name, arguments)
                await session.validate_tool_result(name, result)
                assert result.structured_content is not None
                return cast(dict[str, Any], result.structured_content)

            arguments = dict(_ARGUMENTS, sources=[s.model_dump() for s in sources], page_size=2)
            failure = await call(_OPERATION, dict(arguments, block_ids=["a"]))
            assert failure["code"] == "INVALID_INPUT"
            page = await call(_OPERATION, arguments)
            assert page["blocks"] == first["blocks"]
            saved = await call("preserve_evidence", {"analysis_id": page["analysis_id"]})
            for source in sources:
                Path(source.path).unlink()
            handoff = saved["next_page"]
            replayed = await call(handoff["tool"], handoff["arguments"])
            assert replayed["blocks"] == expected["blocks"]

    anyio.run(exercise)


@pytest.mark.parametrize(
    "counters", [[], ["completed"] * 2, ["device.index"], ["measurement_clock"]]
)
def test_work_must_be_unique_user_dimensions(counters: list[str]) -> None:
    arguments = dict(_ARGUMENTS, work_counters=counters)
    assert not Draft202012Validator(PairedMetricArguments.model_json_schema()).is_valid(arguments)
    with pytest.raises(ValidationError):
        PairedMetricArguments.model_validate(arguments)


@pytest.mark.process
def test_ratio_means_are_differenced_before_projection(tmp_path: Path) -> None:
    sources = _sources(tmp_path)
    for i, source in enumerate(sources):
        path = Path(source.path)
        document = json.loads(path.read_text())
        for row in document["benchmarks"]:
            row["unit"] = "ratio"
            row["samples"] = [2**60, i + 0.5]
        path.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(_OPERATION, sources, dict(_ARGUMENTS, unit="ratio"))
    finally:
        runtime.close()
    assert result["blocks"][0]["values"]["median_improvement"] == -0.5


@pytest.mark.process
@pytest.mark.parametrize("mixed", [False, True])
def test_local_pairs_do_not_depend_on_the_first_planned_block(tmp_path: Path, mixed: bool) -> None:
    sources = _sources(tmp_path)
    for source in sources if mixed else sources[:1]:
        path = Path(source.path)
        document = json.loads(path.read_text())
        row = next(row for row in document["benchmarks"] if row["block_id"] == "a")
        if mixed:
            row["dimensions"]["model"] = "another"
        else:
            row["phase"] = "warmup"
        path.write_text(json.dumps(document))

    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        results = [
            runtime.analyze(_OPERATION, sources, dict(_ARGUMENTS, block_ids=list(plan)))
            for plan in ("abc", "bca", "cab")
        ]
    finally:
        runtime.close()
    counts = [result["blocks"][0]["values"]["paired_blocks"] for result in results]
    assert counts == [3 if mixed else 2] * 3
    for result in results:
        summary = result["blocks"][0]["values"]
        rows = {row["block_id"]: row for row in result["blocks"][1]["rows"]}
        assert rows["b"]["exclusions"] == rows["c"]["exclusions"] == []
        assert summary["median_improvement"] is None
        assert summary["interval"] is None
        assert not result["coverage"]["complete"]
        if mixed:
            assert rows["a"]["exclusions"] == []
            assert summary["aggregate_exclusions"] == ["incompatible_block_identities"]
        else:
            assert "baseline.unmeasured_phase" in rows["a"]["exclusions"]
            assert summary["aggregate_exclusions"] == ["excluded_blocks"]
