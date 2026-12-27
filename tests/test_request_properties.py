from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import anyio
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from flameox.mcp.request_contracts import QueryArguments, analysis_arguments
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    OPERATION_BY_NAME,
    CaptureTarget,
    PathSource,
    RequestLimits,
    RuntimeFailure,
    WindowArguments,
)
from flameox.validation import validation_failure


@pytest.mark.parametrize(
    ("operation", "single_formats", "multiple_format"),
    [
        ("rank_cpu_hotspots", ("pstats", "py-spy", "perf", "perf-data"), "cpuprofile"),
        ("rank_allocation_hotspots", ("memray",), "heapprofile"),
    ],
)
def test_profile_schema_reserves_multiple_sources_for_compatible_formats(
    operation: str, single_formats: tuple[str, ...], multiple_format: str
) -> None:
    schema = analysis_arguments(OPERATION_BY_NAME[operation]).model_json_schema()
    validator = Draft202012Validator(schema)
    single_only = [{"path": "/input", "format": name} for name in single_formats]
    candidates = (
        *single_only,
        {"path": "/input", "format": multiple_format},
        {"path": "/input", "format": None},
        {"path": "/input"},
        {"evidence_id": "0" * 64},
    )
    for count in (1, 2, 3):
        for sources in product(candidates, repeat=count):
            expected = count == 1 or all(source not in single_only for source in sources)
            assert validator.is_valid({"sources": list(sources)}) == expected, sources


@pytest.mark.parametrize("entry", ["analysis", "captured_analysis", "collector"])
@given(value=st.one_of(st.just(True), st.integers(min_value=1, max_value=10).map(str)))
def test_runtime_rejects_coercible_nonintegers_in_raw_options(
    entry: str, value: bool | str
) -> None:
    field = "rate" if entry == "collector" else "text_fragment_chars"
    options = {field: value}
    runtime = AnalysisRuntime()
    try:
        with pytest.raises(ValidationError) as failure:
            if entry == "analysis":
                runtime.analyze(
                    "preview_artifact", [PathSource(path=__file__, format="text")], options
                )
            else:
                target = CaptureTarget(
                    provider_id="py-spy" if entry == "collector" else "direct",
                    argv=[sys.executable, "-c", "pass"],
                    cwd=str(runtime.scratch),
                    capture_arguments=options if entry == "collector" else {},
                    analysis_arguments=options if entry == "captured_analysis" else {},
                )
                operation = "rank_cpu_hotspots" if entry == "collector" else "preview_artifact"
                anyio.run(runtime.capture_and_analyze, target, operation)
        assert failure.value.errors()[0]["loc"] == (field,)
    finally:
        runtime.close()


@given(start=st.integers(0, 2**63 - 2), width=st.integers(1, 10000))
def test_trace_window_round_trips_exact_epoch_bounds(start: int, width: int) -> None:
    end = min(2**63 - 1, start + width)
    wire = {"start_ns": str(start), "end_ns": str(end)}
    assert Draft202012Validator(WindowArguments.model_json_schema()).is_valid(wire)
    result = WindowArguments.model_validate(wire)
    assert (result.start_ns, result.end_ns) == (start, end)
    assert json.loads(result.model_dump_json()) == {
        key: str(bound) if bound >= 2**53 else bound
        for key, bound in (("start_ns", start), ("end_ns", end))
    }
    with pytest.raises(ValidationError):
        WindowArguments.model_validate({"start_ns": str(end), "end_ns": str(start)})


@pytest.mark.parametrize("spelling", ["page_size", "limits", "both", "neither"])
@pytest.mark.parametrize(("ceiling", "requested"), [(100, 1), (2, 2), (1, 2)])
def test_page_alias_and_omitted_limits_obey_server_ceiling(
    ceiling: int, requested: int, spelling: str
) -> None:
    startup = RequestLimits(max_rows=ceiling, max_input_files=17, max_output_bytes=8192)
    model = analysis_arguments(OPERATION_BY_NAME["preview_artifact"])
    values = {
        "sources": [{"path": "/input.json"}],
        **({"limits": {"max_rows": requested}} if spelling in {"limits", "both"} else {}),
        **({"page_size": requested} if spelling in {"page_size", "both"} else {}),
    }
    assert Draft202012Validator(model.model_json_schema()).is_valid(values)
    request = model.model_validate(values).request_limits()
    if spelling != "neither" and requested > ceiling:
        with pytest.raises(RuntimeFailure) as failure:
            request.lowered_against(startup)
        assert failure.value.code == "LIMIT_EXCEEDED"
        assert failure.value.details["safe_retry"] == {"max_rows": ceiling}
    else:
        effective = request.lowered_against(startup)
        assert effective.model_dump() == startup.model_dump() | {
            "max_rows": ceiling if spelling == "neither" else requested
        }


@pytest.mark.parametrize(
    ("name", "provider", "fields", "length", "count"),
    [
        ("inspect_performance_candidates", None, ("include_paths", "exclude_paths"), 256, 128),
        ("capture_and_summarize_coverage", "coverage", ("source", "include", "omit"), 256, 64),
        ("capture_and_inspect_gpu_kernel_metrics", "nsight-compute", ("section",), 200, 32),
    ],
)
def test_selector_bounds_agree_at_the_first_and_last_item(
    name: str, provider: str | None, fields: tuple[str, ...], length: int, count: int
) -> None:
    from flameox.mcp.tool_registry import tool_contracts

    tool = next(tool for tool in tool_contracts() if tool.name == name)
    example = tool.input_schema["examples"][0]
    cases = [([], True), (["x"] * (count + 1), False)]
    for prefix in ([], ["x"] * (count - 1)):
        cases.extend(
            [
                ([*prefix, ""], False),
                ([*prefix, "🙂" * length], True),
                ([*prefix, "a" * (length + 1)], False),
                ([*prefix, "a\x00b"], False),
            ]
        )
    for field, (values, expected) in product(fields, cases):
        options: dict[str, object] = {field: values}
        if provider:
            options = {"provider": {"kind": provider, **options}}
        request = {**example, **options}
        assert tool.input_validator.is_valid(request) == expected, (field, values)
        if expected:
            tool.input_model.model_validate(request)
        else:
            with pytest.raises(ValidationError):
                tool.input_model.model_validate(request)


def test_applying_reported_ceilings_recovers_every_requested_limit() -> None:
    units = dict(
        max_rows=1,
        max_input_bytes=1024,
        max_input_files=1,
        timeout_seconds=0.5,
        max_output_bytes=1024,
        max_memory_bytes=16 * 1024**2,
        max_provenance_bytes=4096,
    )
    ceiling = RequestLimits.model_validate({name: 2 * value for name, value in units.items()})
    assert set(units) == set(RequestLimits.model_fields)
    # Each field is omitted, lower, equal, or excessive. Visit every joint state.
    for state in product((0, 1, 2, 3), repeat=len(units)):
        scales = dict(zip(units, state, strict=True))
        overrides = {name: units[name] * scale for name, scale in scales.items() if scale}
        excessive = {name: getattr(ceiling, name) for name, scale in scales.items() if scale > 2}
        if excessive:
            with pytest.raises(RuntimeFailure) as error:
                RequestLimits.model_validate(overrides).lowered_against(ceiling)
            assert error.value.details["safe_retry"] == excessive
            overrides.update(error.value.details["safe_retry"])
        effective = RequestLimits.model_validate(overrides).lowered_against(ceiling)
        assert effective.model_dump() == {
            name: unit * min(2, scales[name] or 2) for name, unit in units.items()
        }


@given(
    bound=st.sampled_from(("created_before", "created_after")), epoch=st.integers(-(2**32), 2**32)
)
def test_query_date_filters_reject_epoch_strings(bound: str, epoch: int) -> None:
    values = {bound: str(epoch)}
    assert not Draft202012Validator(QueryArguments.model_json_schema()).is_valid(values)
    with pytest.raises(ValidationError):
        QueryArguments.model_validate(values)


@pytest.mark.parametrize(("first", "second"), [(0, 0), (55, 5), (0, 59)])
@pytest.mark.parametrize("reverse", [False, True])
def test_query_creation_bounds_follow_elapsed_time_across_a_clock_fold(
    tmp_path: Path, first: int, second: int, reverse: bool
) -> None:
    zone = ZoneInfo("America/New_York")
    early = datetime(2025, 11, 2, 1, first, tzinfo=zone, fold=0)
    late = datetime(2025, 11, 2, 1, second, tzinfo=zone, fold=1)
    after, before = (late, early) if reverse else (early, late)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if reverse:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.query_evidence(created_after=after, created_before=before)
            assert failure.value.code == "INVALID_INPUT"
            with pytest.raises(ValidationError):
                QueryArguments(created_after=after, created_before=before)
        else:
            assert (
                QueryArguments(created_after=after, created_before=before).created_before == before
            )
            local = runtime.query_evidence(created_after=after, created_before=before)
            assert local == runtime.query_evidence(
                created_after=after.astimezone(UTC), created_before=before.astimezone(UTC)
            )
    finally:
        runtime.close()


def test_each_operation_advertises_exact_source_bounds_and_formats() -> None:
    """Exercise every advertised example at both cardinality boundaries."""
    for operation in OPERATION_BY_NAME.values():
        model = analysis_arguments(operation)
        schema = model.model_json_schema()
        validator = Draft202012Validator(schema)
        example = schema["examples"][0]
        model.model_validate(example)
        source = example["sources"][0]
        minimum, maximum = operation.minimum_sources, operation.maximum_sources
        for index in {0, minimum - 1}:
            sources = [source] * minimum
            sources[index] = {"kind": "?S?"}
            with pytest.raises(ValidationError) as rejected:
                model.model_validate({**example, "sources": sources})
            failure = validation_failure(rejected.value)
            assert failure["field_path"] == ["sources", index, "kind"]
            assert set(failure["accepted_values"]) == {"path", "evidence"}
            assert "?S?" not in json.dumps(failure)
        for count in {minimum - 1, minimum, maximum, maximum + 1}:
            fmt = operation.multiple_source_format or source["format"]
            request = {**example, "sources": [{**source, "format": fmt}] * count}
            expected = minimum <= count <= maximum
            assert validator.is_valid(request) == expected, (operation.name, count)
            if expected:
                model.model_validate(request)
            else:
                with pytest.raises(ValidationError):
                    model.model_validate(request)
        for fmt in (*operation.formats, "not-a-native-format"):
            request = {**example, "sources": [{**source, "format": fmt}] * minimum}
            assert validator.is_valid(request) == (fmt in operation.formats), (operation.name, fmt)
            if fmt in operation.formats:
                model.model_validate(request)
            else:
                with pytest.raises(ValidationError):
                    model.model_validate(request)
        for key in ("options", "request"):
            extra = {key: example}
            assert not validator.is_valid(example | extra)
            with pytest.raises(ValidationError):
                model.model_validate(example | extra)


@given(
    seed=st.one_of(
        st.integers(-(2**64), 2**64), st.sampled_from([-(2**53), 1 - 2**53, 0, 2**53 - 1, 2**53])
    ),
    tail=st.lists(st.text(alphabet="abc\n λ", max_size=6), max_size=5),
)
def test_experiment_seed_and_argv_round_trip_through_provenance(seed: int, tail: list[str]) -> None:
    from flameox.canonical import canonical_bytes
    from flameox.runtime_contracts import ExperimentDesign

    argv = ["python", "", *tail]
    payload = {
        "cases": [{"name": "a"}, {"name": "b", "argv": argv}],
        "blocks": 1,
        "seed": seed,
        "metric": "wall_time_ns",
        "estimand": "mean_difference",
        "practical_threshold": 0,
        "semantic_oracle": argv,
    }
    schema = Draft202012Validator(ExperimentDesign.model_json_schema())
    valid = abs(seed) < 2**53
    assert schema.is_valid(payload) == valid
    if valid:
        design = ExperimentDesign.model_validate(payload, strict=True)
        saved = json.loads(canonical_bytes(design.model_dump(mode="json")))
        assert saved["seed"] == seed
        assert saved["cases"][1]["argv"] == saved["semantic_oracle"] == argv
        # The case argv and oracle must fail independently (#359).
        for invalid in ([], ["", *tail], {"strength": "execution_check"}):
            broken = {**payload, "semantic_oracle": invalid}
            assert not schema.is_valid(broken)
            with pytest.raises(ValidationError):
                ExperimentDesign.model_validate(broken, strict=True)
        argv[0] = ""
        assert not schema.is_valid(payload)
    with pytest.raises(ValidationError):
        ExperimentDesign.model_validate(payload, strict=True)


def test_capture_examples_accept_exactly_compatible_collectors() -> None:
    from flameox.mcp.request_contracts import PREPARABLE_PROVIDER_IDS
    from flameox.mcp.tool_registry import tool_contracts
    from flameox.runtime_contracts import CAPTURE_PROVIDER_CONTRACTS, OPERATION_BY_CAPTURE_TOOL

    for tool in tool_contracts():
        if tool.name == "prepare_providers":
            for provider_id in (*PREPARABLE_PROVIDER_IDS, "unknown"):
                args = {"provider_ids": [provider_id]}
                assert tool.input_validator.is_valid(args) == (
                    provider_id in PREPARABLE_PROVIDER_IDS
                )
            continue
        if tool.name not in OPERATION_BY_CAPTURE_TOOL:
            continue
        spec = OPERATION_BY_CAPTURE_TOOL[tool.name]
        assert tool.annotations.open_world_hint and not tool.annotations.read_only_hint
        example = tool.input_schema["examples"][0]
        assert ("experiment" in tool.input_schema["properties"]) == spec.supports_experiments
        accepted = tool.input_schema["properties"]["provider"]["discriminator"]["mapping"]
        for name in (*CAPTURE_PROVIDER_CONTRACTS, "?C?", None):
            provider = {"kind": name} if name else {}
            request = {**example, "provider": provider}
            expected = (
                name is not None
                and name in CAPTURE_PROVIDER_CONTRACTS
                and any(
                    a.format in spec.formats for a in CAPTURE_PROVIDER_CONTRACTS[name].artifacts
                )
            )
            assert tool.input_validator.is_valid(request) == expected, (tool.name, name)
            if expected:
                tool.input_model.model_validate(request)
            else:
                with pytest.raises(ValidationError) as rejected:
                    tool.input_model.model_validate(request)
                failure = validation_failure(rejected.value)
                assert failure["field_path"] == ["provider", "kind"]
                if name is not None:
                    assert set(failure["accepted_values"]) == set(accepted)
                assert "?C?" not in json.dumps(failure)
