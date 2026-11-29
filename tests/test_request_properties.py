from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import anyio
import pytest
from hypothesis import example, given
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


@given(
    ceiling=st.integers(1, 100),
    requested=st.integers(1, 100),
    spelling=st.sampled_from(("page_size", "limits", "both", "neither")),
)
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


@given(
    first=st.integers(0, 59),
    second=st.integers(0, 59),
    reverse=st.booleans(),
)
@example(first=0, second=0, reverse=True)
@example(first=55, second=5, reverse=False)
def test_query_creation_bounds_follow_elapsed_time_across_a_clock_fold(
    first: int, second: int, reverse: bool
) -> None:
    zone = ZoneInfo("America/New_York")
    early = datetime(2025, 11, 2, 1, first, tzinfo=zone, fold=0)
    late = datetime(2025, 11, 2, 1, second, tzinfo=zone, fold=1)
    after, before = (late, early) if reverse else (early, late)
    with TemporaryDirectory() as directory:
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            if reverse:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.query_evidence(created_after=after, created_before=before)
                assert failure.value.code == "INVALID_INPUT"
                with pytest.raises(ValidationError):
                    QueryArguments(created_after=after, created_before=before)
            else:
                assert (
                    QueryArguments(created_after=after, created_before=before).created_before
                    == before
                )
                local = runtime.query_evidence(created_after=after, created_before=before)
                assert local == runtime.query_evidence(
                    created_after=after.astimezone(UTC), created_before=before.astimezone(UTC)
                )
        finally:
            runtime.close()
