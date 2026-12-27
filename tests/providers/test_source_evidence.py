from __future__ import annotations

import errno
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RequestLimits, RuntimeFailure


@pytest.mark.parametrize("path_kind", ["outside", "cycle", "dangling"])
@pytest.mark.parametrize("fallback", [False, True])
def test_sarif_export_uses_explicit_source_root_and_preserves_containment(
    tmp_path: Path, path_kind: str, fallback: bool
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    bad_path = tmp_path / "outside.py"
    if path_kind == "cycle":
        bad_path = root / "cycle.py"
        bad_path.symlink_to(bad_path.name)
    elif path_kind == "dangling":
        bad_path = root / "dangling.py"
        bad_path.symlink_to(tmp_path / "absent" / "outside.py")
    missing = root / "src" / "work.py"
    report = tmp_path / "export.sarif"
    report.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    {
                        "tool": {"driver": {"name": "ruff", "version": "0.16.0"}},
                        "results": [
                            {
                                "ruleId": "PERF401",
                                "message": {"text": "Use a list comprehension"},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": path.as_uri()},
                                            "region": {"startLine": 3},
                                        }
                                    }
                                ],
                            }
                            for path in (missing, bad_path)
                        ],
                    }
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        with pytest.MonkeyPatch.context() as patch:
            if fallback:
                patch.setattr("flameox.paths._ALLOW_MISSING", None)
            result = runtime.analyze(
                "inspect_performance_candidates",
                [PathSource(path=str(report), format="sarif")],
                {"source_root": str(root)},
            )
            if path_kind == "cycle":
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(
                        "inspect_performance_candidates",
                        [PathSource(path=str(report))],
                        {"source_root": str(bad_path)},
                    )
                assert failure.value.code == "INVALID_INPUT"
    finally:
        runtime.close()
    metrics = result["blocks"][0]["values"]
    assert metrics["normalized_count"] == 1
    assert metrics["invalid_count"] == 1
    assert result["blocks"][1]["rows"][0]["relative_path"] == missing.relative_to(root).as_posix()
    assert not missing.exists()


@pytest.mark.parametrize("reserved", ["%", "?", "#", "%23", "%3F"])
@pytest.mark.parametrize("broken_escape", ["%", "%a", "%0g", "%Z0", "%zz"])
def test_sarif_decodes_escaped_path_delimiters_once_in_relative_and_file_uris(
    tmp_path: Path, reserved: str, broken_escape: str
) -> None:
    filename = f"src{reserved}.py"
    root = tmp_path.resolve()
    artifact = root / "native.sarif"
    encoded = quote(filename)
    tails = [encoded, "src" + broken_escape, encoded + "?", encoded + "#"]
    uris = [prefix + tail for prefix in ("", root.as_uri() + "/") for tail in tails]
    run = {
        "tool": {"driver": {"name": "scanner"}},
        "results": [
            {
                "message": {"text": uri},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
            }
            for uri in uris
        ],
    }
    artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
    runtime = AnalysisRuntime(evidence_directory=root / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
        )
    finally:
        runtime.close()
    assert result["blocks"][0]["values"]["invalid_count"] == 6
    assert [(row["result_index"], row["relative_path"]) for row in result["blocks"][1]["rows"]] == [
        (0, filename),
        (4, filename),
    ]


@pytest.mark.skipif(os.name == "nt", reason="Uses native source names containing ASCII controls")
@pytest.mark.parametrize("control", ["\t", "\r", "\n"])
def test_sarif_uri_controls_require_percent_encoding(tmp_path: Path, control: str) -> None:
    root = tmp_path.resolve()
    artifact = root / "native.sarif"
    filename = f"src{control}work.py"
    prefix = root.as_uri() + "/"
    uris = [prefix + quote(filename), prefix + filename, " " + prefix + quote(filename)]
    run = {
        "tool": {"driver": {"name": "scanner"}},
        "results": [
            {
                "message": {"text": "candidate"},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
            }
            for uri in uris
        ],
    }
    artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
    runtime = AnalysisRuntime(evidence_directory=root / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
        )
    finally:
        runtime.close()
    values = result["blocks"][0]["values"]
    assert (values["normalized_count"], values["invalid_count"]) == (1, 2)
    assert [row["relative_path"] for row in result["blocks"][1]["rows"]] == [filename]


@given(first=st.sampled_from([None, False, 7, "bad", [], {}, {"physicalLocation": {}}]))
@example(first=[])
@example(first={})
def test_sarif_never_promotes_a_later_location_over_a_malformed_first(first: object) -> None:
    location = {"physicalLocation": {"artifactLocation": {"uri": "work.py"}}}
    run = {
        "tool": {"driver": {"name": "scanner"}},
        "results": [
            {"message": {"text": "invalid first"}, "locations": [first, location]},
            {
                "message": {"text": "valid first"},
                "locations": [
                    location,
                    first,
                    {"physicalLocation": {"artifactLocation": {"uri": "secondary.py"}}},
                ],
            },
        ],
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "native.sarif"
        artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
            )
        finally:
            runtime.close()
    values = result["blocks"][0]["values"]
    assert (values["normalized_count"], values["invalid_count"]) == (1, 1)
    (candidate,) = result["blocks"][1]["rows"]
    assert (candidate["result_index"], candidate["relative_path"]) == (1, "work.py")


@pytest.mark.parametrize("native_value", ["native_excerpt_marker", "1e9999999999999999999"])
def test_sarif_partial_diagnostics_keep_rows_without_backend_excerpts(
    tmp_path: Path, native_value: str
) -> None:
    artifact = tmp_path / "native.sarif"
    finding = {
        "message": {"text": "candidate"},
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "work.py"}}}],
    }
    prefix = json.dumps(
        {"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "scan"}}, "results": [finding]}]}
    )
    artifact.write_text(prefix[:-1] + ',"properties":{"nativeOnly":' + native_value + "}}")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
        )
    finally:
        runtime.close()
    assert result["coverage"]["complete"] is False
    assert [row["relative_path"] for row in result["blocks"][1]["rows"]] == ["work.py"]
    assert "parsing stopped" in " ".join(result["limitations"])
    assert native_value not in json.dumps(result)


@pytest.mark.golden
def test_sarif_candidates_are_scoped_to_project_paths(tmp_path: Path) -> None:
    artifact = tmp_path / "report.sarif"
    artifact.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    {
                        "tool": {"driver": {"name": "scanner", "version": "1.2.3"}},
                        "results": [
                            {
                                "ruleId": "slow-loop",
                                "level": "warning",
                                "message": {"text": "Loop is a performance candidate"},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": "src/slow.py"},
                                            "region": {"startLine": 7},
                                        }
                                    }
                                ],
                            },
                            {
                                "ruleId": "ignored",
                                "message": {"text": "Excluded candidate"},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": "tests/test_slow.py"},
                                            "region": {"startLine": 3},
                                        }
                                    }
                                ],
                            },
                            {
                                "ruleId": "invalid-confidence",
                                "message": {"text": "Invalid native confidence"},
                                "properties": {"confidence": 10**400},
                                "locations": [
                                    {"physicalLocation": {"artifactLocation": {"uri": "src/a.py"}}}
                                ],
                            },
                        ],
                    }
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates",
            [PathSource(path=str(artifact))],
            {"include_paths": ["src/*"]},
        )
    finally:
        runtime.close()

    assert result["provider"] == {"id": "sarif", "version": "2.1.0"}
    assert result["blocks"][0]["values"]["result_count"] == 3
    assert result["blocks"][0]["values"]["invalid_count"] == 1
    assert result["blocks"][0]["values"]["excluded_count"] == 1
    assert result["blocks"][1]["rows"][0]["relative_path"] == "src/slow.py"
    assert not (tmp_path / ".flameox").exists()


@pytest.mark.golden
@pytest.mark.parametrize("stop", ["after_run", "during_result", "before_driver"])
def test_truncated_sarif_never_reports_complete_coverage(tmp_path: Path, stop: str) -> None:
    artifact = tmp_path / "truncated.sarif"
    finding = {
        "message": {"text": "candidate"},
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "src/slow.py"}}}],
    }
    findings = [finding] if stop == "after_run" else [finding, {"message": "unfinished"}]
    driver = {"driver": {"name": "scanner"}}
    run = (
        {"results": findings, "tool": driver}
        if stop == "before_driver"
        else {"tool": driver, "results": findings}
    )
    payload = json.dumps({"version": "2.1.0", "runs": [run]})
    artifact.write_text(payload[:-1] if stop == "after_run" else payload.split('"unfinished"')[0])
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates",
            [PathSource(path=str(artifact), format="sarif")],
            {},
        )
    finally:
        runtime.close()

    metrics = result["blocks"][0]["values"]
    assert metrics["result_count"] == (1 if stop == "after_run" else 2)
    assert (
        metrics["normalized_count"]
        == len(result["blocks"][1]["rows"])
        == int(stop != "before_driver")
    )
    assert metrics["invalid_count"] == metrics["result_count"] - metrics["normalized_count"]
    assert result["coverage"]["complete"] is False
    assert any("stopped before the document ended" in item for item in result["limitations"])


def test_sarif_keeps_literal_keys_distinct_from_candidate_locations(tmp_path: Path) -> None:
    candidate = {
        "message": {"text": "native candidate"},
        "partialFingerprints": {"hash.v1": "native-hash"},
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "code.py"}}}],
    }
    run = {
        "tool": {"driver": {"name": "scanner"}},
        "results": [candidate],
        "results.item": {**candidate, "message": {"text": "forged candidate"}},
    }
    artifact = tmp_path / "native.sarif"
    artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates",
            [PathSource(path=str(artifact))],
            {"source_root": str(tmp_path)},
        )
        assert result["blocks"][0]["values"]["result_count"] == 1
        row = result["blocks"][1]["rows"][0]
        assert row["message"] == "native candidate"
        assert row["provider_fingerprint"] == "native-hash"
    finally:
        runtime.close()


@pytest.mark.parametrize("runs", [None, {}, [42], [{"results": {}}], [{"results": [42]}], []])
def test_sarif_malformed_collections_never_claim_complete_empty_evidence(
    tmp_path: Path, runs: object
) -> None:
    artifact = tmp_path / "native.sarif"
    document: dict[str, object] = {"version": "2.1.0"}
    if runs is not None:
        document["runs"] = runs
    artifact.write_text(json.dumps(document))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates",
            [PathSource(path=str(artifact))],
            {"source_root": str(tmp_path)},
        )
        assert result["coverage"]["complete"] is (runs == [])
        if runs != []:
            assert result["limitations"]
    finally:
        runtime.close()


@pytest.mark.parametrize("change", ["unchanged", "renamed", "excluded"])
@pytest.mark.parametrize("lifetime", ["same-session", "restarted"])
def test_sarif_preserved_next_page_retains_the_original_implicit_source_root(
    tmp_path: Path, change: str, lifetime: str
) -> None:
    (tmp_path / "src").mkdir()
    alias = tmp_path / "generated"
    alias.symlink_to(tmp_path / "src", target_is_directory=True)
    artifact = tmp_path / "native.sarif"
    artifact.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    {
                        "tool": {"driver": {"name": "scanner"}},
                        "results": [
                            {
                                "message": {"text": name},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": (tmp_path / name).as_uri()}
                                        }
                                    }
                                ],
                            }
                            for name in (
                                "generated/first.py",
                                "src/second.py",
                                "src/third.py",
                            )
                        ],
                    }
                ],
            }
        )
    )
    with ExitStack() as runtimes:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        runtimes.callback(runtime.close)
        first = runtime.analyze(
            "inspect_performance_candidates",
            [PathSource(path=str(artifact))],
            {"include_paths": ["src/*"]},
            limits=RequestLimits(max_rows=1),
        )
        runtime.preserve_evidence(first["analysis_id"])
        handoff = runtime.next_analysis_request(first)
        assert handoff is not None
        assert handoff["options"]["source_root"] == str(tmp_path.resolve())
        artifact.unlink()
        sources = [EvidenceSource.model_validate(item) for item in handoff["sources"]]
        limits = RequestLimits.model_validate(handoff["limits"])

        def resume(active: AnalysisRuntime, token: str | None) -> dict[str, Any]:
            return active.analyze(
                handoff["operation"],
                sources,
                handoff["options"],
                limits=limits,
                continuation=token,
            )

        token = handoff["continuation"]
        if lifetime == "same-session":
            warmed = resume(runtime, token)
            assert warmed["blocks"][1]["rows"][0]["relative_path"] == "src/second.py"
            active = runtime
        else:
            runtime.close()
            active = AnalysisRuntime(evidence_directory=tmp_path / "store")
            runtimes.callback(active.close)

        if change != "unchanged":
            target = tmp_path / ("src/renamed" if change == "renamed" else "excluded")
            target.mkdir()
            alias.unlink()
            alias.symlink_to(target, target_is_directory=True)

        if change == "unchanged":
            second = resume(active, token)
            assert second["blocks"][1]["rows"][0]["relative_path"] == "src/second.py"
            third = resume(active, second["continuation"])
            assert third["blocks"][1]["rows"][0]["relative_path"] == "src/third.py"
            assert third["coverage"]["complete"] is True
        else:
            with pytest.raises(RuntimeFailure) as error:
                resume(active, token)
            assert error.value.code == "INVALID_INPUT"
            fresh = resume(active, None)
            expected = "src/renamed/first.py" if change == "renamed" else "src/second.py"
            assert fresh["blocks"][1]["rows"][0]["relative_path"] == expected


def test_sarif_refreshes_diagnostics_even_when_rows_and_counts_match(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    project = root / "workspace"
    project.mkdir()
    outside = root / "outside.py"
    outside.touch()
    artifact = root / "native.sarif"
    run = {
        "tool": {"driver": {"name": "fixture"}},
        "results": [
            {
                "message": {"text": "candidate"},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
            }
            for uri in ("inside.py", outside.as_uri())
        ],
    }
    artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
    source = PathSource(path=str(artifact))
    operation = "inspect_performance_candidates"
    arguments = {"source_root": str(project)}
    original_resolve = os.path.realpath

    def refuse_resolution(path: str | os.PathLike[str], **kwargs: Any) -> str:
        if Path(path) == outside:
            raise OSError(errno.EIO, "fixture path lookup failed")
        return original_resolve(path, **kwargs)

    runtime = AnalysisRuntime(evidence_directory=root / "store")
    try:
        first = runtime.analyze(operation, [source], arguments)
        assert any("outside the declared source root" in item for item in first["limitations"])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os.path, "realpath", refuse_resolution)
            fresh = runtime.analyze(operation, [source], arguments)
        assert fresh["blocks"] == first["blocks"]
        assert fresh["coverage"] == first["coverage"]
        assert fresh["analysis_id"] != first["analysis_id"]
        assert any("cannot be resolved" in item for item in fresh["limitations"])
        stored = runtime.preserve_evidence(fresh["analysis_id"])
        assert (
            runtime.read_evidence(stored["evidence_id"])["body"]["limitations"]
            == fresh["limitations"]
        )
    finally:
        runtime.close()


def test_sarif_candidate_coordinates_resolve_within_each_native_run(tmp_path: Path) -> None:
    native = {
        "version": "2.1.0",
        "runs": [
            {
                "tool": {"driver": {"name": "scanner"}},
                "results": [
                    {
                        "message": {"text": f"run {run} result {result}"},
                        "locations": [
                            {"physicalLocation": {"artifactLocation": {"uri": "work.py"}}}
                        ],
                    }
                    for result in range(count)
                ],
            }
            for run, count in enumerate((2, 0, 1, 2))
        ],
    }
    artifact = tmp_path / "native.sarif"
    artifact.write_text(json.dumps(native))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        analysis = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
        )
        rows = analysis["blocks"][1]["rows"]
        assert [(row["run_index"], row["result_index"]) for row in rows] == [
            (0, 0),
            (0, 1),
            (2, 0),
            (3, 0),
            (3, 1),
        ]
        for row in rows:
            result = native["runs"][row["run_index"]]["results"][row["result_index"]]
            assert row["message"] == result["message"]["text"]
    finally:
        runtime.close()


@settings(max_examples=30, deadline=None)
@given(
    st.sampled_from([None, 6]),
    st.one_of(st.none(), st.integers(1, 10)),
    st.one_of(st.none(), st.integers(1, 10)),
    st.sampled_from([None, 5, 6, 7]),
    st.booleans(),
)
@example(6, 4, 2, None, False)
@example(6, 1, 2, 7, True)
@example(None, 9, 3, None, False)
@example(None, None, None, None, False)
def test_sarif_projects_only_decodable_paths_and_ordered_regions(
    line: int | None, start: int | None, end: int | None, last_line: int | None, invalid_utf8: bool
) -> None:
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "native.sarif"
        region = {
            key: value
            for key, value in (
                ("startLine", line),
                ("startColumn", start),
                ("endColumn", end),
                ("endLine", last_line),
            )
            if value is not None
        }
        uri = "bad%ff.py" if invalid_utf8 else "caf%C3%A9.py"
        entry = {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        run = {
            "tool": {"driver": {"name": "scanner"}},
            "results": [
                {"message": {"text": "candidate"}, "locations": [entry]},
                {
                    "message": {"text": "sibling"},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": "sibling.py"},
                                "region": {"startLine": 1},
                            }
                        }
                    ],
                },
            ],
        }
        artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run]}))
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            result = runtime.analyze(
                "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
            )
        finally:
            runtime.close()
    if line is None:
        ordered = not region
    else:
        ordered = (line, start or 1) <= (last_line or line, end or float("inf"))
    valid = not invalid_utf8 and ordered
    assert result["blocks"][0]["values"]["invalid_count"] == int(not valid)
    assert result["coverage"]["complete"] is valid
    rows = result["blocks"][1]["rows"]
    assert result["blocks"][0]["values"]["result_count"] == 2
    assert [row["relative_path"] for row in rows] == (["café.py"] if valid else []) + ["sibling.py"]


@pytest.mark.parametrize("number", ["1e3", "1e10000"])
def test_sarif_decimal_coordinates_respect_integer_conversion_bounds(
    tmp_path: Path, number: str
) -> None:
    artifact = tmp_path / "native.sarif"
    document = {
        "version": "2.1.0",
        "runs": [
            {
                "tool": {"driver": {"name": "scanner"}},
                "invocations": [{"exitCode": "DECIMAL"}],
                "results": [
                    {
                        "message": {"text": "native candidate"},
                        "locations": [
                            {
                                "physicalLocation": {
                                    "artifactLocation": {"uri": "work.py"},
                                    "region": {"startLine": "DECIMAL"},
                                }
                            }
                        ],
                    }
                ],
            }
        ],
    }
    artifact.write_text(json.dumps(document).replace('"DECIMAL"', number))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(artifact))], {}
        )
        if number == "1e3":
            assert result["blocks"][1]["rows"][0]["start_line"] == 1000
            assert result["blocks"][0]["values"]["exit_status"] == 1000
        else:
            assert result["blocks"][1]["rows"] == []
            assert not result["coverage"]["complete"]
            assert result["blocks"][0]["values"]["invalid_count"] == 1
    finally:
        runtime.close()


@pytest.mark.parametrize("driver_order", ["first", "last", "absent"])
@pytest.mark.parametrize("row_limit", [1, 3])
def test_sarif_partitions_results_independently_of_field_order(
    tmp_path: Path, driver_order: str, row_limit: int
) -> None:
    from itertools import permutations

    from flameox.adapters.sarif import parse_sarif

    artifact = tmp_path / "report.sarif"
    driver = {"driver": {"name": "scanner"}}

    def finding(uri: str) -> dict[str, object]:
        return {
            "message": {"text": uri},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}],
        }

    # Cross 1,000 results once per driver/limit pair. The remaining permutations
    # only need the four distinct outcomes to check ordering and accounting.
    for index, order in enumerate(permutations(("first.py", "http://[", "ignored", "second.py"))):
        prefix = [finding("ignored")] * 999 if index == 0 else []
        results = prefix + [finding(uri) for uri in order]
        run: dict[str, object] = {"results": results}
        if driver_order == "first":
            run = {"tool": driver, **run}
        elif driver_order == "last":
            run["tool"] = driver
        sibling = {"tool": driver, "results": [finding("sibling.py")]}
        artifact.write_text(json.dumps({"version": "2.1.0", "runs": [run, sibling]}))
        with artifact.open("rb") as stream:
            parsed = parse_sarif(
                stream,
                source_root=tmp_path,
                include_paths=(),
                exclude_paths=("ignored",),
                default_exclude_paths=(),
                maximum_candidates=row_limit,
            )
        assert parsed.complete
        identified = driver_order != "absent"
        allowed = ([uri for uri in order if uri.endswith(".py")] if identified else []) + [
            "sibling.py"
        ]
        assert [candidate.relative_path for candidate in parsed.candidates] == allowed[:row_limit]
        coverage = parsed.coverage
        assert coverage.result_count == len(results) + 1
        assert coverage.invalid_count == (1 if identified else len(results))
        assert coverage.excluded_count == (len(prefix) + 1 if identified else 0)
        assert coverage.normalized_count == min(row_limit, len(allowed))
        assert coverage.omitted_count == max(0, len(allowed) - row_limit)


@given(
    keys=st.lists(
        st.sampled_from(("", "item", "nodes.item", "children", "nodes", "0")),
        min_size=1,
        max_size=6,
    ),
    items=st.lists(st.integers(-(2**96), 2**96), max_size=8),
)
def test_streaming_locations_keep_literal_keys_and_array_edges_distinct(
    keys: list[str], items: list[int]
) -> None:
    from io import BytesIO

    from flameox.adapters.json_events import JsonLocation, json_items

    location: JsonLocation = ()
    document: object = items
    for key in keys:
        document = {key: [document], key + ".item": [False, "other"]}
        location = (key, None, *location)
    encoded = json.dumps(document).encode()
    assert list(json_items(BytesIO(encoded), (*location, None))) == items
    assert list(json_items(BytesIO(encoded), (keys[-1] + ".item", None))) == [False, "other"]


@given(
    outcomes=st.lists(st.tuples(st.booleans(), st.integers(-128, 127)), min_size=1, max_size=5),
    has_finding=st.booleans(),
)
@example(outcomes=[(False, -9)], has_finding=False)
@example(outcomes=[(True, -9)], has_finding=True)
@example(outcomes=[("true", 0)], has_finding=True)
@example(outcomes=[(False, 0), (True, 1)], has_finding=True)
@example(outcomes=[(True, 0), (True, "0")], has_finding=True)
@settings(max_examples=25, deadline=None)
def test_sarif_preserves_signed_status_and_failed_invocation_evidence(
    outcomes: list[tuple[bool | str, int | str]], has_finding: bool
) -> None:
    finding = {
        "message": {"text": "candidate"},
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "app.py"}}}],
    }
    runs = [
        {
            "tool": {"driver": {"name": "scanner"}},
            "invocations": [{"executionSuccessful": success, "exitCode": code}],
            "results": [finding] if has_finding else [],
        }
        for success, code in outcomes
    ]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "invocations.sarif"
        source.write_text(json.dumps({"version": "2.1.0", "runs": runs}))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "inspect_performance_candidates", [PathSource(path=str(source))], {}
            )
        finally:
            runtime.close()
    codes = {code for _, code in outcomes}
    assert result["blocks"][0]["values"]["exit_status"] == (
        codes.pop() if len(codes) == 1 and all(type(code) is int for code in codes) else None
    )
    assert len(result["blocks"][1]["rows"]) == (len(runs) if has_finding else 0)
    assert result["coverage"]["complete"] is all(
        success is True and type(code) is int for success, code in outcomes
    )


@pytest.mark.parametrize("invocations", [{"executionSuccessful": False}, [None], [0], [[]]])
def test_sarif_malformed_invocations_retain_findings_without_claiming_complete_coverage(
    tmp_path: Path, invocations: object
) -> None:
    finding = {
        "message": {"text": "candidate"},
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": "app.py"}}}],
    }
    run = {"tool": {"driver": {"name": "scanner"}}, "results": [finding]}
    source = tmp_path / "malformed.sarif"
    source.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    run | {"invocations": [{"executionSuccessful": True, "exitCode": 0}]},
                    run | {"invocations": invocations},
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_performance_candidates", [PathSource(path=str(source))], {}
        )
    finally:
        runtime.close()
    assert len(result["blocks"][1]["rows"]) == 2
    assert not result["coverage"]["complete"]
    assert result["blocks"][0]["values"]["exit_status"] is None


@settings(max_examples=8, deadline=None)
@given(line=st.integers(2, 99), partial=st.booleans())
def test_sarif_checks_bytes_before_returning_complete_or_partial_rows(
    line: int, partial: bool
) -> None:

    def report(number: int) -> bytes:
        document = {
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {"driver": {"name": "scanner"}},
                    "results": [
                        {
                            "ruleId": "PERF401",
                            "message": {"text": "Use a list comprehension"},
                            "locations": [
                                {
                                    "physicalLocation": {
                                        "artifactLocation": {"uri": "src.py"},
                                        "region": {"startLine": number},
                                    }
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        payload = json.dumps(document).encode()
        return payload[:-3] + b", {" if partial else payload

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "native.sarif"
        admitted, revised = report(line), report(line ^ 1)
        assert len(admitted) == len(revised) and admitted != revised
        artifact.write_bytes(admitted)
        source = [PathSource(path=str(artifact), format="sarif")]
        operation = "inspect_performance_candidates"
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        analyze = runtime._provider_analysis

        def substitute(*args: Any, **kwargs: Any) -> Any:
            artifact.write_bytes(revised)
            try:
                return analyze(*args, **kwargs)
            finally:
                artifact.write_bytes(admitted)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime, "_provider_analysis", substitute)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, source, {})
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            for payload, expected in ((admitted, line), (revised, line ^ 1)):
                artifact.write_bytes(payload)
                result = runtime.analyze(operation, source, {})
                assert result["coverage"]["complete"] is not partial
                [row] = result["blocks"][1]["rows"]
                assert row["start_line"] == expected
        finally:
            runtime.close()


@given(
    labels=st.lists(
        st.sampled_from(["candidate", "verified", "type-informed", "unknown", None, 0, 0.25, 1]),
        min_size=1,
        max_size=12,
    ),
    invalid=st.sampled_from([True, False, -1, 2, "0.5", "", {}, []]),
    limit=st.integers(1, 12),
)
@example(labels=["candidate", "type-informed", "verified", "unknown"], invalid="0.5", limit=4)
def test_sarif_preserves_native_confidence_and_result_indices(
    labels: list[object], invalid: object, limit: int
) -> None:
    from io import BytesIO

    from flameox.adapters.sarif import parse_sarif

    findings = [
        {
            "message": {"text": "loop"},
            "properties": {"confidence": value},
            "fingerprints": {"smokinggunFindingId": str(index)},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": "src/file.ts"}}}],
        }
        for index, value in enumerate([invalid, *labels])
    ]
    report = {
        "version": "2.1.0",
        "runs": [{"results": findings, "tool": {"driver": {"name": "smokinggun"}}}],
    }
    parsed = parse_sarif(
        BytesIO(json.dumps(report).encode()),
        source_root=Path.cwd(),
        include_paths=(),
        exclude_paths=(),
        default_exclude_paths=(),
        maximum_candidates=limit,
    )
    assert parsed.coverage.invalid_count == 1
    assert parsed.coverage.omitted_count == max(0, len(labels) - limit)
    assert [
        (row.result_index, row.provider_fingerprint, row.provider_confidence)
        for row in parsed.candidates
    ] == [(i, str(i), label) for i, label in enumerate(labels[:limit], 1)]


@given(
    selectors=st.lists(
        st.sampled_from(
            [
                ".",
                "src",
                "src/",
                "./src//lib",
                "src/*.ts",
                "build",
                "*.egg-info",
                "[ab].py",
                "?",
                "src2",
                "/src",
                "../src",
            ]
        ),
        max_size=8,
    ),
    include=st.booleans(),
    cut=st.integers(min_value=1, max_value=2000),
)
def test_sarif_filters_match_path_components_and_truncation_is_never_complete(
    selectors: list[str], include: bool, cut: int
) -> None:
    from fnmatch import fnmatchcase
    from io import BytesIO
    from pathlib import PurePosixPath

    from flameox.adapters.sarif import parse_sarif

    paths = ["src/lib/a.py", "src2/b.py", "src/file.ts", "build/app", "a.egg-info/x", "src"]
    findings = [
        {
            "message": {"text": "test"},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": p}}}],
        }
        for p in paths
    ]
    report = json.dumps(
        {
            "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "scanner"}}, "results": findings}],
        }
    ).encode()

    def matches(path: str, pattern: str) -> bool:
        entry = PurePosixPath(path)
        if any(c in pattern for c in "*?["):
            return any(fnmatchcase(item, pattern) for item in (path, *entry.parts))
        return entry.is_relative_to(PurePosixPath(pattern))

    for size in (len(report), cut % len(report)):
        parsed = parse_sarif(
            BytesIO(report[:size]),
            source_root=Path.cwd(),
            include_paths=tuple(selectors) if include else (),
            exclude_paths=() if include else tuple(selectors),
            default_exclude_paths=("build",),
            maximum_candidates=len(paths),
        )
        assert parsed.complete == (size == len(report))
        if parsed.complete:
            allowed = (
                [p for p in paths if any(matches(p, s) for s in selectors)]
                if include and selectors
                else [p for p in paths if not any(matches(p, s) for s in [*selectors, "build"])]
            )
            assert [row.relative_path for row in parsed.candidates] == allowed
            assert parsed.coverage.excluded_count == len(paths) - len(allowed)
