from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn

import anyio
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from mcp import Client, StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from mcp_types import CallToolResult, TextContent

from flameox import __version__
from flameox.mcp.descriptions import SERVER_INSTRUCTIONS
from flameox.mcp.server import FlameoxServer
from flameox.providers.cpu import CpuProfileProvider
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    OPERATION_BY_CAPTURE_TOOL,
    OPERATION_BY_NAME,
    PyperfCaptureArguments,
)
from flameox.runtime_errors import DomainError, ErrorCode


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(number=st.integers(0, 10**15), digit=st.characters(categories=["Nd"], min_codepoint=128))
def test_pyperf_name_schema_agrees_with_ecmascript(number: int, digit: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to check ECMAScript schema patterns")
    schema = PyperfCaptureArguments.model_json_schema()["properties"]["name"]
    names = ["-12", "-.25", "-0.5", "١٢", "-١٢", "-.٢٥", "-1.\uff12", "--quiet"]
    expected = [True] * 4 + [False] * 4
    names.extend(
        [f"-{number}", f"-.{number}", f"{digit}{number}", f"-{digit}{number}", f"-{number}.{digit}"]
    )
    expected.extend([True, True, True, False, False])
    for name, valid in zip(names, expected, strict=True):
        if valid:
            assert PyperfCaptureArguments(name=name).name == name
        else:
            with pytest.raises(ValueError):
                PyperfCaptureArguments(name=name)
    validator = Draft202012Validator(schema)
    assert [validator.is_valid(name) for name in names] == expected
    script = """
    const [pattern, names] = JSON.parse(process.argv[1]);
    const invalid = new RegExp(pattern, "u");
    console.log(JSON.stringify(names.map(name => !invalid.test(name))));
    """
    args = json.dumps([schema["not"]["pattern"], names])
    assert json.loads(subprocess.check_output([node, "-e", script, args], timeout=10)) == expected


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["analysis_io", "lifecycle_io", "provider"])
def test_mcp_failures_classify_operations_without_exposing_private_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    private_path = "/private/customer/workspace/profile.json"
    private_diagnostic = "decoder stderr contains customer token"
    error: Exception = OSError(2, "No such file", private_path)
    tool, arguments, expected_code = "preview_artifact", {}, "DECODE_FAILURE"
    owner: Any = AnalysisRuntime
    method = "_resolve_sources"
    if failure == "lifecycle_io":
        tool, method, expected_code = "query_evidence", "query_evidence", "IO_FAILURE"
    else:
        profile = tmp_path / "profile.json"
        profile.write_text("{}")
        arguments = {"sources": [{"path": str(profile)}]}
        if failure == "provider":
            arguments["sources"][0]["format"] = "py-spy"
            tool, owner, method = "rank_cpu_hotspots", CpuProfileProvider, "analyze"
            error = DomainError(
                ErrorCode.DECODE_FAILURE,
                "CPU profile worker failed before a trustworthy response.",
                details={"stderr": private_diagnostic, "path": private_path},
            )

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(owner, method, fail)

    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / "store"), raise_exceptions=True
        ) as client:
            result = await client.call_tool(tool, arguments)
            assert result.is_error is True
            assert result.structured_content["code"] == expected_code
            assert private_path not in result.model_dump_json()
            assert private_diagnostic not in result.model_dump_json()

    anyio.run(exercise)


@pytest.mark.integration
def test_catalog_projections_are_independent_of_caller_mutation() -> None:
    async def exercise() -> None:
        server = FlameoxServer()
        first = await server.list_tools()
        baseline = [tool.model_dump(mode="json") for tool in first]
        for tool in first:
            tool.input_schema.clear()
            assert tool.output_schema is not None
            tool.output_schema.clear()
            assert tool.annotations is not None
            tool.annotations.read_only_hint = not tool.annotations.read_only_hint
        assert [tool.model_dump(mode="json") for tool in await server.list_tools()] == baseline
        assert [
            tool.model_dump(mode="json") for tool in await FlameoxServer().list_tools()
        ] == baseline

    anyio.run(exercise)


@pytest.mark.integration
def test_mcp_rejects_invalid_runtime_results_before_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def invalid_projection(_self: AnalysisRuntime, _evidence_id: str) -> dict[str, Any]:
        return {
            "format_version": "4",
            "evidence_id": "0" * 64,
            "analysis_sources": [],
            "logical_sources": [],
            "body": {"invalid": object()},
        }

    monkeypatch.setattr(AnalysisRuntime, "read_evidence_agent_projection", invalid_projection)

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool("inspect_evidence", {"evidence_id": "0" * 64})
            assert result.is_error is True
            assert result.structured_content["code"] == "INTERNAL_CONTRACT_FAILURE"
            inline = result.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == result.structured_content

    anyio.run(exercise)


@pytest.mark.process
@pytest.mark.serial
@pytest.mark.e2e
def test_stdio_exposes_direct_tools_and_runs_typed_validation_and_capture(tmp_path: Path) -> None:
    async def exercise() -> None:
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "flameox", "mcp", "serve"],
            cwd=tmp_path,
            env={"FLAMEOX_DATA_DIR": str(tmp_path / "store")},
        )
        artifact = tmp_path / "sample.json"
        artifact.write_text('[{"value":1},{"value":2},{"value":3}]')
        marker = tmp_path / "started.txt"
        command = (
            "from pathlib import Path; import sys; "
            "Path(sys.argv[1]).open('a').write('started\\n'); "
            "print('stdio capture\\nsecond row\\nthird row'); sys.exit(int(sys.argv[2]))"
        )

        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            initialized = await session.initialize()
            listed = await session.list_tools()
            assert initialized.capabilities.resources is None
            by_name = {tool.name: tool for tool in listed.tools}

            assert initialized.server_info.version == __version__
            assert initialized.instructions == SERVER_INSTRUCTIONS
            assert "native artifacts" in initialized.instructions
            expected = (
                set(OPERATION_BY_NAME)
                | set(OPERATION_BY_CAPTURE_TOOL)
                | {
                    "prepare_providers",
                    "preserve_evidence",
                    "rescue_evidence",
                    "query_evidence",
                    "inspect_evidence",
                }
            )
            assert set(by_name) == expected
            removed = await session.call_tool("capture_cpu_hotspots", {})
            assert removed.is_error is True
            assert removed.structured_content["code"] == "UNKNOWN_TOOL"
            assert not {"inspect_operations", "analyze", "capture_and_analyze"} & set(by_name)
            for tool in listed.tools:
                Draft202012Validator.check_schema(tool.input_schema)
                assert tool.output_schema
                Draft202012Validator.check_schema(tool.output_schema)
                input_validator = Draft202012Validator(tool.input_schema)
                for example in tool.input_schema.get("examples", []):
                    assert input_validator.is_valid(example), (tool.name, example)
            preparation = Draft202012Validator(by_name["prepare_providers"].input_schema)
            for managed in ("aiperf", "memray", "otlp", "perfetto", "py-spy", "torch"):
                assert preparation.is_valid({"provider_ids": [managed]}), managed
            assert not preparation.is_valid({"provider_ids": ["not-a-provider"]})
            for name in OPERATION_BY_NAME:
                assert by_name[name].input_schema["additionalProperties"] is False
                assert "sources" in by_name[name].input_schema["required"]

            async def call(name: str, arguments: dict[str, Any]) -> CallToolResult:
                result = await session.call_tool(name, arguments)
                await session.validate_tool_result(name, result)
                inline = result.content[0]
                assert isinstance(inline, TextContent)
                assert json.loads(inline.text) == result.structured_content
                return result

            evidence_source = {"kind": "evidence", "evidence_id": "0" * 64}

            query_schema = Draft202012Validator(by_name["query_evidence"].input_schema)
            obsolete_query = {"capability_id": "cpu.hotspots"}
            assert not query_schema.is_valid(obsolete_query)
            rejected_query = await call("query_evidence", obsolete_query)
            assert rejected_query.is_error is True
            assert rejected_query.structured_content["code"] == "INVALID_REQUEST"
            iso_query = {"created_after": "2026-01-01T00:00:00.123456000Z"}
            assert query_schema.is_valid(iso_query)
            queried = await call("query_evidence", iso_query)
            assert queried.is_error is False
            for bound in (0, "0", "1234567", "2026-01-01 00:00:00", "2026-01-01T00:00:00.0000009Z"):
                timestamp_query = {"created_after": bound}
                assert not query_schema.is_valid(timestamp_query)
                invalid_timestamp = await call("query_evidence", timestamp_query)
                assert invalid_timestamp.is_error is True
                assert invalid_timestamp.structured_content["code"] == "INVALID_REQUEST"
                assert invalid_timestamp.structured_content["field_path"] == ["created_after"]
                assert (
                    invalid_timestamp.structured_content["next_action"]["kind"] == "adjust_request"
                )
            reversed_query = {
                "created_after": "2026-01-01T00:00:00Z",
                "created_before": "2025-01-01T00:00:00Z",
            }
            assert query_schema.is_valid(reversed_query)
            reversed_result = await call("query_evidence", reversed_query)
            assert reversed_result.is_error is True
            assert reversed_result.structured_content["code"] == "INVALID_REQUEST"
            assert reversed_result.structured_content["field_path"] == ["created_before"]
            from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
                ExportTraceServiceRequest,
            )

            epoch_ns = 1_791_720_000_000_000_000
            otlp = ExportTraceServiceRequest()
            scope = otlp.resource_spans.add().scope_spans.add()
            for index in range(1, 4):
                span = scope.spans.add()
                span.trace_id = bytes.fromhex("01" * 16)
                span.span_id = index.to_bytes(8, "big")
                span.name = f"epoch-span-{index}"
                span.start_time_unix_nano = epoch_ns + index * 100
                span.end_time_unix_nano = span.start_time_unix_nano + 10
            trace = tmp_path / "epoch.otlp"
            trace.write_bytes(otlp.SerializeToString())
            window_schema = Draft202012Validator(by_name["inspect_trace_window"].input_schema)
            window_args: dict[str, Any] = {
                "sources": [{"path": str(trace), "format": "otlp"}],
                "start_ns": epoch_ns + 150,
                "end_ns": epoch_ns + 250,
                "page_size": 2,
            }
            for as_strings in (False, True):
                bounds = {
                    key: str(value) if as_strings and key in {"start_ns", "end_ns"} else value
                    for key, value in window_args.items()
                }
                assert window_schema.is_valid(bounds)
                window = await call("inspect_trace_window", bounds)
                assert not window.is_error
                kept = await call(
                    "preserve_evidence", {"analysis_id": window.structured_content["analysis_id"]}
                )
                assert not kept.is_error
                next_page = kept.structured_content["next_page"]
                assert next_page["arguments"]["start_ns"] == str(epoch_ns + 150)
                assert next_page["arguments"]["end_ns"] == str(epoch_ns + 250)
                continued = await call(next_page["tool"], next_page["arguments"])
                assert not continued.is_error
                rows = continued.structured_content["blocks"][1]["rows"]
                assert [row["name"] for row in rows] == ["epoch-span-2"]
                assert rows[0]["start_time_unix_nano"] == str(epoch_ns + 200)
            integral_window = {**window_args, "start_ns": 2.0}
            assert window_schema.is_valid(integral_window)
            integral = await call("inspect_trace_window", integral_window)
            assert not integral.is_error
            for invalid_bound in (
                True,
                "01",
                "+1",
                "1.0",
                " 1",
                "\u0661",
                "1\n",
                f"{epoch_ns}\n",
                2**63,
                str(2**63),
            ):
                invalid_window = {**window_args, "start_ns": invalid_bound}
                assert not window_schema.is_valid(invalid_window)
                rejected = await call("inspect_trace_window", invalid_window)
                assert rejected.is_error
                assert rejected.structured_content["field_path"] == ["start_ns"]
            preview = await call(
                "preview_artifact",
                {"sources": [{"path": str(artifact)}], "page_size": 2.0},
            )
            assert Draft202012Validator(by_name["preview_artifact"].input_schema).is_valid(
                {"sources": [{"path": str(artifact)}], "page_size": 2}
            )
            assert preview.is_error is False
            previewed_values = [
                row["value"] for row in preview.structured_content["blocks"][1]["rows"]
            ]
            assert previewed_values == [1, 2]

            rejected_kind = "unlisted-kind-sentinel"
            benchmark_name_path: list[str | int] = ["provider", "name"]
            invalid_calls: tuple[tuple[str, dict[str, Any], list[str | int] | None], ...] = (
                ("preview_artifact", {}, None),
                ("inspect_evidence", {"evidence_id": "bad-id"}, ["evidence_id"]),
                ("inspect_evidence", {"evidence_id": "0" * 64, "uri": "removed"}, ["uri"]),
                ("preview_artifact", {"sources": []}, None),
                (
                    "preview_artifact",
                    {"sources": [{"kind": rejected_kind, "path": str(artifact)}]},
                    ["sources", 0, "kind"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": str(artifact)}], "offset": 2**53},
                    ["offset"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": "/tmp/impossible\x00path"}]},
                    ["sources", 0, "path"],
                ),
                (
                    "rescue_evidence",
                    {"analysis_id": "0" * 64, "destination": "/tmp/impossible\x00path"},
                    ["destination"],
                ),
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {"argv": [sys.executable], "cwd": "/tmp/impossible\x00path"},
                        "provider": {"kind": "direct"},
                    },
                    ["target", "cwd"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": str(artifact)}], "page_size": 0},
                    None,
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": str(artifact)}], "page_size": "2"},
                    ["page_size"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": str(artifact)}], "page_size": True},
                    ["page_size"],
                ),
                (
                    "preview_artifact",
                    {
                        "sources": [
                            {
                                **evidence_source,
                                "artifact_role": "stdout",
                            }
                        ]
                    },
                    ["sources", 0, "artifact_role"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": 1}]},
                    ["sources", 0, "path"],
                ),
                (
                    "preview_artifact",
                    {"sources": [{"kind": "evidence", "evidence_id": "bad"}]},
                    ["sources", 0, "evidence_id"],
                ),
                (
                    "preview_artifact",
                    {"request": {"operation": "preview_artifact", "sources": []}},
                    None,
                ),
                (
                    "preview_artifact",
                    {"sources": [{"path": str(artifact)}], "options": {}},
                    None,
                ),
                (
                    "rank_cpu_hotspots",
                    {
                        "sources": [{"path": str(artifact)}]
                        * (OPERATION_BY_NAME["rank_cpu_hotspots"].maximum_sources + 1)
                    },
                    None,
                ),
                (
                    "rank_cpu_hotspots",
                    {"sources": [{"path": str(artifact)}], "metric": "bogus"},
                    None,
                ),
                (
                    "rank_cpu_hotspots",
                    {"sources": [{"path": str(artifact), "format": "json"}]},
                    ["sources", 0, "format"],
                ),
                (
                    "inspect_trace_window",
                    {"sources": [{"path": str(artifact)}]},
                    None,
                ),
                *[
                    (
                        "capture_and_summarize_benchmarks",
                        {
                            "target": {
                                "argv": [sys.executable, "-c", command, str(marker), "0"],
                                "cwd": str(tmp_path),
                            },
                            "provider": {"kind": "pyperf", "name": name},
                        },
                        benchmark_name_path,
                    )
                    for name in (
                        "bad\x00name",
                        "--quiet",
                        "-o",
                        "-١٢",
                        "two\nlines",
                        "end\r",
                        " leading",
                        "only space ",
                        "\u2003",
                        "\x1cname",
                    )
                ],
                (
                    "capture_and_rank_cpu_hotspots",
                    {
                        "target": {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path)},
                        "provider": {"kind": "py-spy", "rate": 0},
                    },
                    ["provider", "rate"],
                ),
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": rejected_kind},
                    },
                    ["provider", "kind"],
                ),
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "py-spy"},
                    },
                    None,
                ),
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "direct"},
                        "page_size": "1",
                    },
                    ["page_size"],
                ),
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "direct"},
                        "page_size": True,
                    },
                    ["page_size"],
                ),
            )
            invalid_calls += tuple(
                (
                    "capture_and_preview_artifact",
                    {
                        "target": {"argv": argv, "cwd": str(tmp_path)},
                        "provider": {"kind": "direct"},
                    },
                    None,
                )
                for argv in ([""], [sys.executable, "bad\x00argument"], ["x" * 16_385])
            )
            invalid_calls += tuple(
                (
                    "capture_and_rank_cpu_hotspots",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "py-spy"},
                        unsupported: {},
                    },
                    [unsupported],
                )
                for unsupported in ("execution", "experiment")
            )
            invalid_calls += tuple(
                (
                    "inspect_performance_candidates",
                    {"sources": [{"path": str(artifact)}], "include_paths": [pattern]},
                    ["include_paths", 0],
                )
                for pattern in ("", "x" * 257, "bad\x00pattern")
            )
            invalid_calls += tuple(
                (
                    tool,
                    {
                        "target": {
                            "argv": [sys.executable, "-c", command, str(marker), "0"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": kind, field: [value]},
                    },
                    None,
                )
                for tool, kind, field, maximum in (
                    ("capture_and_inspect_gpu_kernel_metrics", "nsight-compute", "section", 200),
                    ("capture_and_summarize_coverage", "coverage", "source", 256),
                    ("capture_and_summarize_coverage", "coverage", "include", 256),
                    ("capture_and_summarize_coverage", "coverage", "omit", 256),
                )
                for value in ("", "x" * (maximum + 1), "bad\x00selector")
            )
            valid_capture: dict[str, Any] = {
                "target": {
                    "argv": [sys.executable, "-c", command, str(marker), "0"],
                    "cwd": str(tmp_path),
                },
                "provider": {"kind": "direct"},
            }
            experiment = {
                "cases": [{"name": "baseline"}, {"name": "candidate"}],
                "blocks": 1,
                "seed": 1,
                "metric": "wall_time_ns",
                "estimand": "median_difference",
                "practical_threshold": 0,
            }
            invalid_calls += tuple(
                (
                    "capture_and_preview_artifact",
                    {**valid_capture, "experiment": {**experiment, **overrides}},
                    ["experiment", *path],
                )
                for overrides, path in (
                    ({"seed": 2**53}, ["seed"]),
                    ({"semantic_oracle": ["bad\x00command"]}, ["semantic_oracle", 0]),
                    (
                        {
                            "cases": [
                                {"name": "baseline", "argv": ["bad\x00argument"]},
                                {"name": "candidate"},
                            ]
                        },
                        ["cases", 0, "argv", 0],
                    ),
                )
            )
            for tool_name, arguments, expected_field_path in invalid_calls:
                assert not Draft202012Validator(by_name[tool_name].input_schema).is_valid(
                    arguments
                ), (tool_name, arguments)
                result = await call(tool_name, arguments)
                assert result.is_error is True
                assert result.structured_content["code"] == "INVALID_REQUEST"
                if expected_field_path is not None:
                    assert result.structured_content["field_path"] == expected_field_path
                    action = result.structured_content["next_action"]
                    assert action["kind"] == "adjust_request"
                    assert action["field_path"] == expected_field_path
                    assert action["message"] == result.structured_content["message"]
                if expected_field_path and expected_field_path[-1] == "kind":
                    assert rejected_kind not in result.model_dump_json()
                    properties = by_name[tool_name].input_schema["properties"]
                    union = (
                        properties["sources"]["items"]
                        if expected_field_path[0] == "sources"
                        else properties["provider"]
                    )
                    assert set(result.structured_content["accepted_values"]) == set(
                        union["discriminator"]["mapping"]
                    )
                if tool_name == "rank_cpu_hotspots" and arguments["sources"][0].get("format"):
                    assert "pstats" in result.structured_content["accepted_values"]
            runtime_invalid_calls: list[tuple[dict[str, Any], list[str | int]]] = [
                (
                    {**valid_capture, "target": {**valid_capture["target"], **override}},
                    ["target", field],
                )
                for override, field in (
                    ({"cwd": "."}, "cwd"),
                    ({"environment": {"PYTHONPATH": str(tmp_path)}}, "environment"),
                    ({"environment": {"BAD=NAME": "value"}}, "environment"),
                )
            ]
            runtime_invalid_calls.append(
                (
                    {
                        **valid_capture,
                        "experiment": {
                            **experiment,
                            "cases": [
                                {"name": "baseline", "environment": {"BAD=NAME": "value"}},
                                {"name": "candidate"},
                            ],
                        },
                    },
                    ["experiment", "cases", 0, "environment"],
                )
            )
            capture_tool = "capture_and_preview_artifact"
            schema = Draft202012Validator(by_name[capture_tool].input_schema)
            for arguments, path in runtime_invalid_calls:
                assert schema.is_valid(arguments)
                result = await call(capture_tool, arguments)
                assert result.is_error is True
                assert result.structured_content["code"] == "INVALID_REQUEST"
                assert result.structured_content["field_path"] == path
            assert not marker.exists(), (
                "invalid capture requests must fail before workload execution"
            )

            evidence_source_arguments = {
                "sources": [{"evidence_id": "0" * 64}],
            }
            assert Draft202012Validator(by_name["preview_artifact"].input_schema).is_valid(
                evidence_source_arguments
            )
            missing_evidence = await call("preview_artifact", evidence_source_arguments)
            assert missing_evidence.is_error is True
            assert missing_evidence.structured_content["code"] == "MISSING_EVIDENCE"

            capture_arguments = {
                "target": {
                    "argv": [sys.executable, "-c", command, str(marker), "0"],
                    "cwd": str(tmp_path),
                },
                "provider": {"kind": "direct"},
                "page_size": 1,
            }
            assert Draft202012Validator(
                by_name["capture_and_preview_artifact"].input_schema
            ).is_valid(capture_arguments)
            captured = await call("capture_and_preview_artifact", capture_arguments)
            assert captured.is_error is False
            assert marker.read_text().splitlines() == ["started"]
            assert captured.structured_content["blocks"][1]["rows"][0]["text"] == "stdio capture"

            capture_page = captured.structured_content.get("next_page")
            assert capture_page is not None
            assert capture_page["tool"] == "preview_artifact"
            assert capture_page["arguments"]["sources"][0]["kind"] == "path"
            page = await call(capture_page["tool"], capture_page["arguments"])
            assert page.is_error is False
            assert page.structured_content["blocks"][1]["rows"][0]["text"] == "second row"
            assert marker.read_text().splitlines() == ["started"]
            preserved = await call(
                "preserve_evidence",
                {"analysis_id": captured.structured_content["analysis_id"]},
            )
            assert preserved.is_error is False
            assert preserved.structured_content["next_page"] is not None
            assert preserved.structured_content["next_page"]["tool"] == "preview_artifact"
            assert (
                preserved.structured_content["next_page"]["arguments"]["sources"][0]["kind"]
                == "evidence"
            )
            analysis = await call(
                preserved.structured_content["next_page"]["tool"],
                preserved.structured_content["next_page"]["arguments"],
            )
            assert analysis.is_error is False
            assert analysis.structured_content["blocks"][1]["rows"][0]["text"] == "second row"
            assert marker.read_text().splitlines() == ["started"]

            failed = await call(
                "capture_and_preview_artifact",
                {
                    "target": {
                        "argv": [sys.executable, "-c", command, str(marker), "7"],
                        "cwd": str(tmp_path),
                    },
                    "provider": {"kind": "direct"},
                    "preserve": True,
                    "page_size": 1,
                },
            )
            assert failed.structured_content["status"] == "partial"
            assert failed.structured_content["capture"]["workload_status"] == "failed"
            failed_page = failed.structured_content["next_page"]
            assert failed_page["tool"] == "preview_artifact"
            assert failed_page["arguments"]["sources"][0]["kind"] == "evidence"
            second = await call(failed_page["tool"], failed_page["arguments"])
            assert second.is_error is False
            assert second.structured_content["blocks"][1]["rows"][0]["text"] == "second row"
            assert marker.read_text().splitlines() == ["started", "started"]
            inspected = await call(
                "inspect_evidence", {"evidence_id": preserved.structured_content["evidence_id"]}
            )
            assert inspected.is_error is False
            assert "uri" not in preserved.structured_content
            replay = await call(
                "preview_artifact", {"sources": inspected.structured_content["analysis_sources"]}
            )
            assert replay.is_error is False
            assert replay.structured_content["blocks"][1]["rows"][0]["text"] == "stdio capture"
            assert marker.read_text().splitlines() == ["started", "started"]

    anyio.run(exercise)


@pytest.mark.e2e
@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixtures")
def test_stdio_perf_failures_redact_decoder_console_for_analysis_and_capture(
    tmp_path: Path,
) -> None:
    private = "private-customer-decoder-token"
    collector = tmp_path / "perf"
    collector.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom pathlib import Path\n"
        "if 'record' in sys.argv:\n"
        "    Path(sys.argv[sys.argv.index('--output') + 1]).write_bytes(b'native profile')\n"
        "elif '--version' in sys.argv:\n"
        "    print('perf version 6.0')\n"
        "else:\n"
        f"    print({private!r}, file=sys.stderr)\n"
        "    raise SystemExit(7)\n"
    )
    collector.chmod(0o755)
    native = tmp_path / "perf.data"
    native.write_bytes(b"native profile")

    async def exercise() -> None:
        parameters = StdioServerParameters(
            command=str(Path(sys.executable).with_name("flameox")),
            args=["mcp", "serve"],
            cwd=tmp_path,
            env={
                "FLAMEOX_DATA_DIR": str(tmp_path / "store"),
                "PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
            },
        )
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            analyzed = await session.call_tool(
                "rank_cpu_hotspots", {"sources": [{"path": str(native), "format": "perf-data"}]}
            )
            assert analyzed.is_error
            assert analyzed.structured_content is not None
            assert analyzed.structured_content["details"]["decoder_exit_code"] == 7
            captured = await session.call_tool(
                "capture_and_rank_cpu_hotspots",
                {
                    "target": {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path)},
                    "provider": {"kind": "perf", "call_graph": "fp"},
                },
            )
            assert captured.structured_content is not None
            assert (
                captured.structured_content["analysis_failure"]["details"]["decoder_exit_code"] == 7
            )
            for result in (analyzed, captured):
                assert private not in result.model_dump_json()
                inline = result.content[0]
                assert isinstance(inline, TextContent)
                assert json.loads(inline.text) == result.structured_content

    anyio.run(exercise)
