from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import anyio
import pytest
from coverage import CoverageData
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import Client
from mcp_types import TextContent

from flameox.mcp.server import FlameoxServer
from flameox.repository import EvidenceRepository
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import MAX_ROWS, EvidenceSource, RequestLimits


@pytest.mark.anyio
async def test_embedded_server_keeps_its_startup_ceiling_across_connections(tmp_path: Path) -> None:
    artifact = tmp_path / "values.json"
    artifact.write_text("[1,2]")
    startup = RequestLimits(max_rows=1)
    original = FlameoxServer(evidence_directory=tmp_path / "store", limits=startup)
    startup.max_rows = 2
    replacement = FlameoxServer(evidence_directory=tmp_path / "store", limits=startup)
    arguments = {"sources": [{"path": str(artifact)}], "page_size": 2}
    for server in (original, replacement, original):
        async with Client(server, raise_exceptions=True) as client:
            page = await client.call_tool("preview_artifact", arguments)
            if server is original:
                assert page.is_error
                assert page.structured_content["code"] == "LIMIT_EXCEEDED"
                assert page.structured_content["details"]["safe_retry"]["max_rows"] == 1
            else:
                assert not page.is_error
                assert page.structured_content["coverage"]["rows_returned"] == 2


@pytest.mark.process
@pytest.mark.parametrize("page_size", [100, MAX_ROWS - 1, MAX_ROWS])
def test_mcp_terminal_provider_limit_is_visible_inline(tmp_path: Path, page_size: int) -> None:
    source = tmp_path / "module.py"
    source.write_text("\n" * (MAX_ROWS + 204))
    artifact = tmp_path / ".coverage"
    data = CoverageData(basename=str(artifact))
    data.add_lines({str(source): set(range(1, MAX_ROWS + 205))})
    data.write()

    async def exercise() -> None:
        async with Client(
            FlameoxServer(
                evidence_directory=tmp_path / ".flameox", limits=RequestLimits(max_rows=MAX_ROWS)
            ),
            raise_exceptions=True,
        ) as client:
            arguments: dict[str, Any] = {
                "sources": [{"kind": "path", "path": str(artifact), "format": "coverage"}],
                "page_size": page_size,
            }
            terminal = None
            for _ in range(MAX_ROWS // page_size + 2):
                terminal = await client.call_tool("summarize_coverage", arguments)
                assert not terminal.is_error, terminal.structured_content
                next_page = terminal.structured_content.get("next_page")
                if next_page is None:
                    break
                arguments = next_page["arguments"]

        assert terminal is not None
        assert terminal.structured_content["truncation"]["reason"] == "provider_limit"
        inline = terminal.content[0]
        assert isinstance(inline, TextContent)
        value = json.loads(inline.text)
        assert value == terminal.structured_content
        assert value["next_page"] is None
        assert value["coverage"]["complete"] is False

    anyio.run(exercise)


def test_mcp_keeps_complete_large_continuation_arguments(tmp_path: Path) -> None:
    artifact = tmp_path / "candidates.sarif"
    artifact.write_text(
        json.dumps(
            {
                "version": "2.1.0",
                "runs": [
                    {
                        "tool": {"driver": {"name": "scanner"}},
                        "results": [
                            {
                                "ruleId": f"candidate-{index}",
                                "message": {"text": "candidate"},
                                "locations": [
                                    {
                                        "physicalLocation": {
                                            "artifactLocation": {"uri": f"src/work-{index}.py"}
                                        }
                                    }
                                ],
                            }
                            for index in range(2)
                        ],
                    }
                ],
            }
        )
    )
    include_paths = ["src/*", *[f"unused/{index}-{'x' * 240}*" for index in range(127)]]

    async def exercise() -> None:
        async with Client(
            FlameoxServer(
                evidence_directory=tmp_path / ".flameox",
            ),
            raise_exceptions=True,
        ) as client:
            result = await client.call_tool(
                "inspect_performance_candidates",
                {
                    "sources": [{"kind": "path", "path": str(artifact), "format": "sarif"}],
                    "include_paths": include_paths,
                    "page_size": 1,
                },
            )

        assert result.is_error is not True
        handoff = result.structured_content["next_page"]
        assert handoff["tool"] == "inspect_performance_candidates"
        assert handoff["arguments"]["include_paths"] == include_paths
        assert result.structured_content["truncation"]["reason"] == "row_limit"
        inline = result.content[0]
        assert isinstance(inline, TextContent)
        assert json.loads(inline.text) == result.structured_content

    anyio.run(exercise)


@pytest.mark.parametrize("mode", ["unpreserved", "corrupt_metadata", "corrupt_payload"])
def test_mcp_rescue_returns_a_restart_safe_next_page(tmp_path: Path, mode: str) -> None:
    store = tmp_path / "store"
    rescue = tmp_path / "rescue"

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=store), raise_exceptions=True) as client:
            captured = await client.call_tool(
                "capture_and_preview_artifact",
                {
                    "target": {
                        "argv": [sys.executable, "-c", "print('one'); print('two')"],
                        "cwd": str(tmp_path),
                        "console_output": "full",
                    },
                    "provider": {"kind": "direct"},
                    "page_size": 1,
                    "preserve": mode != "unpreserved",
                },
            )
            if mode == "corrupt_metadata":
                (store / "repository.json").write_text("{}")
            elif mode == "corrupt_payload":
                payload = next((store / "artifacts").rglob("payload"))
                native = payload.read_bytes()
                payload.write_bytes(b"corrupt")
                rejected = await client.call_tool(
                    "rescue_evidence",
                    {
                        "analysis_id": captured.structured_content["analysis_id"],
                        "destination": str(rescue),
                    },
                )
                assert rejected.is_error
                assert rejected.structured_content["code"] == "REPOSITORY_CORRUPTION"
                assert not rescue.exists()
                payload.write_bytes(native)
            rescued = await client.call_tool(
                "rescue_evidence",
                {
                    "analysis_id": captured.structured_content["analysis_id"],
                    "destination": str(rescue),
                },
            )
            assert rescued.is_error is False
            next_page = rescued.structured_content["next_page"]
            (store / "repository.json").unlink(missing_ok=True)
            if mode == "unpreserved":
                churn = tmp_path / "churn.txt"
                for index in range(64):
                    churn.write_text(str(index))
                    fresh = await client.call_tool(
                        "preview_artifact", {"sources": [{"path": str(churn)}]}
                    )
                    assert not fresh.is_error
                expired = await client.call_tool(
                    "preserve_evidence", {"analysis_id": captured.structured_content["analysis_id"]}
                )
                assert expired.structured_content["code"] == "EXPIRED_SESSION_ANALYSIS"
            repeated = await client.call_tool(
                "rescue_evidence",
                {
                    "analysis_id": captured.structured_content["analysis_id"],
                    "destination": str(rescue),
                },
            )
            assert repeated.is_error is False
            assert repeated.structured_content == rescued.structured_content

        async with Client(
            FlameoxServer(evidence_directory=rescue), raise_exceptions=True
        ) as client:
            second = await client.call_tool(next_page["tool"], next_page["arguments"])

        assert next_page["arguments"]["sources"][0]["kind"] == "evidence"
        assert second.structured_content["blocks"][1]["rows"][0]["text"] == "two"

    anyio.run(exercise)


@pytest.mark.integration
def test_mcp_query_filters_providers_and_returns_exact_next_pages(tmp_path: Path) -> None:
    artifact = tmp_path / "provider-filter.json"
    artifact.write_text('[{"value": 1}]')
    store = tmp_path / ".flameox"

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=store), raise_exceptions=True) as client:
            analyzed = await client.call_tool(
                "preview_artifact",
                {"sources": [{"kind": "path", "path": str(artifact)}]},
            )
            analyzed_evidence = await client.call_tool(
                "preserve_evidence", {"analysis_id": analyzed.structured_content["analysis_id"]}
            )
            analysis_evidence_id = analyzed_evidence.structured_content["evidence_id"]

            capture_ids: list[str] = []
            for _ in range(2):
                captured = await client.call_tool(
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [sys.executable, "-c", "print('captured')"],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "direct"},
                        "preserve": True,
                    },
                )
                assert captured.is_error is False
                capture_ids.append(captured.structured_content["preserved"]["evidence_id"])

            all_evidence = await client.call_tool("query_evidence", {})
            records = all_evidence.structured_content["evidence"]
            by_id = {item["evidence_id"]: item for item in records}
            analysis_provider_id = by_id[analysis_evidence_id]["provider"]["id"]

            flameox_matches = await client.call_tool(
                "query_evidence", {"provider_id": analysis_provider_id, "page_size": 10}
            )
            direct_first = await client.call_tool(
                "query_evidence",
                {"provider_id": "direct", "operation": "preview_artifact", "page_size": 1},
            )
            next_page = direct_first.structured_content["next_page"]
            assert next_page is not None
            direct_second = await client.call_tool(next_page["tool"], next_page["arguments"])
            assert next_page["arguments"]["provider_id"] == "direct"
            assert next_page["arguments"]["operation"] == "preview_artifact"
            assert next_page["arguments"]["page_size"] == 1
            inline = direct_first.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == direct_first.structured_content

            changed_filter = await client.call_tool(
                "query_evidence",
                {
                    **next_page["arguments"],
                    "provider_id": analysis_provider_id,
                },
            )
            unknown = await client.call_tool(
                "query_evidence", {"provider_id": "provider-that-does-not-exist"}
            )

        assert {item["evidence_id"] for item in flameox_matches.structured_content["evidence"]} == {
            analysis_evidence_id,
            *capture_ids,
        }
        assert {
            item["evidence_id"]
            for item in direct_first.structured_content["evidence"]
            + direct_second.structured_content["evidence"]
        } == set(capture_ids)
        assert direct_second.structured_content["next_page"] is None
        assert changed_filter.is_error is True
        assert changed_filter.structured_content["code"] == "INVALID_INPUT"
        assert unknown.structured_content["match_status"] == "no_matches"
        assert unknown.structured_content["evidence"] == []

    anyio.run(exercise)


@pytest.mark.integration
def test_analysis_preservation_query_inspection_and_restart(tmp_path: Path) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text('[{"value":1},{"value":2}]')

    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / ".flameox"), raise_exceptions=True
        ) as client:
            analyzed = await client.call_tool(
                "preview_artifact",
                {"sources": [{"kind": "path", "path": str(artifact)}]},
            )
            assert analyzed.is_error is False
            analysis_id = analyzed.structured_content["analysis_id"]
            preserved = await client.call_tool("preserve_evidence", {"analysis_id": analysis_id})
            assert preserved.is_error is False
            evidence_id = preserved.structured_content["evidence_id"]
            assert all(block.type == "text" for block in preserved.content)
            assert "uri" not in preserved.structured_content
            queried = await client.call_tool("query_evidence", {"page_size": 10})
            assert queried.structured_content["evidence"][0]["evidence_id"] == evidence_id
            inspected = await client.call_tool("inspect_evidence", {"evidence_id": evidence_id})
            assert inspected.is_error is False
            assert inspected.structured_content["evidence_id"] == evidence_id

        async with Client(
            FlameoxServer(evidence_directory=tmp_path / ".flameox"), raise_exceptions=True
        ) as restarted:
            reanalyzed = await restarted.call_tool(
                "preview_artifact",
                {"sources": inspected.structured_content["analysis_sources"]},
            )
            assert reanalyzed.is_error is False
            assert reanalyzed.structured_content["blocks"][1]["rows"][0]["value"] == 1
            expired = await restarted.call_tool("preserve_evidence", {"analysis_id": analysis_id})
            assert expired.is_error is True
            assert expired.structured_content["code"] == "EXPIRED_SESSION_ANALYSIS"
            assert expired.structured_content["next_action"]["kind"] == "operator_action"
            assert "query_evidence" in expired.structured_content["next_action"]["message"]
            assert (
                "analysis_id alone cannot recover"
                in expired.structured_content["next_action"]["message"]
            )
            inspected = await restarted.call_tool("inspect_evidence", {"evidence_id": evidence_id})
            content = inspected.content[0]
            assert isinstance(content, TextContent)
            assert json.loads(content.text) == inspected.structured_content
            assert json.loads(content.text)["evidence_id"] == evidence_id
            missing = await restarted.call_tool("inspect_evidence", {"evidence_id": "0" * 64})
            assert missing.is_error is True
            assert missing.structured_content["code"] == "MISSING_EVIDENCE"

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.parametrize("mode", ["analysis", "capture", "failed_analysis"])
@pytest.mark.parametrize("corruption", ["unexpected", "repository.json"])
def test_mcp_rescues_live_analysis_from_unusable_configured_store(
    tmp_path: Path, mode: str, corruption: str
) -> None:
    configured = tmp_path / "configured"
    configured.mkdir()
    (configured / corruption).write_text("corrupt")
    rescue = tmp_path / "rescue"
    artifact = tmp_path / "input.json"
    artifact.write_text('[{"value": 1}]')
    marker = tmp_path / "runs"

    async def exercise() -> str:
        async with Client(
            FlameoxServer(evidence_directory=configured), raise_exceptions=True
        ) as client:
            if mode == "analysis":
                analyzed = await client.call_tool(
                    "preview_artifact",
                    {"sources": [{"kind": "path", "path": str(artifact)}]},
                )
                analysis_id = analyzed.structured_content["analysis_id"]
            else:
                analyzed = await client.call_tool(
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [
                                sys.executable,
                                "-c",
                                "from pathlib import Path\n"
                                f"with Path({str(marker)!r}).open('a') as stream:\n"
                                "    stream.write('run\\n')\n"
                                "print('retained evidence'); print('x' * 2048)\n",
                            ],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "direct"},
                        "preserve": True,
                        **(
                            {"limits": {"max_input_bytes": 1024}}
                            if mode == "failed_analysis"
                            else {}
                        ),
                    },
                )
                assert analyzed.is_error
                assert analyzed.structured_content["code"] == "REPOSITORY_CORRUPTION"
                analysis_id = analyzed.structured_content["details"]["analysis_id"]
                assert (
                    "without repeating the capture"
                    in analyzed.structured_content["next_action"]["message"]
                )
                assert marker.read_text() == "run\n"
            rescued = await client.call_tool(
                "rescue_evidence",
                {
                    "analysis_id": analysis_id,
                    "destination": str(rescue),
                },
            )
            assert rescued.is_error is False
            inline = rescued.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == rescued.structured_content
            assert not any(block.type == "resource_link" for block in rescued.content)
            assert rescued.structured_content["next_action"]["environment"] == {
                "FLAMEOX_DATA_DIR": str(rescue)
            }
            return str(rescued.structured_content["evidence_id"])

    evidence_id = anyio.run(exercise)
    reopened = AnalysisRuntime(evidence_directory=rescue)
    try:
        manifest = reopened.read_evidence(evidence_id)
        assert manifest["evidence_id"] == evidence_id
        if mode != "analysis":
            assert marker.read_text() == "run\n"
            assert manifest["body"]["capture_request"]["executions"][0]["status"] == "succeeded"
            if mode == "failed_analysis":
                assert manifest["body"]["analysis_request"]["failure"]["code"] == "LIMIT_EXCEEDED"
            else:
                inspected = reopened.read_evidence_agent_projection(evidence_id)
                replay = reopened.analyze(
                    "preview_artifact",
                    [
                        EvidenceSource.model_validate(source)
                        for source in inspected["analysis_sources"]
                    ],
                    {},
                )
                assert replay["blocks"][1]["rows"][0]["text"] == "retained evidence"
                assert marker.read_text() == "run\n"
    finally:
        reopened.close()


@pytest.mark.process
@pytest.mark.integration
@settings(max_examples=5, deadline=None)
@given(marker=st.text(alphabet="abcABC0123", min_size=3, max_size=18))
def test_mcp_evidence_inspection_redacts_capture_provenance(marker: str) -> None:
    # #270: inspect both transport channels, including values echoed to the console.
    secret_argument = f"argument-{marker}"
    secret_environment = f"environment-{marker}"

    async def exercise(tmp_path: Path) -> None:
        secret_path = str(tmp_path.resolve())
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / ".flameox"), raise_exceptions=True
        ) as client:
            captured = await client.call_tool(
                "capture_and_preview_artifact",
                {
                    "target": {
                        "argv": [
                            sys.executable,
                            "-c",
                            "import sys; print(sys.argv[1])",
                            secret_argument,
                        ],
                        "cwd": str(tmp_path),
                        "environment": {"FLAMEOX_TEST_MARKER": secret_environment},
                    },
                    "provider": {"kind": "direct"},
                },
            )
            assert captured.is_error is False
            preserved = await client.call_tool(
                "preserve_evidence",
                {"analysis_id": captured.structured_content["analysis_id"]},
            )
            evidence_id = preserved.structured_content["evidence_id"]
            inspected = await client.call_tool("inspect_evidence", {"evidence_id": evidence_id})
            assert inspected.is_error is False
            content = inspected.content[0]
            assert isinstance(content, TextContent)
            assert inspected.structured_content["evidence_id"] == evidence_id
            projection = content.text + json.dumps(inspected.structured_content)
            assert secret_argument not in projection
            assert secret_environment not in projection
            assert secret_path not in projection
            assert '"argv"' not in projection
            assert '"capture_argv"' not in projection
            assert '"cwd"' not in projection
            assert '"environment"' not in projection

            # The MCP projection must not weaken the canonical local provenance record.
            canonical = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
            try:
                manifest = json.dumps(canonical.read_evidence(evidence_id))
            finally:
                canonical.close()
            assert secret_argument in manifest
            assert secret_environment in manifest
            assert secret_path in manifest

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.integration
def test_query_distinguishes_unavailable_empty_and_no_matches(tmp_path: Path) -> None:
    unavailable_store = tmp_path / "unavailable"
    empty_store = tmp_path / "empty"
    EvidenceRepository(empty_store, "test").initialize()

    async def query(directory: Path) -> dict[str, object]:
        async with Client(FlameoxServer(evidence_directory=directory)) as client:
            result = await client.call_tool("query_evidence", {})
            assert result.is_error is False
            return cast(dict[str, object], result.structured_content)

    async def populated_no_matches(directory: Path) -> dict[str, object]:
        artifact = tmp_path / "artifact.json"
        artifact.write_text("[1]")
        async with Client(FlameoxServer(evidence_directory=directory)) as client:
            analyzed = await client.call_tool(
                "preview_artifact",
                {"sources": [{"kind": "path", "path": str(artifact)}]},
            )
            await client.call_tool(
                "preserve_evidence",
                {"analysis_id": analyzed.structured_content["analysis_id"]},
            )
            result = await client.call_tool("query_evidence", {"operation": "retired.operation"})
            return cast(dict[str, object], result.structured_content)

    unavailable = anyio.run(query, unavailable_store)
    empty = anyio.run(query, empty_store)
    no_matches = anyio.run(populated_no_matches, tmp_path / "populated")
    assert unavailable["inventory_status"] == "absent"
    assert unavailable["inventory_size"] == 0
    assert empty["inventory_status"] == "empty"
    assert empty["inventory_size"] == 0
    assert empty["match_status"] == "no_matches"
    assert no_matches["inventory_status"] == "available"
    assert no_matches["inventory_size"] == 1
    assert no_matches["match_status"] == "no_matches"


@pytest.mark.parametrize("source_kind", ["report", "directory"])
def test_preview_handoff_reopens_inferred_native_sources(tmp_path: Path, source_kind: str) -> None:
    expected: list[dict[str, Any]]
    if source_kind == "report":
        artifact = tmp_path / "report.sarif"
        artifact.write_text(
            json.dumps({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "tool"}}}]})
        )
        expected = [
            {"key": "version", "value": "2.1.0"},
            {"section": "runs", "tool": {"driver": {"name": "tool"}}},
        ]
    else:
        artifact = tmp_path / "bundle"
        artifact.mkdir()
        for filename in ("a", "b"):
            (artifact / filename).write_bytes(b"x")
        expected = [{"path": filename, "size_bytes": 1} for filename in ("a", "b")]

    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / "store"), raise_exceptions=True
        ) as client:
            first = await client.call_tool(
                "preview_artifact",
                {"sources": [{"kind": "path", "path": str(artifact)}], "page_size": 1},
            )
            next_page = first.structured_content["next_page"]
            second = await client.call_tool(next_page["tool"], next_page["arguments"])
            assert not second.is_error, second.structured_content
            assert second.structured_content["next_page"] is None
            rows = [page.structured_content["blocks"][1]["rows"][0] for page in (first, second)]
            digest = next_page["arguments"]["sources"][0]["expected_sha256"]
            assert rows == [{**row, "input_sha256": digest} for row in expected]

    anyio.run(exercise)
