from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client
from mcp.server.session import ServerSession
from mcp_types import TextContent

from flameox.mcp.server import FlameoxServer
from flameox.repository import EvidenceRepository


@pytest.mark.integration
def test_mcp_progress_errors_do_not_replace_provider_or_analysis_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def exercise() -> None:
        calls: list[str | None] = []

        async def broken(
            self: ServerSession,
            current: float,
            total: float | None = None,
            message: str | None = None,
        ) -> None:
            calls.append(message)
            raise OSError("private transport error")

        source = tmp_path / "sample.txt"
        source.write_text("kept")
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            for tool, args in (
                ("prepare_providers", {"provider_ids": ["xctrace"]}),
                ("preview_artifact", {"sources": [{"path": str(source)}]}),
            ):
                expected = await client.call_tool(tool, args)
                with monkeypatch.context() as patch:
                    patch.setattr(ServerSession, "report_progress", broken)
                    actual = await client.call_tool(tool, args)
                assert not actual.is_error
                assert actual.structured_content == expected.structured_content
            assert len(calls) == 2

    anyio.run(exercise)
    assert caplog.text.count("Progress delivery failed") == 2
    assert "private transport error" not in caplog.text


@pytest.mark.integration
def test_mcp_unavailable_provider_names_preparation_and_capture_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / ".flameox"), raise_exceptions=True
        ) as client:
            empty_path = tmp_path / "empty-bin"
            empty_path.mkdir()
            unmanaged_python = empty_path / "python"
            unmanaged_python.symlink_to(sys.executable)
            monkeypatch.setattr("flameox.runtime.sys.executable", str(unmanaged_python))
            unavailable = await client.call_tool(
                "capture_and_rank_cpu_hotspots",
                {
                    "target": {
                        "argv": [sys.executable, "-c", "pass"],
                        "cwd": str(tmp_path),
                        "environment": {"PATH": str(empty_path)},
                    },
                    "provider": {"kind": "py-spy"},
                },
            )
            inline = unavailable.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == unavailable.structured_content
            assert unavailable.is_error is False
            assert unavailable.structured_content["status"] == "retryable"
            assert unavailable.structured_content["code"] == "UNAVAILABLE_CAPABILITY"
            assert unavailable.structured_content["details"] == {
                "provider_id": "py-spy",
            }
            next_action = unavailable.structured_content["next_action"]
            assert next_action["tool"] == "prepare_providers"
            assert next_action["arguments"] == {"provider_ids": ["py-spy"]}
            assert next_action["then_retry"] == "capture_and_rank_cpu_hotspots"

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.process
def test_mcp_oracle_failure_does_not_become_a_workload_failure(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool(
                "capture_and_preview_artifact",
                {
                    "provider": {"kind": "direct"},
                    "target": {
                        "argv": [sys.executable, "-c", "print('captured')"],
                        "cwd": str(tmp_path),
                    },
                    "experiment": {
                        "cases": [{"name": "baseline"}, {"name": "candidate"}],
                        "blocks": 1,
                        "seed": 7,
                        "metric": "wall_time_ns",
                        "estimand": "median_difference",
                        "practical_threshold": 0,
                        "semantic_oracle": [sys.executable, "-c", "raise SystemExit(1)"],
                    },
                },
            )

            preserved = await client.call_tool(
                "preserve_evidence", {"analysis_id": result.structured_content["analysis_id"]}
            )
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as restarted:
            inspected = await restarted.call_tool(
                "inspect_evidence", {"evidence_id": preserved.structured_content["evidence_id"]}
            )
            projection = inspected.structured_content["body"]["capture_request"]
            (comparison,) = projection["paired_comparisons"]
            assert comparison["paired_blocks"] == 0
            assert comparison["point_estimate_classification"] == "inconclusive"
            assert comparison["estimate"] is None
            assert '"baseline"' not in json.dumps(projection)
            assert '"candidate"' not in json.dumps(projection)
        assert result.is_error is False
        value = result.structured_content
        assert value["status"] == "partial"
        assert value["capture"]["outcome"]["status"] == "failed"
        assert value["capture"]["workload_status"] == "succeeded"
        assert value["capture"]["mode"] == "experiment"
        assert {item["case"] for item in value["capture"]["executions"]} == {
            "baseline",
            "candidate",
        }
        assert all(item["workload_returncode"] == 0 for item in value["capture"]["executions"])

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(exit_code=st.integers(1, 125), count=st.integers(0, 8))
@example(exit_code=7, count=8)
def test_failed_capture_returns_full_provenance_inline(exit_code: int, count: int) -> None:
    with TemporaryDirectory() as root:
        tmp_path = Path(root)
        directory = tmp_path / "store"
        arguments = [f"native-argument-{index}:".ljust(16_384, "x") for index in range(count)]

        async def exercise() -> str:
            async with Client(
                FlameoxServer(
                    evidence_directory=directory,
                )
            ) as client:
                result = await client.call_tool(
                    "capture_and_preview_artifact",
                    {
                        "target": {
                            "argv": [
                                sys.executable,
                                "-c",
                                f"raise SystemExit({exit_code})",
                                *arguments,
                            ],
                            "cwd": str(tmp_path),
                        },
                        "provider": {"kind": "direct"},
                    },
                )
                assert not result.is_error
                value = result.structured_content
                assert value is not None, result.content
                assert value["status"] == "partial"
                inline = result.content[0]
                assert isinstance(inline, TextContent)
                assert json.loads(inline.text) == value
                assert value["capture"]["executions"][0]["argv"][3:] == arguments
                preserved = await client.call_tool(
                    "preserve_evidence", {"analysis_id": value["analysis_id"]}
                )
                assert not preserved.is_error
                return str(preserved.structured_content["evidence_id"])

        evidence_id = anyio.run(exercise)
        manifest = EvidenceRepository(directory, "reader").read(evidence_id)
        execution = manifest["body"]["capture_request"]["executions"][0]
        assert execution["argv"][3:] == arguments
        assert execution["returncode"] == exit_code
        assert execution["status"] == "failed"


@pytest.mark.integration
def test_mcp_validates_every_merged_environment_before_executable_binding(tmp_path: Path) -> None:
    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool(
                "capture_and_preview_artifact",
                {
                    "provider": {"kind": "direct"},
                    "target": {
                        "argv": [str(tmp_path / "missing-executable")],
                        "cwd": str(tmp_path),
                        "environment": {f"CAPTURE_TEST_{index}": "base" for index in range(32)},
                    },
                    "experiment": {
                        "cases": [
                            {"name": "baseline"},
                            {"name": "candidate", "environment": {"CAPTURE_TEST_32": "new"}},
                        ],
                        "blocks": 1,
                        "seed": 0,
                        "metric": "wall_time_ns",
                        "estimand": "mean_difference",
                        "practical_threshold": 0,
                    },
                },
            )
        assert result.is_error
        assert result.structured_content["code"] == "INVALID_INPUT"
        assert "merged capture environment" in result.structured_content["message"]

    anyio.run(exercise)
