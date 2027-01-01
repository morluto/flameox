from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import json5
import pytest
from click import unstyle
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from mcp_types import TextContent

from flameox.repository import EvidenceRepository

pytestmark = [pytest.mark.e2e, pytest.mark.process]


def run_cli(
    store: Path, *argv: str, exit_code: int = 0, environment: dict[str, str] | None = None
) -> dict[str, Any]:
    result = subprocess.run(
        [str(Path(sys.executable).with_name("flameox")), *argv],
        env={**os.environ, "FLAMEOX_DATA_DIR": str(store), **(environment or {})},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    payload: dict[str, Any] = json.loads(result.stdout)
    return payload


@pytest.mark.parametrize("rescue", [False, True], ids=["original-path", "rescued-evidence"])
@settings(max_examples=2, deadline=None)
@given(size=st.integers(1, 100), tail=st.integers(1, 100))
@example(size=100, tail=4)
def test_analyze_resumes_in_a_fresh_cli_from_the_emitted_handoff(
    rescue: bool, size: int, tail: int
) -> None:
    with TemporaryDirectory() as directory:
        _resume_preview(Path(directory).resolve(), rescue, size, min(tail, size))


def _resume_preview(tmp_path: Path, rescue: bool, size: int, tail: int) -> None:
    store = tmp_path / "configured"
    store.mkdir()
    marker = store / "unrelated"
    marker.write_text("keep")
    artifact = tmp_path / "rows λ.json"
    artifact.write_text(json.dumps([{"value": value} for value in range(size + tail)]))
    destination = tmp_path / "rescue"
    first = run_cli(
        store,
        "analyze",
        "preview_artifact",
        str(artifact),
        "--limits",
        json.dumps({"max_rows": float(size)}),
        *(["--rescue-to", str(destination)] if rescue else []),
    )

    assert "analysis_id" not in first
    assert [row["value"] for row in first["blocks"][1]["rows"]] == list(range(size))
    handoff = first["next_page"]
    assert handoff["command"] == "flameox"
    if rescue:
        assert first["rescued"]["rescue_destination"] == str(destination)
        assert handoff["environment"] == {"FLAMEOX_DATA_DIR": str(destination)}
        evidence_id = first["rescued"]["evidence_id"]
        assert evidence_id in handoff["argv"]
        artifact.unlink()
        manifest = run_cli(
            store, "evidence", "show", evidence_id, environment=handoff["environment"]
        )
        assert manifest["body"]["operation"] == "preview_artifact"

    second = run_cli(store, *handoff["argv"], environment=handoff.get("environment"))
    assert [row["value"] for row in second["blocks"][1]["rows"]] == list(range(size, size + tail))
    assert second["continuation"] is None
    assert marker.read_text() == "keep"


def test_invalid_cli_arguments_use_safe_typed_diagnostics(tmp_path: Path) -> None:
    store = tmp_path / "evidence"
    artifact = tmp_path / "input.txt"
    artifact.write_text("one\n")
    executable = str(Path(sys.executable).with_name("flameox"))
    environment = {**os.environ, "FLAMEOX_DATA_DIR": str(store)}

    invalid = subprocess.run(
        [
            executable,
            "analyze",
            "preview_artifact",
            str(artifact),
            "--arguments",
            '{"secret_field":"PRIVATE-CLI-INPUT"}',
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert invalid.returncode == 1
    assert invalid.stdout == ""
    failure = json.loads(invalid.stderr)
    assert failure["code"] == "INVALID_INPUT"
    assert failure["field_path"] == ["secret_field"]
    assert failure["details"]["error_type"] == "extra_forbidden"
    assert "PRIVATE-CLI-INPUT" not in invalid.stderr
    assert "input_value" not in invalid.stderr
    assert "errors.pydantic.dev" not in invalid.stderr

    obsolete = subprocess.run(
        [executable, "analyze", "artifact.preview", str(artifact)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert obsolete.returncode == 1
    assert json.loads(obsolete.stderr)["code"] == "UNKNOWN_OPERATION"

    marker = tmp_path / "started"
    experiment = (
        '{"cases":[{"name":"base"},{"name":"candidate"}],"blocks":1,"seed":1,'
        '"metric":"wall_time_ns","estimand":"mean_difference","practical_threshold":1e999}'
    )
    for provider, options, field in (
        ("direct", ["--experiment", experiment], "practical_threshold"),
        ("direct", ["--analysis-arguments", '{"text_fragment_chars":"2"}'], "text_fragment_chars"),
        ("direct", ["--limits", '{"max_rows":true}'], "max_rows"),
        ("direct", ["--workload-budget", '{"timeout_seconds":true}'], "timeout_seconds"),
        (
            "py-spy",
            ["--operation", "rank_cpu_hotspots", "--capture-arguments", '{"native":1}'],
            "native",
        ),
        (
            "py-spy",
            ["--operation", "rank_cpu_hotspots", "--capture-arguments", '{"subprocesses":"false"}'],
            "subprocesses",
        ),
    ):
        invalid_capture = subprocess.run(
            [
                executable,
                "capture",
                "--provider",
                provider,
                "--cwd",
                str(tmp_path),
                *options,
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert invalid_capture.returncode == 1
        assert json.loads(invalid_capture.stderr)["field_path"] == [field]
        assert not marker.exists()

    for invalid_json in (
        "{bad",
        '{"unused":' + "[" * 10_000 + "0" + "]" * 10_000 + "}",
        '{"unused":' + "9" * 5_000 + "}",
    ):
        malformed = subprocess.run(
            [executable, "analyze", "preview_artifact", str(artifact), "--arguments", invalid_json],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert malformed.returncode == 2
        assert malformed.stdout == ""
        assert "Usage: flameox analyze" in unstyle(malformed.stderr)
        assert "invalid JSON" in unstyle(malformed.stderr)
        assert "Traceback" not in unstyle(malformed.stderr)

    continuation = base64.urlsafe_b64encode(b"[" * 10_000 + b"0" + b"]" * 10_000).decode()
    malformed_token = subprocess.run(
        [executable, "analyze", "preview_artifact", str(artifact), "--continuation", continuation],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert malformed_token.returncode == 1
    assert json.loads(malformed_token.stderr)["code"] == "INVALID_INPUT"
    assert "Traceback" not in malformed_token.stderr


@pytest.mark.parametrize(
    "mode",
    [
        "line_comment",
        "block_comment",
        "duplicate_json",
        "duplicate_section",
        "duplicate_entry",
        "nested_json",
        "nested_jsonc",
    ],
)
def test_installed_setup_preserves_comments_and_rejects_ambiguous_configuration(
    tmp_path: Path, mode: str
) -> None:
    client = "cursor" if mode in {"nested_json", "duplicate_json"} else "opencode"
    relative = ".cursor/mcp.json" if client == "cursor" else ".config/opencode/opencode.jsonc"
    config = tmp_path / relative
    config.parent.mkdir(parents=True)
    source = {
        "line_comment": '{"enabled":true// keep this comment\n}',
        "block_comment": '{"enabled":true/* keep this comment */}',
        "duplicate_json": '{"mcpServers":{"important":{"command":"keep"}},"mcpServers":{}}',
        "duplicate_section": '{"mcp":{},"mcp":{}}',
        "duplicate_entry": '{"mcp":{"flameox":{},"flameox":{}}}',
        "nested_json": "[" * 10_000 + "0" + "]" * 10_000,
        "nested_jsonc": "[" * 10_000 + "0" + "]" * 10_000,
    }[mode]
    config.write_text(source)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = Path(sys.executable).with_name("flameox")
    uvx = bin_dir / "uvx"
    uvx.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "offset = sys.argv.index('--from') + 2\n"
        "forwarded = sys.argv[offset + 1:]\n"
        "if sys.argv[offset] == 'python':\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *forwarded])\n"
        f"os.execv({str(cli)!r}, [{str(cli)!r}, *forwarded])\n"
    )
    uvx.chmod(0o755)
    environment = {**os.environ, "HOME": str(tmp_path), "NO_COLOR": "1", "PATH": str(bin_dir)}
    command = [
        str(Path(sys.executable).with_name("flameox")),
        "setup",
        "--client",
        client,
        "--yes",
        "--json",
    ]
    result = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=30, check=False
    )
    if mode not in {"line_comment", "block_comment"}:
        assert result.returncode == 2
        assert "Could not read" in result.stderr
        assert "Traceback" not in result.stderr
        assert config.read_text() == source
        return
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["clients"][0]["status"] == "created"
    updated = config.read_text()
    document = json5.loads(updated)
    assert document["enabled"] is True
    assert "keep this comment" in updated
    assert document["mcp"]["flameox"]["command"][-3:] == ["flameox", "mcp", "serve"]
    repeated = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=30, check=False
    )
    assert repeated.returncode == 0, repeated.stderr
    assert json.loads(repeated.stdout)["clients"][0]["status"] == "already_current"
    assert config.read_text() == updated


def test_capture_preserve_restart_and_replay_native_evidence(tmp_path: Path) -> None:
    store = tmp_path / "evidence"
    preview = run_cli(
        store,
        "capture",
        "--provider",
        "direct",
        "--cwd",
        str(tmp_path),
        "--",
        sys.executable,
        "-c",
        "print('ephemeral')",
    )
    assert preview["blocks"][1]["rows"][0]["text"] == "ephemeral"
    assert not store.exists()

    captured = run_cli(
        store,
        "capture",
        "--provider",
        "direct",
        "--cwd",
        str(tmp_path),
        "--limits",
        '{"max_rows":1}',
        "--preserve",
        "--",
        sys.executable,
        "-c",
        "print('first'); print('second')",
    )
    evidence_id = captured["preserved"]["evidence_id"]
    assert captured["capture"]["executions"][0]["status"] == "succeeded"
    assert captured["blocks"][1]["rows"][0]["text"] == "first"
    assert "analysis_id" not in captured
    assert evidence_id in captured["next_page"]["argv"]

    # Every call starts a fresh installed CLI process; no session handle can survive.
    resumed = run_cli(store, *captured["next_page"]["argv"])
    assert resumed["blocks"][1]["rows"][0]["text"] == "second"
    manifest = run_cli(store, "evidence", "show", evidence_id)
    assert manifest["evidence_id"] == evidence_id
    assert manifest["body"]["operation"] == "preview_artifact"
    native = b"first\nsecond\n"
    digest = hashlib.sha256(native).hexdigest()
    assert (store / "artifacts" / "sha256" / digest[:2] / digest / "payload").read_bytes() == native

    episode_ids = [evidence_id]
    for _ in range(2):
        replay = run_cli(
            store, "analyze", "preview_artifact", "--evidence", evidence_id, "--preserve"
        )
        assert [row["text"] for row in replay["blocks"][1]["rows"]] == ["first", "second"]
        episode_ids.append(replay["preserved"]["evidence_id"])

    argv = [
        "evidence",
        "query",
        "--operation",
        "preview_artifact",
        "--provider",
        captured["provider"]["id"],
        "--input-sha256",
        digest,
        "--limit",
        "1",
    ]
    for index, expected_id in enumerate(sorted(episode_ids), 1):
        page = run_cli(store, *argv)
        assert [item["evidence_id"] for item in page["evidence"]] == [expected_id]
        if index < len(episode_ids):
            handoff = page["next_page"]
            assert handoff["command"] == "flameox"
            argv = handoff["argv"]
        else:
            assert page["continuation"] is None
            assert page.get("next_page") is None


def test_failed_capture_preserves_native_output_across_restart(tmp_path: Path) -> None:
    store = tmp_path / "evidence"
    captured = run_cli(
        store,
        "capture",
        "--provider",
        "direct",
        "--cwd",
        str(tmp_path),
        "--preserve",
        "--",
        sys.executable,
        "-c",
        "print('partial result'); raise SystemExit(7)",
        exit_code=1,
    )
    evidence_id = captured["preserved"]["evidence_id"]
    assert captured["capture"]["executions"][0]["status"] == "failed"
    manifest = run_cli(store, "evidence", "show", evidence_id)
    execution = manifest["body"]["capture_request"]["executions"][0]
    assert execution["status"] == "failed"
    assert execution["returncode"] == execution["workload_returncode"] == 7
    assert execution["returncode_scope"] == "workload"
    replay = run_cli(store, "analyze", "preview_artifact", "--evidence", evidence_id)
    assert replay["blocks"][1]["rows"][0]["text"] == "partial result"


def test_native_coverage_capture_survives_cli_to_mcp_handoff(tmp_path: Path) -> None:
    store = tmp_path / "evidence"
    source_dir = tmp_path / "source,$HOME"
    source_dir.mkdir()
    script = source_dir / "work,load.py"
    script.write_text(
        "def double(value):\n    return value * 2\n\n"
        "assert double(3) == 6\nprint('semantic oracle passed')\n"
    )
    hostile_config = "[run]\nomit = *\n"
    (tmp_path / ".coveragerc").write_text(hostile_config)
    captured = run_cli(
        store,
        "capture",
        "--provider",
        "coverage",
        "--operation",
        "summarize_coverage",
        "--cwd",
        str(tmp_path),
        "--capture-arguments",
        json.dumps({"branch": True, "source": [str(source_dir)]}),
        "--preserve",
        "--",
        sys.executable,
        str(script),
    )
    evidence_id = captured["preserved"]["evidence_id"]
    assert captured["capture"]["executions"][0]["status"] == "succeeded"
    assert captured["provider"]["id"] == "coverage.py"
    assert captured["blocks"][0]["values"]["line_count"] == 4
    assert captured["blocks"][0]["values"]["arc_count"] > 0
    assert not (tmp_path / ".coverage").exists()
    assert (tmp_path / ".coveragerc").read_text() == hostile_config

    async def replay_over_stdio() -> None:
        parameters = StdioServerParameters(
            command=str(Path(sys.executable).with_name("flameox")),
            args=["mcp", "serve"],
            cwd=tmp_path,
            env={"FLAMEOX_DATA_DIR": str(store)},
        )
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            inspected = await session.call_tool("inspect_evidence", {"evidence_id": evidence_id})
            await session.validate_tool_result("inspect_evidence", inspected)
            assert inspected.is_error is False
            content = inspected.content[0]
            assert isinstance(content, TextContent)
            projection = json.loads(content.text)
            assert str(tmp_path) not in content.text
            assert "capture_argv" not in content.text
            replay = await session.call_tool(
                "summarize_coverage",
                {"sources": projection["analysis_sources"]},
            )
            assert replay.is_error is False
            assert replay.structured_content is not None
            assert replay.structured_content["blocks"] == captured["blocks"]
            await session.validate_tool_result("summarize_coverage", replay)

    anyio.run(replay_over_stdio)


@pytest.mark.parametrize("profile_kind", ["cpu", "heap"])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_node_fork_capture_and_saved_reanalysis_never_rerun_workload(
    tmp_path: Path, profile_kind: str, exit_code: int
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for native profile capture")
    store = tmp_path / "evidence"
    marker = tmp_path / "workload-runs"
    workload = tmp_path / "workload.js"
    workload.write_text(
        "const fs = require('node:fs');\n"
        "function childOnlyHotspot() {\n"
        "  const end = Date.now() + 100;\n"
        "  let total = 0;\n"
        "  while (Date.now() < end) total += Math.sqrt(total + 1);\n"
        "  return Array.from({length: 50000}, (_, value) => ({value, total}));\n"
        "}\n"
        "function parentOnlyHotspot() {\n"
        "  const end = Date.now() + 100;\n"
        "  let total = 0;\n"
        "  while (Date.now() < end) total += Math.sqrt(total + 1);\n"
        "  return Array.from({length: 50000}, (_, value) => ({value, total}));\n"
        "}\n"
        "if (process.argv[2] === 'child') {\n"
        "  global.retained = childOnlyHotspot();\n"
        "} else {\n"
        f"  fs.appendFileSync({json.dumps(str(marker))}, 'run\\n');\n"
        "  require('node:child_process').fork(__filename, ['child']).on('exit', code => {\n"
        "    if (code !== 0) throw new Error('child failed');\n"
        "    global.retained = parentOnlyHotspot();\n"
        f"    process.exitCode = {exit_code};\n"
        "  });\n"
        "}\n"
    )
    operation = "rank_cpu_hotspots" if profile_kind == "cpu" else "rank_allocation_hotspots"
    capture_tool = f"capture_and_{operation}"
    node_arguments = ["--heap-prof-interval=16384"] if profile_kind == "heap" else []

    async def exercise() -> tuple[str, list[dict[str, Any]]]:
        parameters = StdioServerParameters(
            command=str(Path(sys.executable).with_name("flameox")),
            args=["mcp", "serve"],
            cwd=tmp_path,
            env={"FLAMEOX_DATA_DIR": str(store)},
        )
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            capture_arguments = {
                "target": {"argv": [node, *node_arguments, str(workload)], "cwd": str(tmp_path)},
                "provider": {"kind": f"node-{profile_kind}-profile"},
                "preserve": True,
            }
            if profile_kind == "cpu" and exit_code == 0:
                rejected_capture = await session.call_tool(
                    capture_tool, {**capture_arguments, "metric": "self_time_seconds"}
                )
                assert rejected_capture.is_error is True
                assert rejected_capture.structured_content is not None
                assert rejected_capture.structured_content["code"] == "INVALID_INPUT"
                assert not marker.exists()

            captured = await session.call_tool(capture_tool, capture_arguments)
            await session.validate_tool_result(capture_tool, captured)
            assert captured.is_error is False
            assert captured.structured_content is not None
            payload = captured.structured_content
            assert payload["provider"]["id"] == f"v8-{profile_kind}-profile"
            assert payload["blocks"][0]["values"]["sample_count"] > 0
            execution = payload["capture"]["executions"][0]
            assert execution["status"] == ("succeeded" if exit_code == 0 else "failed")
            rows = payload["blocks"][1]["rows"]
            assert {"parentOnlyHotspot", "childOnlyHotspot"} <= {row["function"] for row in rows}
            assert len({row["artifact_id"] for row in rows}) == 2
            inline = captured.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == payload
            assert marker.read_text() == "run\n"
            evidence_id = payload["preserved"]["evidence_id"]
            inspected = await session.call_tool("inspect_evidence", {"evidence_id": evidence_id})
            assert inspected.structured_content is not None
            sources = inspected.structured_content["analysis_sources"]
            assert len(sources) == 2
            if profile_kind == "cpu" and exit_code == 0:
                rejected_analysis = await session.call_tool(
                    operation, {"sources": sources, "metric": "self_time_seconds"}
                )
                assert rejected_analysis.is_error is True
                assert rejected_analysis.structured_content is not None
                assert rejected_analysis.structured_content["code"] == "INVALID_INPUT"
                assert marker.read_text() == "run\n"

            replayed = await session.call_tool(operation, {"sources": sources})
            await session.validate_tool_result(operation, replayed)
            assert replayed.is_error is False
            assert replayed.structured_content is not None
            assert replayed.structured_content["blocks"] == payload["blocks"]
            assert marker.read_text() == "run\n"
            return evidence_id, payload["blocks"]

    evidence_id, blocks = anyio.run(exercise)
    restarted = run_cli(store, "analyze", operation, "--evidence", evidence_id)
    assert restarted["blocks"] == blocks
    assert marker.read_text() == "run\n"


def test_distributed_steps_preserve_and_resume_across_cli_and_stdio(tmp_path: Path) -> None:
    store = tmp_path / "evidence"
    operation = "inspect_distributed_steps"
    paths = [tmp_path / "zero.json", tmp_path / "one.json"]
    for rank, path in enumerate(paths):
        events = [
            {"name": f"ProfilerStep#{i}", "cat": "user_annotation", "ph": "X", "ts": i, "dur": 1}
            for i in range(2 - rank)
        ]
        path.write_text(
            json.dumps(
                {
                    "distributed_run_id": "distributed-test",
                    "distributedInfo": {"rank": rank, "world_size": 2},
                    "traceEvents": events,
                }
            )
        )
    page = run_cli(
        store,
        "analyze",
        operation,
        *map(str, paths),
        "--format",
        "pytorch",
        "--limits",
        '{"max_rows":1}',
        "--preserve",
    )
    assert page["blocks"][0]["values"]["steps_missing_ranks"] == 1
    assert page["blocks"][1]["rows"][0]["missing_ranks"] == []
    for path in paths:
        path.unlink()
    continued = run_cli(store, *page["next_page"]["argv"])
    assert continued["blocks"][1]["rows"][0]["missing_ranks"] == [1]
    assert not continued["coverage"]["complete"]
    assert continued["continuation"] is None

    async def exercise() -> None:
        parameters = StdioServerParameters(
            command=str(Path(sys.executable).with_name("flameox")),
            args=["mcp", "serve"],
            cwd=tmp_path,
            env={"FLAMEOX_DATA_DIR": str(store)},
        )
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            detail = await session.call_tool(
                "inspect_evidence", {"evidence_id": page["preserved"]["evidence_id"]}
            )
            assert detail.structured_content is not None
            sources = detail.structured_content["analysis_sources"]
            duplicate = await session.call_tool(operation, {"sources": [sources[0], sources[0]]})
            await session.validate_tool_result(operation, duplicate)
            assert duplicate.is_error and duplicate.structured_content is not None
            assert duplicate.structured_content["code"] == "INVALID_INPUT"
            first = await session.call_tool(operation, {"sources": sources, "page_size": 1})
            await session.validate_tool_result(operation, first)
            assert not first.is_error and first.structured_content is not None
            assert first.structured_content["blocks"] == page["blocks"]
            resume = first.structured_content["next_page"]
            second = await session.call_tool(resume["tool"], resume["arguments"])
            await session.validate_tool_result(operation, second)
            assert not second.is_error and second.structured_content is not None
            assert second.structured_content["blocks"] == continued["blocks"]

    anyio.run(exercise)


@pytest.mark.optional
@pytest.mark.requires_torch
@pytest.mark.parametrize("finish_schedule", [True, False], ids=["completed", "early_exit"])
def test_torch_cpu_capture_replays_all_trace_projections_without_rerunning(
    tmp_path: Path, finish_schedule: bool
) -> None:
    binary = (
        os.environ.get("FLAMEOX_TRACE_PROCESSOR")
        or shutil.which("trace_processor_shell")
        or shutil.which("trace_processor")
    )
    if binary is None:
        pytest.skip("A local Perfetto Trace Processor executable is required")
    store = tmp_path / "evidence"
    marker = tmp_path / "workload-runs"
    workload = tmp_path / "torch_workload.py"
    workload.write_text(
        "import os\nos.environ['CUDA_VISIBLE_DEVICES'] = '-1'\n"
        "import torch\n"
        "from pathlib import Path\n"
        "from flameox.sdk import torch_profiler\n"
        f"with Path({str(marker)!r}).open('a') as stream: stream.write('run\\n')\n"
        "left = torch.rand((64, 64))\nright = torch.rand((64, 64))\n"
        "with torch_profiler() as session:\n"
        "    for _ in range(2):\n"
        "        with session.phase('multiply'):\n"
        "            result = left @ right\n"
        "        session.step()\n"
    )

    async def exercise() -> None:
        parameters = StdioServerParameters(
            command=str(Path(sys.executable).with_name("flameox")),
            args=["mcp", "serve"],
            cwd=tmp_path,
            env={"FLAMEOX_DATA_DIR": str(store), "FLAMEOX_TRACE_PROCESSOR": binary},
        )
        async with stdio_client(parameters) as streams, ClientSession(*streams) as session:
            await session.initialize()
            captured = await session.call_tool(
                "capture_and_summarize_pytorch_trace",
                {
                    "target": {"argv": [sys.executable, str(workload)], "cwd": str(tmp_path)},
                    "provider": {
                        "kind": "torch-profiler",
                        "activities": ["cuda_if_available"] if finish_schedule else ["cpu"],
                        "active": 1 if finish_schedule else 2,
                        "record_shapes": True,
                    },
                    "preserve": True,
                },
            )
            await session.validate_tool_result("capture_and_summarize_pytorch_trace", captured)
            assert not captured.is_error
            assert captured.structured_content is not None
            payload = captured.structured_content
            assert payload["status"] == ("complete" if finish_schedule else "partial")
            assert payload["capture"]["workload_status"] == (
                "succeeded" if finish_schedule else "failed"
            )
            assert any(row["name"] == "aten::mm" for row in payload["blocks"][1]["rows"])
            inspected = await session.call_tool(
                "inspect_evidence", {"evidence_id": payload["preserved"]["evidence_id"]}
            )
            assert inspected.structured_content is not None
            source = inspected.structured_content["analysis_sources"][0]
            native = EvidenceRepository(store, "reader").select_source(
                source["evidence_id"], selector=source["artifact_selector"]
            )
            trace = json.loads(native.members[0][1].path.read_bytes())
            mm = next(event for event in trace["traceEvents"] if event["name"] == "aten::mm")
            assert mm["args"]["Input Dims"] == [[64, 64], [64, 64]]
            for tool in (
                "summarize_trace",
                "inspect_trace_call_graph",
                "summarize_pytorch_trace",
                "inspect_trace_window",
            ):
                arguments = {"sources": inspected.structured_content["analysis_sources"]}
                if tool == "inspect_trace_window":
                    arguments.update(start_ns=0, end_ns=2**53 - 1)
                replayed = await session.call_tool(tool, arguments)
                await session.validate_tool_result(tool, replayed)
                assert not replayed.is_error
                assert replayed.structured_content is not None
                assert replayed.structured_content["blocks"][1]["rows"]
                if tool == "summarize_pytorch_trace":
                    assert replayed.structured_content["blocks"] == payload["blocks"]
                    multiply = next(
                        row
                        for row in replayed.structured_content["blocks"][1]["rows"]
                        if row["name"] == "aten::mm"
                    )
                    assert multiply["input_shapes"] is None
                    assert multiply["input_shapes_status"] == "indexed_only"
                assert marker.read_text() == "run\n"

    anyio.run(exercise)
