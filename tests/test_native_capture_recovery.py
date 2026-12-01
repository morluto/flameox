from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client
from mcp_types import TextContent

from flameox.canonical import canonical_bytes
from flameox.execution import ExecutionOutcome, ExecutionRequest
from flameox.mcp.server import FlameoxServer
from flameox.providers.capture import build_capture_invocation
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    CoverageCaptureArguments,
    EvidenceSource,
    RequestLimits,
    RuntimeFailure,
)


def _coverage_target(tmp_path: Path) -> CaptureTarget:
    marker = tmp_path / "workload-runs.txt"
    script = tmp_path / "covered.py"
    script.write_text(
        "from pathlib import Path\n"
        f"with Path({str(marker)!r}).open('a') as stream:\n"
        "    stream.write('run\\n')\n"
        "value = sum(range(100))\n"
        "print(value)\n"
    )
    return CaptureTarget(
        argv=[sys.executable, str(script)],
        cwd=str(tmp_path),
        provider_id="coverage",
        capture_arguments={"branch": True, "source": [str(tmp_path)]},
    )


@pytest.mark.process
@pytest.mark.parametrize("extra_bytes", [-1, 0, 1, 256 * 1024])
def test_coverage_admits_capture_and_finalization_capacity_at_their_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_bytes: int
) -> None:
    output_budget = 1024**2
    target = _coverage_target(tmp_path)
    if extra_bytes <= 0:
        target.capture_arguments["source"] = [str(tmp_path), "source,with,commas"]
    invocation = build_capture_invocation(
        provider_id="coverage",
        target_argv=target.argv,
        environment=target.environment,
        arguments=CoverageCaptureArguments.model_validate(target.capture_arguments),
        directory=tmp_path,
        managed_executable=lambda name, _: name,
    )
    support_bytes = sum(len(data) for _, data in invocation.support_files)
    monkeypatch.setattr(
        "flameox.runtime.MAX_SESSION_SCRATCH_BYTES", output_budget + support_bytes + extra_bytes
    )

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            capture = runtime.capture_and_analyze(
                target, "summarize_coverage", limits=RequestLimits(max_output_bytes=output_budget)
            )
            if extra_bytes < 0:
                with pytest.raises(RuntimeFailure) as failure:
                    await capture
                assert failure.value.code == "LIMIT_EXCEEDED"
                assert not (tmp_path / "workload-runs.txt").exists()
                assert not list(runtime.scratch.glob("capture-*"))
            else:
                result = await capture
                assert result["capture"]["outcome"]["status"] == "succeeded"
                if extra_bytes <= 1:
                    assert result["analysis_failure"]["code"] == "LIMIT_EXCEEDED"
                    assert result["inputs"]
                else:
                    assert result.get("analysis_failure") is None
                    assert result["blocks"][0]["values"]["line_count"] == 5
                assert (tmp_path / "workload-runs.txt").read_text() == "run\n"
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(
    included=st.sets(st.integers(0, 2), min_size=1),
    omitted=st.sets(st.integers(0, 2)),
)
@example(included={0, 1, 2}, omitted={1})
def test_coverage_hits_equal_included_files_minus_omissions(
    included: set[int], omitted: set[int]
) -> None:
    async def capture(root: Path) -> None:
        files = [root / name for name in ("one,$HOME.py", "two,$HOME.py", "three.py")]
        for path in files:
            path.write_text("measured = True\n")
        driver = root / "driver.py"
        driver.write_text(
            "import runpy\n" + "".join(f"runpy.run_path({str(p)!r})\n" for p in files)
        )
        runtime = AnalysisRuntime(evidence_directory=root / "evidence")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    provider_id="coverage",
                    cwd=str(root),
                    argv=[sys.executable, str(driver)],
                    capture_arguments={
                        "include": [str(files[i]) for i in sorted(included)],
                        "omit": [str(files[i]) for i in sorted(omitted)],
                    },
                ),
                "summarize_coverage",
            )
        finally:
            runtime.close()
        hits = {(row["file"], row["line_from"]) for row in result["blocks"][1]["rows"]}
        assert hits == {(str(files[i]), 1) for i in included - omitted}

    with TemporaryDirectory() as directory:
        anyio.run(capture, Path(directory).resolve())


@pytest.mark.process
@pytest.mark.parametrize("preserve", [False, True])
def test_native_capture_survives_tight_analysis_limit_and_can_be_reanalyzed(
    tmp_path: Path, preserve: bool
) -> None:
    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        limits = RequestLimits(max_input_bytes=1024, max_input_files=1, timeout_seconds=20)
        try:
            result = await runtime.capture_and_analyze(
                _coverage_target(tmp_path), "summarize_coverage", limits=limits, preserve=preserve
            )

            assert result["analysis_failure"] is not None
            assert result["analysis_failure"]["code"] == "LIMIT_EXCEEDED"
            assert result["analysis_failure"]["details"]["analysis_source_count"] == 1
            assert result["capture"]["outcome"]["status"] == "succeeded"
            assert (tmp_path / "workload-runs.txt").read_text().splitlines() == ["run"]

            preserved = result.get("preserved") or runtime.preserve_evidence(result["analysis_id"])
            resource = runtime.read_evidence_agent_projection(preserved["evidence_id"])
            sources = resource["analysis_sources"]
            assert len(sources) == 1
            assert sources[0]["artifact_selector"]
            native = resource["body"]["artifacts"]
            assert len(native) == 1
            assert native[0]["format"] == "coverage"
            selection = runtime.repository.select_source(preserved["evidence_id"], selector=None)
            payload = selection.members[0][1].path.read_bytes()
            assert len(payload) == native[0]["size_bytes"]
            assert hashlib.sha256(payload).hexdigest() == native[0]["sha256"]

            retried = runtime.analyze(
                "summarize_coverage",
                [EvidenceSource.model_validate(sources[0])],
                {},
            )
            assert retried["analysis_failure"] is None
            assert retried["provider"]["id"] == "coverage.py"
            assert retried["blocks"][0]["values"]["line_count"] >= 1
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@pytest.mark.parametrize("preserve", [False, True])
def test_mcp_native_analysis_failure_is_a_preservable_partial_result(
    tmp_path: Path,
    preserve: bool,
) -> None:
    async def exercise() -> None:
        target = _coverage_target(tmp_path)
        async with Client(
            FlameoxServer(
                evidence_directory=tmp_path / "store",
                limits=RequestLimits(max_input_bytes=1024, max_input_files=1),
            )
        ) as client:
            response = await client.call_tool(
                "capture_and_summarize_coverage",
                {
                    "target": {"argv": target.argv, "cwd": target.cwd},
                    "provider": {"kind": "coverage", **target.capture_arguments},
                    "preserve": preserve,
                },
            )

            assert response.is_error is False
            partial = response.structured_content
            assert partial["status"] == "partial"
            assert partial["analysis_failure"]["code"] == "LIMIT_EXCEEDED"
            assert partial["analysis_id"]
            action = partial["next_action"]
            if preserve:
                preserved = partial["preserved"]
                assert action["kind"] == "call_tool"
                assert action["tool"] == "inspect_evidence"
                assert action["arguments"] == {"evidence_id": preserved["evidence_id"]}
                assert action["then_retry"] == "summarize_coverage"
            else:
                assert action["kind"] == "preserve_then_analyze"
                saved = await client.call_tool("preserve_evidence", action["preserve_arguments"])
                assert saved.is_error is False
                preserved = saved.structured_content
            assert preserved["evidence_id"]
            assert "uri" not in preserved
            inline = response.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == partial
            assert (tmp_path / "workload-runs.txt").read_text().splitlines() == ["run"]

            inspected = await client.call_tool(
                "inspect_evidence", {"evidence_id": preserved["evidence_id"]}
            )
            assert inspected.is_error is False
            projection = inspected.structured_content
            assert len(projection["analysis_sources"]) == 1
            assert projection["body"]["analysis_request"]["failure"]["code"] == "LIMIT_EXCEEDED"

        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as restarted:
            retried = await restarted.call_tool(
                "summarize_coverage", {"sources": projection["analysis_sources"]}
            )
            assert retried.is_error is False
            assert retried.structured_content["analysis_failure"] is None
            assert retried.structured_content["blocks"][0]["values"]["line_count"] >= 1
            assert (tmp_path / "workload-runs.txt").read_text().splitlines() == ["run"]

    anyio.run(exercise)


@pytest.mark.process
@pytest.mark.parametrize("preserve", [False, True])
def test_rejected_sparse_native_artifact_keeps_capture_failure_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preserve: bool
) -> None:
    monkeypatch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_BYTES", 1024)
    workload = tmp_path / "sparse.py"
    workload.write_text(
        "from pathlib import Path\n"
        "import os\n"
        "with Path(os.environ['FLAMEOX_OBSERVATIONS_PATH']).open('wb') as stream:\n"
        "    stream.seek(2048)\n"
        "    stream.write(b'x')\n"
        "print('rejected capture diagnostics')\n"
    )

    async def exercise() -> dict[str, object]:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            response = await client.call_tool(
                "capture_and_summarize_failures",
                {
                    "target": {"argv": [sys.executable, str(workload)], "cwd": str(tmp_path)},
                    "provider": {"kind": "observations"},
                    "limits": {"max_output_bytes": 1024},
                    "preserve": preserve,
                },
            )
            assert not response.is_error
            result = response.structured_content
            assert result["analysis_failure"]["details"]["analysis_source_count"] == 0
            action = result["next_action"]
            assert action["kind"] == "call_tool"
            assert action["then_retry"] is None
            assert "before a new capture" in action["message"]
            preserved = result.get("preserved")
            if preserve:
                assert action["tool"] == "inspect_evidence"
            else:
                assert action["tool"] == "preserve_evidence"
                saved = await client.call_tool(action["tool"], action["arguments"])
                assert not saved.is_error
                preserved = saved.structured_content
            assert preserved is not None
            inspected = await client.call_tool(
                "inspect_evidence", {"evidence_id": preserved["evidence_id"]}
            )
            assert not inspected.is_error
            resource = inspected.structured_content
            assert resource["analysis_sources"] == []
            assert resource["body"]["artifacts"] == []
            return dict(result)

    result = anyio.run(exercise)
    execution = result["capture"]["executions"][0]  # type: ignore[index]
    assert execution["status"] == "failed"
    assert execution["failure_code"] == "LIMIT_EXCEEDED"
    assert execution["limit"]["kind"] == "writable_limit_exceeded"
    assert execution["artifact_rejections"][0]["code"] == "LIMIT_EXCEEDED"
    assert "bundle was discarded" in execution["artifact_rejections"][0]["message"]
    assert execution["console_diagnostics"]["stdout"] == "rejected capture diagnostics\n"
    assert result["analysis_failure"]["code"] == "EXECUTION_FAILURE"  # type: ignore[index]
    assert result["inputs"] == []
    if preserve:
        assert result["preserved"]["evidence_id"]  # type: ignore[index]


@pytest.mark.process
def test_rejected_native_symlink_does_not_delete_external_target(tmp_path: Path) -> None:
    sentinel = tmp_path / "external-sentinel"
    sentinel.mkdir()
    marker = sentinel / "keep.txt"
    marker.write_text("keep me")
    workload = tmp_path / "symlink.py"
    workload.write_text(
        "from pathlib import Path\n"
        "import os\n"
        "output = Path(os.environ['FLAMEOX_OBSERVATIONS_PATH'])\n"
        f"Path({str(marker)!r}).write_text('keep me')\n"
        "output.symlink_to(Path(" + repr(str(sentinel)) + "), target_is_directory=True)\n"
    )

    async def exercise() -> dict[str, object]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, str(workload)],
                    cwd=str(tmp_path),
                    provider_id="observations",
                ),
                "summarize_failures",
                limits=RequestLimits(max_output_bytes=1024),
                preserve=True,
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    execution = result["capture"]["executions"][0]  # type: ignore[index]
    assert execution["failure_code"] == "CAPTURE_ARTIFACT_REJECTED"
    assert execution["artifact_rejections"][0]["code"] == "INVALID_INPUT"
    assert marker.read_text() == "keep me"
    assert result["preserved"]["evidence_id"]  # type: ignore[index]


@pytest.mark.process
@pytest.mark.parametrize(
    ("output_state", "lookup_error", "after_lstat"),
    [
        pytest.param("missing", None, False, id="absent"),
        pytest.param("collected", None, False, id="collected"),
        pytest.param("rejected", errno.EIO, False, id="io"),
        pytest.param("rejected", errno.EACCES, False, id="permission"),
        # Windows has no ESTALE; keep the remaining lookup cases on every platform.
        pytest.param(
            "rejected",
            getattr(errno, "ESTALE", None),
            False,
            id="stale",
            marks=pytest.mark.skipif(
                not hasattr(errno, "ESTALE"), reason="ESTALE is unavailable on this platform"
            ),
        ),
        pytest.param("rejected", errno.EIO, True, id="io-during-hashing"),
    ],
)
@settings(max_examples=3, deadline=None)
@given(label=st.text(alphabet="abc012", min_size=1, max_size=12))
def test_capture_preserves_the_settled_native_output_state(
    output_state: str, lookup_error: int | None, after_lstat: bool, label: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        broker_run = runtime.broker.run
        output: str | None = None

        async def run_and_settle(request: ExecutionRequest) -> ExecutionOutcome:
            nonlocal output
            result = await broker_run(request)
            if lookup_error is not None:
                output_path = request.environment_overrides["FLAMEOX_OBSERVATIONS_PATH"]
                assert json.loads(Path(output_path).read_text())["name"] == label
                output = output_path
            return result

        def fault(probe: Callable[..., os.stat_result]) -> Callable[..., os.stat_result]:
            def lookup(path: object, *args: Any, **kwargs: Any) -> os.stat_result:
                if (
                    output is not None
                    and str(path) == output
                    and (not after_lstat or kwargs.get("follow_symlinks", True))
                ):
                    raise OSError(lookup_error, "capture output metadata unavailable")
                return probe(path, *args, **kwargs)

            return lookup

        async def capture() -> dict[str, Any]:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; from flameox.sdk import observe; "
                        "print(sys.argv[1]); "
                        "sys.argv[2] == 'create' and observe(sys.argv[1])",
                        label,
                        "omit" if output_state == "missing" else "create",
                    ],
                    cwd=str(root),
                    provider_id="observations",
                    console_output="full",
                ),
                "summarize_failures",
                preserve=True,
            )

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.broker, "run", run_and_settle)
                patch.setattr(os, "stat", fault(os.stat))
                if not after_lstat:
                    patch.setattr(os, "lstat", fault(os.lstat))
                result = anyio.run(capture)
            evidence = runtime.read_evidence(result["preserved"]["evidence_id"])
            execution = evidence["body"]["capture_request"]["executions"][0]
            assert execution["returncode"] == 0
            assert execution["status"] == ("succeeded" if output_state == "collected" else "failed")
            roles = {"capture-0001/stdout", "capture-0001/stderr"}
            if output_state == "collected":
                assert execution["failure_code"] is None
                assert execution["missing_artifact_roles"] == []
                assert execution["artifact_rejections"] == []
                assert [item["name"] for item in result["blocks"][1]["rows"]] == [label]
                roles.add("capture-0001/observations")
            elif output_state == "missing":
                assert execution["failure_code"] == "CAPTURE_ARTIFACT_MISSING"
                assert execution["missing_artifact_roles"] == ["observations"]
                assert execution["artifact_rejections"] == []
            else:
                assert execution["failure_code"] == "CAPTURE_ARTIFACT_REJECTED"
                assert execution["missing_artifact_roles"] == []
                assert [
                    (item["role"], item["code"]) for item in execution["artifact_rejections"]
                ] == [("observations", "ARTIFACT_IO_FAILURE")]
            assert {item["role"] for item in evidence["body"]["artifacts"]} == roles
            store = runtime.repository.root / "artifacts" / "sha256"
            consoles = {
                item["role"]: (store / item["sha256"][:2] / item["sha256"] / "payload").read_bytes()
                for item in evidence["body"]["artifacts"]
                if item["role"] in {"capture-0001/stdout", "capture-0001/stderr"}
            }
            assert consoles == {
                "capture-0001/stdout": (label + "\n").encode(),
                "capture-0001/stderr": b"",
            }
            for item in evidence["body"]["artifacts"]:
                if item["role"] in consoles:
                    payload = consoles[item["role"]]
                    assert item["size_bytes"] == len(payload)
                    assert item["sha256"] == hashlib.sha256(payload).hexdigest()
            if output_state == "missing":
                evidence_id = evidence["evidence_id"]
                inventory = root / "store" / "evidence" / "sha256"
                original = inventory / evidence_id[:2] / evidence_id
                absent = ["observations"]
                rejected = {
                    "role": "observations",
                    "code": "ARTIFACT_IO_FAILURE",
                    "message": "Capture output could not be inspected.",
                }
                for missing, rejections, failure_code in (
                    (absent, [rejected], "CAPTURE_ARTIFACT_MISSING"),
                    (absent * 2, [], "CAPTURE_ARTIFACT_MISSING"),
                    ([], [rejected] * 2, "CAPTURE_ARTIFACT_REJECTED"),
                ):
                    execution.update(
                        missing_artifact_roles=missing,
                        artifact_rejections=rejections,
                        failure_code=failure_code,
                    )
                    changed_id = hashlib.sha256(canonical_bytes(evidence["body"])).hexdigest()
                    evidence["evidence_id"] = changed_id
                    changed = inventory / changed_id[:2] / changed_id
                    changed.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(original, changed)
                    (changed / "manifest.json").write_bytes(canonical_bytes(evidence))
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.read_evidence(changed_id)
                    assert failure.value.code == "REPOSITORY_CORRUPTION"
                assert runtime.read_evidence(original.name)["evidence_id"] == evidence_id
        finally:
            runtime.close()


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(
    label=st.text(alphabet="abc012", min_size=1, max_size=12),
    failure=st.sampled_from([errno.EIO, errno.EACCES]),
)
def test_capture_preservation_read_failure_keeps_the_capture_for_retry(
    label: str, failure: int
) -> None:
    from flameox import repository, source_files

    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        workload_runs = root / "runs"
        hash_file = source_files.sha256_file
        failed: list[Path] = []

        def unreadable_once(path: Path, *args: Any, **kwargs: Any) -> tuple[str, int]:
            if not failed:
                failed.append(path)
                raise OSError(failure, "native input became unreadable while saving")
            return hash_file(path, *args, **kwargs)

        async def capture() -> dict[str, Any]:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; from pathlib import Path; from flameox.sdk import observe; "
                        "Path(sys.argv[2]).open('a').write('run\\n'); observe(sys.argv[1])",
                        label,
                        str(workload_runs),
                    ],
                    cwd=str(root),
                    provider_id="observations",
                    console_output="full",
                ),
                "summarize_failures",
                preserve=True,
            )

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(repository, "sha256_file", unreadable_once)
                with pytest.raises(RuntimeFailure) as rejected:
                    anyio.run(capture)
            assert failed
            assert rejected.value.code == "IO_FAILURE"
            analysis_id = rejected.value.details["analysis_id"]
            assert any("Retry publication" in step for step in rejected.value.remediation)
            assert workload_runs.read_text().splitlines() == ["run"]

            preserved = runtime.preserve_evidence(analysis_id)
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["capture_request"]["executions"][0]["status"] == "succeeded"
            assert workload_runs.read_text().splitlines() == ["run"]
        finally:
            runtime.close()


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(label=st.text(alphabet="abc012", min_size=1, max_size=12))
def test_capture_preservation_copy_read_failure_keeps_the_capture_for_retry(label: str) -> None:
    from flameox import repository
    from flameox.source_files import NativeSourceIOError, copy_verified_file

    with TemporaryDirectory() as directory:
        root = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        workload_runs = root / "runs"
        copy_file = copy_verified_file
        failed: list[Path] = []

        def unreadable_once(source: Any, target: Path) -> None:
            if not failed:
                failed.append(target)
                raise NativeSourceIOError("native input became unreadable while copying")
            copy_file(source, target)

        async def capture() -> dict[str, Any]:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; from pathlib import Path; from flameox.sdk import observe; "
                        "Path(sys.argv[2]).open('a').write('run\\n'); observe(sys.argv[1])",
                        label,
                        str(workload_runs),
                    ],
                    cwd=str(root),
                    provider_id="observations",
                    console_output="full",
                ),
                "summarize_failures",
                preserve=True,
            )

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(repository, "copy_verified_file", unreadable_once)
                with pytest.raises(RuntimeFailure) as rejected:
                    anyio.run(capture)
            assert failed
            assert isinstance(rejected.value, NativeSourceIOError)
            assert rejected.value.code == "IO_FAILURE"
            analysis_id = rejected.value.details["analysis_id"]
            assert any("Retry publication" in step for step in rejected.value.remediation)
            assert workload_runs.read_text().splitlines() == ["run"]

            preserved = runtime.preserve_evidence(analysis_id)
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["capture_request"]["executions"][0]["status"] == "succeeded"
            assert workload_runs.read_text().splitlines() == ["run"]
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("conflict", ["missing", "rejected", "unowned", "producer", "oracle-alias"])
@settings(max_examples=3, deadline=None)
@given(label=st.text(alphabet="abc012é", min_size=1, max_size=12))
def test_preserved_native_source_requires_its_recorded_capture_owner(
    conflict: str, label: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)

        async def capture() -> dict[str, Any]:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; from flameox.sdk import observe; observe(sys.argv[1])",
                        label,
                    ],
                    cwd=str(root),
                    provider_id="observations",
                    console_output="full",
                ),
                "summarize_failures",
                preserve=True,
            )

        try:
            result = anyio.run(capture)
            evidence_id = result["preserved"]["evidence_id"]
            manifest = runtime.read_evidence(evidence_id)
            body = manifest["body"]
            (execution,) = body["capture_request"]["executions"]
            assert execution["status"] == "succeeded"
            (source,) = [
                item
                for item in body["source_layout"]["sources"]
                if item["format"] == "observations"
            ]
            assert source["role"] == "capture-0001/observations"
            match conflict:
                case "missing":
                    execution.update(
                        status="failed",
                        failure_code="CAPTURE_ARTIFACT_MISSING",
                        missing_artifact_roles=["observations"],
                    )
                case "rejected":
                    execution.update(
                        status="failed",
                        failure_code="CAPTURE_ARTIFACT_REJECTED",
                        artifact_rejections=[
                            {
                                "role": "observations",
                                "code": "ARTIFACT_IO_FAILURE",
                                "message": "Native output could not be inspected.",
                            }
                        ],
                    )
                case "oracle-alias":
                    # Hide missing native output behind an oracle console name. This execution
                    # has no oracle, so no stream receipt can back the renamed source.
                    execution.update(
                        status="failed",
                        failure_code="CAPTURE_ARTIFACT_MISSING",
                        missing_artifact_roles=["observations"],
                    )
                    source["role"] = "capture-0001/oracle_stdout"
                    for index in source["artifact_indices"]:
                        body["artifacts"][index]["role"] = source["role"]
                case "unowned":
                    source["role"] = "capture-0002/observations"
                    for index in source["artifact_indices"]:
                        body["artifacts"][index]["role"] = source["role"]
                case "producer":
                    source["producer"] = "different-producer"
                    for index in source["artifact_indices"]:
                        body["artifacts"][index]["producer"] = source["producer"]
                    body["analysis_request"]["inputs"][0]["producer"] = source["producer"]

            corrupt_id = hashlib.sha256(canonical_bytes(body)).hexdigest()
            manifest["evidence_id"] = corrupt_id
            inventory = store / "evidence" / "sha256"
            original = inventory / evidence_id[:2] / evidence_id
            changed = inventory / corrupt_id[:2] / corrupt_id
            changed.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(original, changed)
            (changed / "manifest.json").write_bytes(canonical_bytes(manifest))
            with pytest.raises(RuntimeFailure) as failure:
                runtime.read_evidence(corrupt_id)
            assert failure.value.code == "REPOSITORY_CORRUPTION"
            assert runtime.read_evidence(evidence_id)["evidence_id"] == evidence_id
        finally:
            runtime.close()
