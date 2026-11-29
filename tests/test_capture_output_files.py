from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.canonical import canonical_bytes
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    ExperimentCase,
    ExperimentDesign,
    RequestLimits,
    RuntimeFailure,
    WorkloadBudget,
)


def _experiment(oracle: list[str]) -> ExperimentDesign:
    return ExperimentDesign(
        cases=[ExperimentCase(name="baseline"), ExperimentCase(name="candidate")],
        blocks=1,
        seed=7,
        metric="wall_time_ns",
        estimand="median_difference",
        practical_threshold=0,
        semantic_oracle=oracle,
    )


def _preserved_data_files(runtime: AnalysisRuntime, evidence_id: str) -> dict[str, Path]:
    manifest = runtime.read_evidence(evidence_id)
    bundle = runtime.repository.root / "artifacts" / "sha256"
    return {
        artifact["role"]: bundle / artifact["sha256"][:2] / artifact["sha256"] / "payload"
        for artifact in manifest["body"]["artifacts"]
    }


@pytest.mark.process
def test_semantic_oracle_reads_full_capture_and_preserves_its_large_logs(tmp_path: Path) -> None:
    oracle_stdout = b"oracle-out-" * 8_000
    oracle_stderr = b"oracle-err-" * 8_000
    oracle = [
        sys.executable,
        "-c",
        (
            "import os, pathlib, sys; "
            "assert pathlib.Path(os.environ['FLAMEOX_CAPTURE_STDOUT']).read_bytes() "
            "== b'out-' * 40000; "
            "assert pathlib.Path(os.environ['FLAMEOX_CAPTURE_STDERR']).read_bytes() "
            "== b'err-' * 40000; "
            "os.write(1, b'oracle-out-' * 8000); os.write(2, b'oracle-err-' * 8000)"
        ),
    ]

    async def exercise() -> str:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import os; os.write(1, b'out-' * 40000); os.write(2, b'err-' * 40000)",
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                    console_output="full",
                ),
                "preview_artifact",
                experiment=_experiment(oracle),
                limits=RequestLimits(max_output_bytes=1_000_000),
                preserve=True,
            )
            execution = result["capture"]["executions"][0]
            assert execution["status"] == "succeeded"
            assert execution["semantic_oracle"]["status"] == "passed"
            assert execution["semantic_oracle"]["output_streams"] == {
                "stdout_bytes": len(oracle_stdout),
                "stderr_bytes": len(oracle_stderr),
                "stdout_complete": True,
                "stderr_complete": True,
                "io_error": False,
            }
            return str(result["preserved"]["evidence_id"])
        finally:
            runtime.close()

    evidence_id = anyio.run(exercise)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        files = _preserved_data_files(reopened, evidence_id)
        contents = [path.read_bytes() for path in files.values()]
        assert oracle_stdout in contents
        assert oracle_stderr in contents
    finally:
        reopened.close()


@pytest.mark.process
@pytest.mark.parametrize("failure", ["timeout", "output_limit"])
def test_capture_failure_preserves_stream_prefix_and_marks_sink_incomplete(
    tmp_path: Path, failure: str
) -> None:
    async def exercise() -> tuple[str, bytes]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        prefix = b"prefix-" * 20_000 if failure == "timeout" else b"x" * 100_000
        try:
            code = (
                "import os, time; os.write(1, b'prefix-' * 20000); time.sleep(5)"
                if failure == "timeout"
                else "import os; os.write(1, b'x' * 200000)"
            )
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", code],
                    cwd=str(tmp_path),
                    provider_id="direct",
                    budget=WorkloadBudget(timeout_seconds=0.2 if failure == "timeout" else 10),
                ),
                "preview_artifact",
                limits=RequestLimits(
                    max_output_bytes=len(prefix) if failure == "output_limit" else 1_000_000,
                ),
                preserve=True,
            )
            execution = result["capture"]["executions"][0]
            assert execution["status"] == "failed"
            assert execution["failure_code"] == (
                "EXECUTION_TIMEOUT" if failure == "timeout" else "LIMIT_EXCEEDED"
            )
            streams = execution["output_streams"]
            retained = streams["stdout_bytes"]
            if failure == "output_limit":
                assert retained == len(prefix)
            else:
                # A deadline can interrupt collection partway through a write.
                # Verify the exact retained prefix after reopening, not bytes
                # the workload intended to emit before the deadline.
                assert 0 <= retained <= len(prefix)
            assert streams["stdout_complete"] is False
            assert streams["stderr_complete"] is False
            return result["preserved"]["evidence_id"], prefix[:retained]
        finally:
            runtime.close()

    evidence_id, prefix = anyio.run(exercise)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    try:
        files = _preserved_data_files(reopened, evidence_id)
        assert files["capture-0001/stdout"].read_bytes() == prefix
    finally:
        reopened.close()


@pytest.mark.process
@pytest.mark.parametrize(
    "corruption",
    [
        "workload_size",
        "oracle_size",
        "excerpt_limit",
        "excerpt_text",
        "missing_workload_receipt",
        "missing_oracle_receipt",
        "missing_oracle",
        "orphan_workload",
        "orphan_oracle",
    ],
)
@settings(max_examples=3, deadline=None)
@given(prefix_length=st.integers(0, 16))
def test_persisted_console_receipts_match_native_bytes(corruption: str, prefix_length: int) -> None:
    async def exercise(root: Path) -> None:
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        prefix = "q" * prefix_length
        native = prefix.encode() + bytes.fromhex("c3a9 f09f92")
        command = [
            sys.executable,
            "-c",
            f"import os; os.write(1, {native!r}); os.write(2, b'err')",
        ]
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=command,
                    cwd=str(root),
                    provider_id="direct",
                    console_output="diagnostics" if corruption.startswith("excerpt") else "full",
                ),
                "preview_artifact",
                experiment=_experiment(command),
                preserve=True,
            )
            saved = result["preserved"]["evidence_id"]
            manifest = runtime.read_evidence(saved)
            body = manifest["body"]
            executions = body["capture_request"]["executions"]
            execution = executions[-1]
            oracle = execution["semantic_oracle"]
            if corruption == "workload_size":
                execution["output_streams"]["stdout_bytes"] += 1
            elif corruption == "oracle_size":
                oracle["output_streams"]["stderr_bytes"] += 1
            elif corruption == "missing_workload_receipt":
                execution["output_streams"] = None
            elif corruption == "missing_oracle_receipt":
                oracle["output_streams"] = None
            elif corruption == "missing_oracle":
                execution.update(
                    semantic_oracle=None, status="failed", failure_code="EXECUTION_FAILURE"
                )
            elif corruption.startswith("orphan_"):
                receipt = oracle if corruption.endswith("oracle") else execution
                receipt["output_streams"] = None
                stream_prefix = "oracle_" if receipt is oracle else ""
                attempt = len(executions)
                for source in (*body["source_layout"]["sources"], *body["artifacts"]):
                    for stream in ("stdout", "stderr"):
                        suffix = stream_prefix + stream
                        if source["role"] == f"capture-{attempt:04d}/{suffix}":
                            source["role"] = f"capture-{attempt + 1:04d}/{suffix}"
            else:
                diagnostics = oracle["console_diagnostics"]
                assert diagnostics["stdout"] == prefix + "é�"
                assert diagnostics["stdout_retained_bytes"] == len(native)
                if corruption == "excerpt_text":
                    diagnostics["stdout"] = prefix + "é"
                else:
                    diagnostics.update(
                        stdout="�" * 4096, stdout_observed_bytes=4097, stdout_retained_bytes=4097
                    )

            changed_id = hashlib.sha256(canonical_bytes(body)).hexdigest()
            manifest["evidence_id"] = changed_id
            inventory = store / "evidence" / "sha256"
            changed = inventory / changed_id[:2] / changed_id
            changed.parent.mkdir(exist_ok=True)
            (inventory / saved[:2] / saved).rename(changed)
            (changed / "manifest.json").write_bytes(canonical_bytes(manifest))

            with pytest.raises(RuntimeFailure) as query:
                runtime.query_evidence()
            with pytest.raises(RuntimeFailure) as inspect:
                runtime.read_evidence_agent_projection(changed_id)
            assert query.value.code == inspect.value.code == "REPOSITORY_CORRUPTION"
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))
