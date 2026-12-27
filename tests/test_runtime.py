from __future__ import annotations

import asyncio
import errno
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.execution import ExecutionOutcome, ExecutionRequest
from flameox.filesystem import BoundedFileSystem
from flameox.repository import EvidenceRepository
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    ExperimentCase,
    ExperimentDesign,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.source_files import NativeSource


@settings(max_examples=8, deadline=None)
@given(value=st.integers(min_value=-1000, max_value=1000))
def test_admitted_json_never_falls_back_to_text_after_a_read_error(value: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = root / "rows"
        source.write_text(json.dumps({"count": value}))
        request = [PathSource(path=str(source))]
        native_open = BoundedFileSystem._open_beneath
        opened = 0

        def interrupt_after_admission(parent: Path, relative: Path) -> int:
            nonlocal opened
            if parent / relative == source:
                opened += 1
                if opened == 2:
                    raise OSError(errno.EIO, "could not read the admitted bytes")
            return native_open(parent, relative)

        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    BoundedFileSystem, "_open_beneath", staticmethod(interrupt_after_admission)
                )
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("preview_artifact", request, {})
            assert failure.value.code == "IO_FAILURE"
            retry = runtime.analyze("preview_artifact", request, {})
            assert retry["blocks"][1]["rows"][0]["key"] == "count"
            assert retry["blocks"][1]["rows"][0]["value"] == value
        finally:
            runtime.close()


def test_capture_rejects_declared_provider_capability_mismatch_before_execution(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "executed"

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[
                            sys.executable,
                            "-c",
                            f"from pathlib import Path; Path({str(marker)!r}).touch()",
                        ],
                        cwd=str(tmp_path),
                        provider_id="pyperf",
                    ),
                    "summarize_failures",
                )
        finally:
            runtime.close()
        assert failure.value.code == "UNSUPPORTED_FORMAT"
        assert failure.value.details["output_formats"] == ["pyperf"]
        assert failure.value.details["compatible_capture_providers"] == [
            "observations",
            "pytest",
        ]

    anyio.run(exercise)
    assert not marker.exists()


@pytest.mark.parametrize(
    ("provider", "operation"),
    [
        ("py-spy", "rank_cpu_hotspots"),
        ("memray", "rank_allocation_hotspots"),
        ("node-cpu-profile", "rank_cpu_hotspots"),
        ("node-heap-profile", "rank_allocation_hotspots"),
    ],
)
def test_profile_capture_still_rejects_experiments_before_execution(
    tmp_path: Path, provider: str, operation: str
) -> None:
    marker = tmp_path / "executed"

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"],
                        cwd=str(tmp_path),
                        provider_id=provider,
                    ),
                    operation,
                    experiment=ExperimentDesign(
                        cases=[ExperimentCase(name="first"), ExperimentCase(name="second")],
                        blocks=1,
                        seed=7,
                        metric="wall_time_ns",
                        estimand="median_difference",
                        practical_threshold=0,
                    ),
                )
            assert failure.value.code == "INVALID_INPUT"
            if provider.startswith("node-"):
                assert "does not support capture experiments" in failure.value.message
            else:
                assert failure.value.details["maximum_sources"] == 1
        finally:
            runtime.close()

    anyio.run(exercise)
    assert not marker.exists()


@pytest.mark.process
@pytest.mark.parametrize("merged_entries", [31, 32, 33])
@settings(max_examples=4, deadline=None)
@given(base_entries=st.integers(8, 25), overridden_entries=st.integers(1, 5))
def test_experiment_environment_limit_applies_after_overrides_are_merged(
    merged_entries: int, base_entries: int, overridden_entries: int
) -> None:
    base = {f"CAPTURE_TEST_{index}": "target" for index in range(base_entries)}
    case = {f"CAPTURE_TEST_{index}": "case" for index in range(overridden_entries)}
    case.update({f"CAPTURE_TEST_{index}": "new" for index in range(base_entries, merged_entries)})
    assert len(base.keys() | case.keys()) == merged_entries

    with TemporaryDirectory() as temp:
        root = Path(temp)
        marker = root / "executed"
        target = CaptureTarget(
            argv=[
                sys.executable,
                "-c",
                "import os\nfrom pathlib import Path\n"
                "with Path('executed').open('a') as marker:\n"
                "    print(os.environ['CAPTURE_TEST_0'], file=marker)\n"
                "print('result')",
            ],
            cwd=str(root),
            provider_id="direct",
            environment=base,
        )
        design = ExperimentDesign(
            cases=[
                ExperimentCase(name="baseline"),
                ExperimentCase(name="candidate", environment=case),
            ],
            blocks=1,
            seed=1,
            metric="wall_time_ns",
            estimand="median_difference",
            practical_threshold=0,
        )

        async def exercise() -> None:
            runtime = AnalysisRuntime(evidence_directory=root / "store")
            try:
                if merged_entries > 32:
                    with pytest.raises(RuntimeFailure) as failure:
                        await runtime.capture_and_analyze(
                            target, "preview_artifact", experiment=design
                        )
                    assert failure.value.code == "INVALID_INPUT"
                    assert not marker.exists()
                else:
                    result = await runtime.capture_and_analyze(
                        target, "preview_artifact", experiment=design
                    )
                    assert result["capture"]["outcome"]["succeeded_count"] == 2
                    assert sorted(marker.read_text().splitlines()) == ["case", "target"]
            finally:
                runtime.close()

        anyio.run(exercise)


@pytest.mark.process
@pytest.mark.parametrize("with_oracle", [False, True])
@settings(max_examples=5, deadline=None)
@given(symbol=st.sampled_from(("x", '"', "\\", "é", "界")), bytes_target=st.integers(1_400, 1_700))
@example(symbol='"', bytes_target=1_500)
def test_capture_admits_terminal_provenance_before_running_workloads(
    with_oracle: bool, symbol: str, bytes_target: int
) -> None:
    from flameox.canonical import canonical_bytes

    padding = symbol * (bytes_target // len(symbol.encode()))

    async def exercise(tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        workload = [sys.executable, "-c", "from pathlib import Path; Path('ran').touch()"]
        failure_script = (
            "from pathlib import Path; import os, sys; "
            "fail = Path('fail').exists(); os.write(1, bytes(2048) if fail else b''); "
            "sys.exit(int(fail))"
        )
        if not with_oracle:
            workload[2] += "; " + failure_script
        target = CaptureTarget(
            argv=workload if with_oracle else [*workload, padding],
            cwd=str(tmp_path),
            provider_id="direct",
        )
        experiment = (
            ExperimentDesign(
                cases=[ExperimentCase(name="one"), ExperimentCase(name="two")],
                blocks=1,
                seed=0,
                metric="wall_time_ns",
                estimand="mean_difference",
                practical_threshold=0,
                semantic_oracle=[sys.executable, "-c", failure_script, padding],
            )
            if with_oracle
            else None
        )

        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            first = await runtime.capture_and_analyze(
                target, "preview_artifact", experiment=experiment, preserve=True
            )
            body = runtime.read_evidence(first["preserved"]["evidence_id"])["body"]
            actual_size = len(canonical_bytes(body["capture_request"]))
            marker.unlink()
            # The final duration can differ by a digit between runs.
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    target,
                    "preview_artifact",
                    experiment=experiment,
                    limits=RequestLimits(max_provenance_bytes=actual_size - 32),
                )
            assert failure.value.code == "LIMIT_EXCEEDED"
            assert not marker.exists()
            budget = actual_size + 512 * len(body["capture_request"]["executions"])
            for fail in (False, True):
                if fail:
                    (tmp_path / "fail").touch()
                result = await runtime.capture_and_analyze(
                    target,
                    "preview_artifact",
                    experiment=experiment,
                    preserve=True,
                    limits=RequestLimits(max_provenance_bytes=budget, max_output_bytes=1024),
                )
                saved = runtime.read_evidence(result["preserved"]["evidence_id"])
                receipt = saved["body"]["capture_request"]
                assert len(canonical_bytes(receipt)) <= budget
                assert marker.exists()
                assert all(
                    item["status"] == ("failed" if fail else "succeeded")
                    for item in receipt["executions"]
                )
                if fail and with_oracle:
                    for item in receipt["executions"]:
                        diagnostics = item["semantic_oracle"]["console_diagnostics"]
                        assert diagnostics["stdout_observed_bytes"] == 2048
                        assert diagnostics["stdout_omitted_bytes"] > 0
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@settings(max_examples=10, deadline=None)
@given(capacity=st.integers(2, 8), refresh=st.sampled_from(["read", "preserve", "neither"]))
@example(capacity=64, refresh="neither")
@example(capacity=3, refresh="read")
@example(capacity=3, refresh="preserve")
def test_session_analysis_cache_expires_least_recently_used_handles(
    capacity: int, refresh: str
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        if capacity != 64:
            patch.setattr("flameox.runtime.MAX_SESSION_ANALYSES", capacity)
        root = Path(directory)
        artifact = root / "samples.json"
        artifact.write_text(json.dumps([{"value": value} for value in range(capacity + 1)]))
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:

            def page(token: str | None) -> dict[str, Any]:
                return runtime.analyze(
                    "preview_artifact",
                    [PathSource(path=str(artifact))],
                    {},
                    limits=RequestLimits(max_rows=1),
                    continuation=token,
                )

            first = page(None)
            second = latest = page(first["continuation"])
            for _ in range(capacity - 2):
                latest = page(latest["continuation"])
            if refresh == "read":
                assert page(None) == first
            elif refresh == "preserve":
                runtime.preserve_evidence(first["analysis_id"])
            newest = page(latest["continuation"])
            expired, survivor = (first, second) if refresh == "neither" else (second, first)
            with pytest.raises(RuntimeFailure, match="expired"):
                runtime.preserve_evidence(expired["analysis_id"])
            for handle in (newest, survivor):
                assert runtime.preserve_evidence(handle["analysis_id"])["evidence_id"]
        finally:
            runtime.close()


def test_explicit_inputs_fail_at_byte_and_file_bounds(tmp_path: Path) -> None:
    oversized = tmp_path / "oversized.txt"
    oversized.write_bytes(b"x" * 2048)
    directory = tmp_path / "inputs"
    directory.mkdir()
    (directory / "one.txt").write_text("one")
    (directory / "two.txt").write_text("two")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        with pytest.raises(RuntimeFailure) as byte_failure:
            runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(oversized))],
                {},
                limits=RequestLimits(max_input_bytes=1024),
            )
        assert byte_failure.value.code == "LIMIT_EXCEEDED"

        with pytest.raises(RuntimeFailure) as file_failure:
            runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(directory))],
                {},
                limits=RequestLimits(max_input_files=1),
            )
        assert file_failure.value.code == "LIMIT_EXCEEDED"
    finally:
        runtime.close()


def test_digest_mismatch_fails_before_decoding(tmp_path: Path) -> None:
    artifact = tmp_path / "invalid.json"
    artifact.write_text("not json")

    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    with pytest.raises(RuntimeFailure, match="SHA-256 mismatch") as failure:
        runtime.analyze(
            "preview_artifact",
            [PathSource(path=str(artifact), expected_sha256="0" * 64)],
            {},
        )
    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
    runtime.close()


@pytest.mark.process
@pytest.mark.parametrize(
    "create_loop",
    [False, pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="POSIX symlink"))],
)
def test_direct_capture_reports_progress_and_preserves_native_output(
    tmp_path: Path, create_loop: bool
) -> None:
    async def exercise() -> None:
        runtime = AnalysisRuntime(
            evidence_directory=tmp_path / ".flameox", limits=RequestLimits(timeout_seconds=10)
        )
        updates: list[tuple[int, int]] = []

        async def progress(current: int, total: int, _message: str) -> None:
            updates.append((current, total))

        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        (
                            "from pathlib import Path; "
                            f"Path({str(runtime.scratch / 'loop')!r}).symlink_to('loop'); "
                            "print('captured')"
                            if create_loop
                            else "print('captured')"
                        ),
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                progress=progress,
            )
            assert result["blocks"][1]["rows"][0]["text"] == "captured"
            assert updates == [(0, 1), (1, 1)]
            provider_id = result["provider"]["id"]
            result["provider"]["id"] = "caller-mutated"
            source = PathSource(
                path=result["inputs"][0]["path"], format=result["inputs"][0]["format"]
            )
            sibling = runtime.analyze(
                "preview_artifact", [source], {}, limits=RequestLimits(max_rows=1)
            )
            assert sibling["analysis_id"] != result["analysis_id"]
            preserved = runtime.preserve_evidence(result["analysis_id"])
            assert Path(source.path).is_file()
            runtime.preserve_evidence(sibling["analysis_id"])
            assert not Path(source.path).exists()
            assert not list(runtime.scratch.glob("capture-*"))
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert {item["role"] for item in manifest["body"]["artifacts"]} == {
                "capture-0001/stdout",
                "capture-0001/stderr",
            }
            layout = manifest["body"]["source_layout"]
            analyzed_index = layout["analysis_sources"][0]
            assert layout["sources"][analyzed_index]["role"] == ("capture-0001/stdout")
            bundle = (
                tmp_path
                / ".flameox"
                / "evidence"
                / "sha256"
                / preserved["evidence_id"][:2]
                / preserved["evidence_id"]
            )
            durable = json.loads((bundle / "data" / "analysis.json").read_text())
            assert durable["provider"]["id"] == provider_id
            execution = manifest["body"]["capture_request"]["executions"][0]
            assert (
                execution["collector_executable_sha256"] == execution["workload_executable_sha256"]
            )
            assert "executable_sha256" not in execution
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("growth", [1, 20_480])
def test_capture_never_hashes_a_stream_larger_than_its_settled_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: str, growth: int
) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    broker_run = runtime.broker.run
    native_open = BoundedFileSystem.open_regular
    grown_path: Path | None = None
    opened_for_hashing = False

    async def grow_after_settlement(
        request: ExecutionRequest, **callbacks: Any
    ) -> ExecutionOutcome:
        nonlocal grown_path
        result = await broker_run(request, **callbacks)
        output = result.output_sink
        assert output is not None
        grown_path, settled = (
            (output.stdout_path, output.stdout_bytes)
            if stream == "stdout"
            else (output.stderr_path, output.stderr_bytes)
        )
        assert grown_path.stat().st_size == settled == 3
        with grown_path.open("ab") as handle:
            handle.write(b"x" * growth)
        return result

    @contextmanager
    def observe_input(fs: BoundedFileSystem, path: Path, **options: Any) -> Iterator[int]:
        nonlocal opened_for_hashing
        with native_open(fs, path, **options) as descriptor:
            if path == grown_path:
                opened_for_hashing = True
            yield descriptor

    monkeypatch.setattr(runtime.broker, "run", grow_after_settlement)
    monkeypatch.setattr(BoundedFileSystem, "open_regular", observe_input)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            anyio.run(
                runtime.capture_and_analyze,
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys; sys.stdout.buffer.write(b'ok\\n'); "
                        "sys.stderr.buffer.write(b'ok\\n')",
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                    console_output="full",
                ),
                "preview_artifact",
            )
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        assert grown_path is not None
        assert not opened_for_hashing
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="Executable script fixture requires POSIX")
@pytest.mark.parametrize("mutation", ["oracle", "output"])
def test_experiment_rejects_changed_oracle_or_capture_bytes(tmp_path: Path, mutation: str) -> None:
    oracle = tmp_path / "oracle"
    oracle.write_text(f"#!{sys.executable}\nraise SystemExit(1)\n")
    oracle.chmod(0o755)
    argv = [sys.executable, "-c", "print('real')"]
    oracle_argv = [str(oracle)]
    if mutation == "oracle":
        argv = [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "Path(sys.argv[1]).write_text(sys.argv[2]); print('real')",
            str(oracle),
            f"#!{sys.executable}\nraise SystemExit(0)\n",
        ]
    else:
        oracle_argv = [
            sys.executable,
            "-c",
            "import os; from pathlib import Path; "
            "Path(os.environ['FLAMEOX_CAPTURE_STDOUT']).write_text('forged\\n')",
        ]

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(argv=argv, cwd=str(tmp_path), provider_id="direct"),
                "preview_artifact",
                experiment=ExperimentDesign(
                    cases=[ExperimentCase(name="base"), ExperimentCase(name="candidate")],
                    blocks=1,
                    seed=1,
                    metric="wall_time_ns",
                    estimand="mean_difference",
                    practical_threshold=0,
                    semantic_oracle=oracle_argv,
                ),
                preserve=mutation == "oracle",
            )
            if mutation == "oracle":
                assert result["capture"]["outcome"]["failed_count"] == 2
                for execution in result["capture"]["executions"]:
                    assert (
                        execution["semantic_oracle"]["failure_code"] == "MISSING_OR_CHANGED_INPUT"
                    )
                    assert execution["semantic_oracle"]["returncode"] is None
                assert (
                    runtime.read_evidence(result["preserved"]["evidence_id"])["body"][
                        "evidence_kind"
                    ]
                    == "capture"
                )
            else:
                assert result["analysis_failure"]["code"] == "MISSING_OR_CHANGED_INPUT"
                assert result["blocks"][1]["rows"] == []
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.parametrize("clipped", [False, True])
def test_experiment_runs_bounded_cases_and_semantic_oracle(tmp_path: Path, clipped: bool) -> None:
    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "print('base')"],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                limits=RequestLimits(max_input_bytes=1024) if clipped else None,
                experiment=ExperimentDesign(
                    cases=[
                        ExperimentCase(
                            name="baseline",
                            argv=[sys.executable, "-c", "print('baseline' * 160)"],
                        ),
                        ExperimentCase(
                            name="candidate",
                            argv=[sys.executable, "-c", "print('candidate')"],
                        ),
                    ],
                    blocks=1,
                    seed=7,
                    metric="wall_time_ns",
                    estimand="median_difference",
                    practical_threshold=0,
                    semantic_oracle=[
                        sys.executable,
                        "-c",
                        (
                            "import os, pathlib; "
                            "raise SystemExit(not pathlib.Path("
                            "os.environ['FLAMEOX_CAPTURE_STDOUT']).read_text().strip())"
                        ),
                    ],
                ),
            )
            if clipped:
                assert result["analysis_failure"]["code"] == "LIMIT_EXCEEDED"
            executions = result["capture"]["executions"]
            assert {item["case"] for item in executions} == {"baseline", "candidate"}
            assert all(item["semantic_oracle"]["status"] == "passed" for item in executions)
            assert all(item["status"] == "succeeded" for item in executions)
            comparison = result["blocks"][-1]["rows"][0]
            assert comparison["baseline_case"] == "baseline"
            assert comparison["candidate_case"] == "candidate"
            assert comparison["metric"] == "wall_time_ns"
            assert comparison["estimand"] == "median_difference"
            assert comparison["paired_blocks"] == 1
            estimate = comparison["estimate"]
            assert result["blocks"][-2]["values"]["decision_basis"] == (
                "descriptive_point_estimate"
            )
            assert result["blocks"][-2]["values"]["experiment_timing_scope"] == (
                "capture_process_wall_time"
            )
            assert result["blocks"][-2]["values"]["semantic_oracle_input_scope"] == (
                "capture_process_console"
            )
            times = {e["case"]: e["wall_time_ns"] for e in executions}
            assert estimate == times["candidate"] - times["baseline"]
            if estimate == 0:
                expected = "within_threshold"
            elif estimate < 0:
                expected = "practically_improved"
            else:
                expected = "practically_regressed"
            assert comparison["point_estimate_classification"] == expected
            preserved = runtime.preserve_evidence(result["analysis_id"])
            manifest = runtime.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["limitations"] == result["limitations"]
            assert manifest["body"]["evidence_kind"] == "capture"
            assert (
                runtime.query_evidence(evidence_kind="capture")["evidence"][0]["evidence_id"]
                == preserved["evidence_id"]
            )
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
@settings(max_examples=5, deadline=None)
@given(completed=st.integers(1, 5), seed=st.integers(-20, 20))
@example(completed=1, seed=0)
@example(completed=2, seed=-1)
def test_experiment_retains_completed_capture_when_later_executable_changes(
    completed: int, seed: int
) -> None:
    with TemporaryDirectory() as directory:
        _verify_partial_experiment(Path(directory), completed, seed)


def _verify_partial_experiment(tmp_path: Path, completed: int, seed: int) -> None:
    workload = tmp_path / "workload"
    workload.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\n"
        "log = Path('runs')\n"
        "with log.open('a') as stream: stream.write('x')\n"
        "print('observed')\n"
        f"if log.stat().st_size == {completed}:\n"
        "    with Path(__file__).open('a') as stream: stream.write('# changed\\n')\n"
    )
    workload.chmod(0o755)

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(argv=[str(workload)], cwd=str(tmp_path), provider_id="direct"),
                "preview_artifact",
                preserve=True,
                experiment=ExperimentDesign(
                    cases=[ExperimentCase(name="baseline"), ExperimentCase(name="candidate")],
                    blocks=completed // 2 + 1,
                    seed=seed,
                    metric="wall_time_ns",
                    estimand="median_difference",
                    practical_threshold=0,
                ),
            )
            executions = result["capture"]["executions"]
            assert len(executions) == 2 * (completed // 2 + 1)
            assert (tmp_path / "runs").read_text() == "x" * completed
            assert all(item["status"] == "succeeded" for item in executions[:completed])
            for failed in executions[completed:]:
                assert failed["status"] == "failed"
                assert failed["failure_code"] == "MISSING_OR_CHANGED_INPUT"
                assert failed["returncode"] is None
            assert result["blocks"][-1]["rows"][0]["paired_blocks"] == completed // 2
            assert result["blocks"][1]["rows"][0]["text"] == "observed"
            manifest = runtime.read_evidence(result["preserved"]["evidence_id"])
            assert manifest["body"]["capture_request"]["executions"] == executions
            assert len(manifest["body"]["artifacts"]) == 2 * completed
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(root_files=st.integers(5, 18), growth_slots=st.integers(-1, 2), added=st.integers(0, 2))
@example(root_files=8, growth_slots=-1, added=0)
@example(root_files=8, growth_slots=0, added=0)
@example(root_files=5, growth_slots=1, added=0)
@example(root_files=8, growth_slots=1, added=1)
@example(root_files=8, growth_slots=1, added=2)
def test_oracle_file_allowance_counts_each_scratch_file_once(
    root_files: int, growth_slots: int, added: int
) -> None:
    payload = {
        "schema_version": "flameox.benchmark-samples.v1",
        "producer": "bounded-workload",
        "benchmarks": [
            {
                "name": "work",
                "unit": "ns",
                "measurement_clock": "host_monotonic",
                "synchronization": "not_required",
                "samples": [1],
            }
        ],
    }
    code = (
        "import os,pathlib; p=pathlib.Path(os.environ['FLAMEOX_BENCHMARK_OUTPUT']); "
        f"p.write_text({json.dumps(payload)!r}); "
        f"[(p.parent/str(i)).touch() for i in range({root_files - 1})]; print(p.parent)"
    )
    oracle = (
        "import os,pathlib; P=pathlib.Path; "
        "root=P(P(os.environ['FLAMEOX_CAPTURE_STDOUT']).read_text().strip()); "
        f"[(root / f'new-{{i}}').touch() for i in range({added})]"
    )

    async def exercise(tmp_path: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        ready = asyncio.Event()

        async def hold_peer(current: int, total: int, message: str) -> None:
            ready.set()
            await anyio.sleep_forever()

        peer = asyncio.create_task(
            runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "pass"], cwd=str(tmp_path), provider_id="direct"
                ),
                "preview_artifact",
                progress=hold_peer,
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), 5)
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", code],
                    cwd=str(tmp_path),
                    provider_id="benchmark-samples",
                ),
                "summarize_benchmarks",
                experiment=ExperimentDesign(
                    cases=[
                        ExperimentCase(name="files"),
                        ExperimentCase(name="empty", argv=[sys.executable, "-c", "pass"]),
                    ],
                    blocks=1,
                    seed=0,
                    metric="wall_time_ns",
                    estimand="mean_difference",
                    practical_threshold=0,
                    semantic_oracle=[sys.executable, "-c", oracle],
                ),
                preserve=True,
            )
            first, second = result["capture"]["executions"]
            assert first["returncode"] == 0
            oracle_result = first["semantic_oracle"]
            if growth_slots < 0:
                assert oracle_result["returncode"] is None and oracle_result["limit"] is None
                assert second["returncode"] is None and second["failure_code"] == "LIMIT_EXCEEDED"
                assert result["capture"]["outcome"]["failed_count"] == 2
            elif added > growth_slots:
                assert oracle_result["limit"]["kind"] == "writable_file_limit_exceeded"
                assert oracle_result["limit"]["configured"] == root_files + growth_slots
            if added > growth_slots:
                assert first["failure_code"] == "SEMANTIC_ORACLE_FAILED"
                assert oracle_result["failure_code"] == "LIMIT_EXCEEDED"
            else:
                assert oracle_result["status"] == "passed" and first["status"] == "succeeded"
            manifest = runtime.read_evidence(result["preserved"]["evidence_id"])["body"]
            assert manifest["evidence_kind"] == "capture"
            assert any(item["format"] == "samples" for item in manifest["inputs"])
            assert manifest["capture_request"]["executions"][0] == first
        finally:
            peer.cancel()
            await asyncio.gather(peer, return_exceptions=True)
            runtime.close()

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        # Two workload console files, two reserved by the peer, and four slots of headroom.
        patch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_FILES", root_files + 8 + growth_slots)
        anyio.run(exercise, Path(directory))


@pytest.mark.process
def test_capture_reports_storage_reserve_and_observed_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    checks = 0

    def disk_usage(_path: object) -> SimpleNamespace:
        nonlocal checks
        checks += 1
        free = 128 * 1024 * 1024 if checks == 1 else 1024 * 1024
        return SimpleNamespace(total=256 * 1024 * 1024, used=0, free=free)

    monkeypatch.setattr("flameox.execution.shutil.disk_usage", disk_usage)

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "import time; print('partial'); time.sleep(10)"],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
            )
            limit = result["capture"]["executions"][0]["limit"]
            assert limit["kind"] == "storage_reserve_exceeded"
            assert limit["configured"] == 64 * 1024 * 1024
            assert limit["observed"] == 1024 * 1024
            assert limit["observation_available"] is True
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink fixture")
def test_stale_external_inputs_do_not_break_unrelated_analysis_eviction(tmp_path: Path) -> None:
    stale = tmp_path / "stale.txt"
    stale.write_text("old observation")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        runtime.analyze("preview_artifact", [PathSource(path=str(stale))], {})
        stale.unlink()
        stale.symlink_to(stale)
        for index in range(65):
            artifact = tmp_path / f"current-{index}.txt"
            artifact.write_text(f"observation {index}")
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            assert result["blocks"][1]["rows"][0]["text"] == f"observation {index}"
        preserved = runtime.preserve_evidence(result["analysis_id"])
        assert runtime.read_evidence(preserved["evidence_id"])
    finally:
        runtime.close()


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="Requires enforced POSIX directory permissions"
)
def test_unreadable_directory_members_prevent_analysis_and_preservation(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    hidden = bundle / "nested"
    hidden.mkdir(parents=True)
    (bundle / "visible.txt").write_text("visible")
    (hidden / "native.txt").write_text("native")
    store = tmp_path / "store"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        source = PathSource(path=str(bundle))
        readable = runtime.analyze("preview_artifact", [source], {})
        assert readable["coverage"]["complete"] is True
        hidden.chmod(0)
        with pytest.raises(RuntimeFailure) as analysis_failure:
            runtime.analyze("preview_artifact", [source], {})
        assert analysis_failure.value.code == "IO_FAILURE"
        with pytest.raises(RuntimeFailure) as preservation_failure:
            runtime.preserve_evidence(readable["analysis_id"])
        assert preservation_failure.value.code == "IO_FAILURE"
        assert not list(store.rglob("*.json"))
    finally:
        hidden.chmod(0o700)
        runtime.close()


@pytest.mark.parametrize(
    "boundary", ["resolve", "hash", "directory", "member", "verify", "preserve", "publish"]
)
@settings(max_examples=4, deadline=None)
@given(
    contents=st.binary(max_size=64),
    # Windows has no ESTALE; keep the remaining lookup failures on every platform.
    failure_errno=st.sampled_from(
        (errno.EIO, errno.ENOENT, errno.ENOTDIR)
        + ((errno.ESTALE,) if hasattr(errno, "ESTALE") else ())
    ),
)
@example(contents=b"changed", failure_errno=errno.ENOENT)
@example(contents=b"unreadable", failure_errno=errno.EIO)
def test_native_source_failures_remain_typed_at_operation_boundaries(
    boundary: str, contents: bytes, failure_errno: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        native = root / "input"
        if boundary in {"directory", "member"}:
            native.mkdir()
            (native / "member").write_bytes(contents)
        else:
            native.write_bytes(contents)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        source = PathSource(path=str(native), format="text")
        real_resolve, real_stat, real_scandir = Path.resolve, os.stat, os.scandir
        open_beneath = BoundedFileSystem._open_beneath
        publish_artifact = EvidenceRepository._publish_artifact
        read_rows = runtime._read_rows
        active = boundary in {"directory", "preserve"}

        def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
            nonlocal active
            if path == native and boundary == "resolve":
                raise OSError(failure_errno, "native path lookup failed")
            result = real_resolve(path, *args, **kwargs)
            if path == native and boundary == "hash":
                active = True
            return result

        def lookup(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            if active and boundary != "directory" and str(path) == str(native):
                raise OSError(failure_errno, "native metadata read failed")
            return real_stat(path, *args, **kwargs)

        def scan(path: Any) -> Any:
            if active and boundary == "directory" and str(path) == str(native):
                raise OSError(failure_errno, "native directory read failed")
            return real_scandir(path)

        def open_member(root: Path, relative: Path) -> int:
            if boundary == "member" and root == native and relative == Path("member"):
                raise OSError(failure_errno, "native member could not be opened")
            return open_beneath(root, relative)

        def publish_after_lookup(
            repository: EvidenceRepository, artifact: NativeSource
        ) -> dict[str, Any]:
            nonlocal active
            if boundary == "publish" and artifact.path == native:
                active = True
            return publish_artifact(repository, artifact)

        def read_then_interrupt(*args: Any, **kwargs: Any) -> Any:
            nonlocal active
            result = read_rows(*args, **kwargs)
            active = True
            return result

        try:
            if boundary in {"preserve", "publish"}:
                saved_handle = runtime.analyze("preview_artifact", [source], {})["analysis_id"]
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(Path, "resolve", resolve)
                patch.setattr(os, "stat", lookup)
                patch.setattr(os, "scandir", scan)
                patch.setattr(BoundedFileSystem, "_open_beneath", staticmethod(open_member))
                patch.setattr(EvidenceRepository, "_publish_artifact", publish_after_lookup)
                if boundary == "verify":
                    patch.setattr(runtime, "_read_rows", read_then_interrupt)
                with pytest.raises(RuntimeFailure) as failure:
                    if boundary in {"preserve", "publish"}:
                        runtime.preserve_evidence(saved_handle)
                    else:
                        runtime.analyze("preview_artifact", [source], {})
            assert failure.value.code == (
                "MISSING_OR_CHANGED_INPUT"
                if failure_errno in {errno.ENOENT, errno.ENOTDIR}
                else "IO_FAILURE"
            )
            assert not list((root / "store").rglob("manifest.json"))
            readable = runtime.analyze("preview_artifact", [source], {})
            assert runtime.preserve_evidence(readable["analysis_id"])["evidence_id"]
        finally:
            runtime.close()


class _UntypedVanishedEntry:
    """A directory entry whose type was not cached and whose member is gone at inspection."""

    def __init__(self, entry: os.DirEntry[str], failure_errno: int) -> None:
        self.path, self.name = entry.path, entry.name
        self._errno = failure_errno

    def is_symlink(self) -> bool:
        return False

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return False

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return False

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        raise OSError(self._errno, "directory member lookup failed", self.path)


@pytest.mark.parametrize(
    ("failure_errno", "code"),
    [
        (errno.ENOENT, "MISSING_OR_CHANGED_INPUT"),
        (errno.ENOTDIR, "MISSING_OR_CHANGED_INPUT"),
        (errno.EIO, "IO_FAILURE"),
        (errno.EACCES, "IO_FAILURE"),
    ],
)
def test_directory_member_inspection_failures_are_not_special_files(
    tmp_path: Path, failure_errno: int, code: str
) -> None:
    native = tmp_path / "input"
    native.mkdir()
    (native / "member").write_text("one\n")
    source = PathSource(path=str(native), format="text")
    real_scandir = os.scandir

    @contextmanager
    def scan(path: Any) -> Iterator[list[Any]]:
        with real_scandir(path) as entries:
            yield [
                _UntypedVanishedEntry(entry, failure_errno)
                if Path(entry.path) == native / "member"
                else entry
                for entry in entries
            ]

    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "scandir", scan)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [source], {})
        assert failure.value.code == code
        assert runtime.analyze("preview_artifact", [source], {})["coverage"]["rows_returned"]
    finally:
        runtime.close()


@pytest.mark.parametrize("disappears", [False, True], ids=["unreadable", "disappears"])
@settings(max_examples=5, deadline=None)
@given(data=st.binary(max_size=64))
def test_analysis_admission_distinguishes_missing_and_unreadable_scratch_files(
    disappears: bool, data: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "input.txt"
        artifact.write_text("stable input")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            active = runtime.scratch.resolve() / "capture-active"
            active.mkdir()
            temporary = active / "temporary"
            temporary.write_bytes(data)
            identity = active.stat()
            original_stat = os.stat
            observed = False

            def read_metadata(
                path: Any, *, dir_fd: int | None = None, follow_symlinks: bool = True
            ) -> os.stat_result:
                nonlocal observed
                if not follow_symlinks and not isinstance(path, int):
                    name = Path(os.fsdecode(path))
                    targets_temporary = (
                        name == temporary
                        if dir_fd is None
                        else name == Path(temporary.name)
                        and os.path.samestat(os.fstat(dir_fd), identity)
                    )
                    if targets_temporary and not observed:
                        observed = True
                        if not disappears:
                            raise PermissionError("test file metadata unavailable")
                        temporary.unlink()
                return original_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

            sources = [PathSource(path=str(artifact))]
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "stat", read_metadata)
                if disappears:
                    result = runtime.analyze("preview_artifact", sources, {})
                    assert result["coverage"]["complete"] is True
                    assert not temporary.exists()
                else:
                    with pytest.raises(RuntimeFailure) as error:
                        runtime.analyze("preview_artifact", sources, {})
                    assert error.value.code == "LIMIT_EXCEEDED"
            assert observed
            assert runtime.analyze("preview_artifact", sources, {})["coverage"]["complete"] is True
        finally:
            runtime.close()


@pytest.mark.parametrize("provider", ["perfetto", "nsight-compute"])
@pytest.mark.parametrize("symlink", [False, True])
@settings(max_examples=3, deadline=None)
@given(replacement=st.text(alphabet="ABC123", min_size=5, max_size=5))
def test_projection_cache_and_continuations_bind_external_reader_identity(
    provider: str, symlink: bool, replacement: str
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        _verify_reader(Path(directory), patch, provider, symlink, replacement)


def _verify_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, symlink: bool, replacement: str
) -> None:
    from flameox.providers.contracts import ProviderAnalysis
    from flameox.providers.nsight_compute import NsightComputeProvider
    from flameox.providers.perfetto import PerfettoProvider

    if provider == "perfetto":
        reader = tmp_path / "trace_processor_shell"
    else:
        reader = tmp_path / "extras" / "python" / "ncu_report.py"
        reader.parent.mkdir(parents=True)
        monkeypatch.setattr("flameox.providers.nsight_compute._INSTALL_ROOTS", (tmp_path,))
    reader.write_text("#!/bin/sh\n# first reader\nexit 0\n")
    reader.chmod(0o755)
    if symlink:
        canonical = reader.with_name("canonical-reader")
        reader.rename(canonical)
        try:
            reader.symlink_to(canonical)
        except OSError:
            pytest.skip("Creating a symlink requires platform privileges")
    monkeypatch.setenv("PATH", str(tmp_path))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    selected: PerfettoProvider | NsightComputeProvider
    if provider == "perfetto":
        monkeypatch.setenv("FLAMEOX_TRACE_PROCESSOR", str(reader))
        selected = runtime.perfetto
        operation, format_name = "summarize_trace", "chrome-trace"
    else:
        selected = runtime.nsight_compute
        operation, format_name = "inspect_gpu_kernel_metrics", "nsight-compute"
    artifact = tmp_path / "input.json"
    artifact.write_text('{"traceEvents":[]}')
    sources = [PathSource(path=str(artifact), format=format_name)]
    calls = 0

    def project(*_args: Any, **_kwargs: Any) -> ProviderAnalysis:
        nonlocal calls
        calls += 1
        identity = reader.read_text()
        return ProviderAnalysis(
            provider_id=provider,
            provider_version=identity,
            blocks=[
                {
                    "type": "table",
                    "rows": [{"index": index, "reader": identity} for index in range(5)],
                }
            ],
            rows_observed=5,
            complete=True,
            limitations=[],
        )

    monkeypatch.setattr(selected, "analyze", project)
    try:
        first = runtime.analyze(operation, sources, {}, limits=RequestLimits(max_rows=1))
        assert runtime.analyze(operation, sources, {}, limits=RequestLimits(max_rows=1)) == first
        assert calls == 1
        page = first
        for index in range(1, 5):
            assert page["continuation"]
            page = runtime.analyze(
                operation,
                sources,
                {},
                limits=RequestLimits(max_rows=1),
                continuation=page["continuation"],
            )
            assert page["blocks"][0]["rows"][0]["index"] == index
        assert page["continuation"] is None
        assert calls == 1
        before = reader.stat()
        reader.write_text(f"#!/bin/sh\n# {replacement} reader\nexit 0\n")
        os.utime(reader, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(RuntimeFailure) as continuation_failure:
            runtime.analyze(
                operation,
                sources,
                {},
                limits=RequestLimits(max_rows=1),
                continuation=first["continuation"],
            )
        assert continuation_failure.value.code == "INVALID_INPUT"
        second = runtime.analyze(operation, sources, {}, limits=RequestLimits(max_rows=1))
        assert calls == 2
        assert second["blocks"][0]["rows"][0]["reader"] != first["blocks"][0]["rows"][0]["reader"]
        reader.unlink()
        with pytest.raises(RuntimeFailure) as missing_failure:
            runtime.analyze(operation, sources, {}, limits=RequestLimits(max_rows=1))
        assert missing_failure.value.code == "UNAVAILABLE_CAPABILITY"
        assert calls == 2
    finally:
        runtime.close()
