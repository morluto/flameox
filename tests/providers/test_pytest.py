from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import venv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox import pytest_runner
from flameox.mcp.request_contracts import capture_example
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    MAX_ROWS,
    OPERATION_BY_NAME,
    CaptureTarget,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from tests.support.revisions import assert_rejects_revision


@pytest.mark.process
@pytest.mark.parametrize(
    "version",
    [
        None,
        "0.1",
        "9" * (sys.int_info.str_digits_check_threshold + 1),
        pytest.param(
            "metadata-only",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX interpreter launcher"),
        ),
    ],
    ids=["missing", "unsupported", "unusable-version", "metadata-only"],
)
@pytest.mark.parametrize(
    ("provider", "operation", "requirement"),
    [
        ("pytest", "summarize_failures", "pytest >=8.3"),
        ("coverage", "summarize_coverage", "coverage >=7.14"),
        ("memray", "rank_allocation_hotspots", "memray >=1.17"),
        ("torch-profiler", "summarize_pytorch_trace", "torch >=2.7"),
        ("triton", "inspect_triton_autotune", "triton >=3.7"),
    ],
)
def test_python_capture_checks_the_exact_workload_interpreter_dependency(
    tmp_path: Path, version: str | None, provider: str, operation: str, requirement: str
) -> None:
    environment = tmp_path / f"without-{provider}"
    venv.EnvBuilder(with_pip=False, symlinks=os.name == "posix").create(environment)
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if version is not None:
        site = Path(
            subprocess.check_output(
                [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
                timeout=10,
            ).strip()
        )
        distribution = requirement.split()[0]
        if version == "metadata-only":
            version = requirement.split(">=")[1]
            launcher = tmp_path / "python"
            launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(str(python))} -O "$@"\n')
            launcher.chmod(0o755)
            python = launcher
        else:
            (site / f"{distribution}.py").write_text("# importable workload fixture\n")
        metadata = site / f"{distribution}-0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.3\nName: {distribution}\nVersion: {version}\n"
        )
    marker = tmp_path / "collected"
    test_file = tmp_path / "test_marker.py"
    test_file.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "def test_work():\n    assert True\n"
    )

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[
                            str(python),
                            *(["-m", "pytest"] if provider == "pytest" else []),
                            str(test_file),
                        ],
                        cwd=str(tmp_path),
                        provider_id=provider,
                    ),
                    operation,
                )
            assert failure.value.code == "UNAVAILABLE_CAPABILITY"
            assert requirement in failure.value.message
            assert str(python) in failure.value.message
            assert not marker.exists()
            assert not (tmp_path / "store").exists()
        finally:
            runtime.close()

    prior_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
        anyio.run(exercise)
    finally:
        sys.set_int_max_str_digits(prior_limit)


@pytest.mark.process
@pytest.mark.parametrize("distribution", ["single", "load", "each"])
def test_pytest_keeps_long_ids_and_worker_executions_distinct(
    tmp_path: Path, distribution: str
) -> None:
    test_file = tmp_path / "test_long.py"
    test_name = f"{test_file.name}::test_case"
    case_ids = {
        "boundary": "x" * (4096 - len(f"{test_name}[]")),
        **{case: "x" * 4096 + case + "z" * 64 for case in ("a", "b")},
    }
    test_file.write_text(
        "import pytest\n"
        f"@pytest.mark.parametrize('case', {list(case_ids)!r}, ids={list(case_ids.values())!r})\n"
        "def test_case(case):\n    assert case != 'b'\n"
        "def test_deselected():\n    pass\n"
    )

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        f"--rootdir={tmp_path}",
                        "-k",
                        "test_case",
                        str(test_file),
                    ]
                    + (["-n", "2", "--dist", distribution] if distribution != "single" else []),
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "summarize_failures",
            )
            metrics = result["blocks"][0]["values"]
            replicas = 2 if distribution == "each" else 1
            assert metrics["collected"] == len(case_ids)
            assert metrics["executed"] == len(case_ids) * replicas
            assert metrics["passed"] == (len(case_ids) - 1) * replicas
            assert metrics["failed"] == replicas
            assert metrics["unexecuted"] == 0
            assert "retried" not in metrics
            rows = result["blocks"][1]["rows"]
            assert len(rows) == replicas
            if distribution == "each":
                assert {row["worker_id"] for row in rows} == {"gw0", "gw1"}
            native = next(item for item in result["inputs"] if item["format"] == "pytest")
            events = [json.loads(line) for line in Path(native["path"]).read_text().splitlines()]
            kinds = [event["event"] for event in events]
            assert kinds[0] == "run_started" and kinds.count("run_started") == 1
            assert kinds[-1] == "run_finished" and "run_finished" not in kinds[:-1]
            collected = {event["nodeid"] for event in events if event["event"] == "test_collected"}
            assert len(collected) == len(case_ids)
            assert all(len(nodeid) == 4096 for nodeid in collected)
            assert f"{test_name}[{case_ids['boundary']}]" in collected
            for case in ("a", "b"):
                full_id = f"{test_name}[{case_ids[case]}]"
                digest = hashlib.sha256(full_id.encode()).hexdigest()
                (recorded,) = [
                    nodeid for nodeid in collected if nodeid.endswith(f"[sha256:{digest}]")
                ]
                if case == "b":
                    assert {row["nodeid"] for row in rows} == {recorded}
            assert {
                event["nodeid"] for event in events if event["event"] == "test_phase"
            } == collected
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.golden
def test_pytest_stream_has_typed_summary_and_bounded_rows(tmp_path: Path) -> None:
    events = tmp_path / "pytest.jsonl"
    events.write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                {"event": "run_started", "run_started_at_ns": 1},
                {"event": "test_collected", "nodeid": "test_ok"},
                {
                    "event": "test_phase",
                    "nodeid": "test_ok",
                    "phase": "call",
                    "outcome": "passed",
                    "duration_ns": 10,
                    "worker_id": "main",
                },
                {"event": "test_collected", "nodeid": "test_missing"},
                {"event": "run_finished"},
            )
        )
        + "\n"
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "summarize_failures",
            [PathSource(path=str(events), format="pytest")],
            {},
            limits=RequestLimits(max_rows=2),
        )
        invalid_events = tmp_path / "invalid-pytest.jsonl"
        invalid_events.write_text(
            json.dumps(
                {"event": "test_phase", "nodeid": "\ud800", "phase": "call", "outcome": "failed"}
            )
            + "\n"
        )
        with pytest.raises(RuntimeFailure) as invalid:
            runtime.analyze(
                "summarize_failures", [PathSource(path=str(invalid_events), format="pytest")], {}
            )
    finally:
        runtime.close()

    assert result["blocks"][0]["values"] == {
        "completion": "complete",
        "collected": 2,
        "executed": 1,
        "unexecuted": 1,
        "passed": 1,
        "failed": 0,
        "skipped": 0,
        "errored": 0,
    }
    assert result["coverage"] == {"rows_returned": 1, "rows_observed": 1, "complete": True}
    assert result["blocks"][1]["rows"][0]["classification"] == "unexecuted"
    assert invalid.value.code == "DECODE_FAILURE"


@pytest.mark.golden
@settings(max_examples=6, deadline=None)
@given(size=st.integers(1, 24), successes=st.integers(1002, 1600))
@example(size=10, successes=1457)
def test_pytest_failure_identities_precede_large_successful_population(
    size: int, successes: int
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        events = tmp_path / "pytest.jsonl"
        nodeids = [
            f"tests/test_large.py::test_{index:04d}"
            for index in range(successes + size + (size + 1) // 2)
        ]
        failing = set(nodeids[successes:])
        payloads = [{"event": "test_collected", "nodeid": nodeid} for nodeid in nodeids]
        payloads.extend(
            {
                "event": "test_phase",
                "nodeid": nodeid,
                "phase": "call",
                "outcome": "failed" if nodeid in failing else "passed",
            }
            for nodeid in nodeids
        )
        payloads.append({"event": "run_finished"})
        events.write_text("\n".join(json.dumps(item) for item in payloads) + "\n")
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                "summarize_failures",
                [PathSource(path=str(events), format="pytest")],
                {},
                limits=RequestLimits(max_rows=size),
            )
            second = runtime.analyze(
                "summarize_failures",
                [PathSource(path=str(events), format="pytest")],
                {},
                limits=RequestLimits(max_rows=size),
                continuation=result["continuation"],
            )
        finally:
            runtime.close()

        rows = [*result["blocks"][1]["rows"], *second["blocks"][1]["rows"]]
        assert len(rows) == len(failing)
        assert {row["nodeid"] for row in rows} == failing
        assert all(row["classification"] == "failed" for row in rows)
        assert second["coverage"]["complete"] is True


@pytest.mark.process
@pytest.mark.parametrize("worker_count", [0, 2])
def test_pytest_collection_failure_identity_is_reported(tmp_path: Path, worker_count: int) -> None:
    broken = tmp_path / "test_broken.py"
    broken.write_text("raise RuntimeError('collection failed')\n")

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-m",
                        "pytest",
                        str(broken),
                        f"--rootdir={tmp_path}",
                        "-q",
                        *(["-n", str(worker_count)] if worker_count else []),
                    ],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "summarize_failures",
            )
            native = next(item for item in result["inputs"] if item["format"] == "pytest")
            events = [json.loads(line) for line in Path(native["path"]).read_bytes().splitlines()]
        finally:
            runtime.close()

        workers = {"main"} if worker_count == 0 else {f"gw{i}" for i in range(worker_count)}
        assert result["blocks"][0]["values"]["errored"] == len(workers)
        rows = result["blocks"][1]["rows"]
        assert len(rows) == len(workers)
        assert {row["worker_id"] for row in rows} == workers
        for row in rows:
            event = events[row["index"]]
            assert event["event"] == "collection_error" and event["worker_id"] == row["worker_id"]
            assert event["nodeid"] == row["nodeid"] == "test_broken.py"
            assert row["classification"] == "errored"
            assert row["failing_phase"] == "collection"
            assert row["phase_outcomes"] == {"collection": "failed"}

    anyio.run(exercise)


@pytest.mark.process
def test_pytest_capture_produces_analyzable_session_evidence(tmp_path: Path) -> None:
    (tmp_path / "local_module.py").write_text("VALUE = 7\n")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "conftest.py").write_text("from local_module import VALUE\nassert VALUE == 7\n")
    test_file = tests_dir / "test_sample.py"
    test_file.write_text(
        "from local_module import VALUE\n\n"
        "def test_passes():\n"
        "    assert VALUE == 7\n\n"
        "def test_skips():\n"
        "    import pytest\n"
        "    pytest.skip('bounded example')\n"
        "import pytest\n"
        "@pytest.fixture\n"
        "def resource(subtests):\n"
        "    with subtests.test(): assert False\n"
        "    yield 1\n"
        "    with subtests.test(): assert False\n"
        "def test_fixture(resource): assert resource == 1\n"
        "def test_subcases(subtests):\n"
        "    for value in (0, 1):\n"
        "        with subtests.test(value=value):\n"
        "            assert value > 0\n"
    )

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-m", "pytest", "-p", "no:terminal", str(test_file)],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "summarize_failures",
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    assert result["provider"] == {"id": "pytest", "version": "event-stream-v1"}
    assert result["blocks"][0]["values"] == {
        "completion": "failed",
        "exit_status": 1,
        "collected": 4,
        "executed": 4,
        "unexecuted": 0,
        "passed": 1,
        "failed": 1,
        "skipped": 1,
        "errored": 1,
    }
    assert result["capture"]["executions"][0]["status"] == "failed"
    outcomes = {
        row["nodeid"].split("::")[-1]: row["phase_outcomes"] for row in result["blocks"][1]["rows"]
    }
    assert outcomes == {
        "test_subcases": {"setup": "passed", "call": "failed", "teardown": "passed"},
        "test_fixture": {"setup": "failed", "call": "passed", "teardown": "failed"},
    }
    assert result["inputs"][0]["format"] == "pytest"
    assert not (tmp_path / ".flameox").exists()


def _run_pytest_recorder(root: Path, destination: Path) -> subprocess.CompletedProcess[str]:
    (root / "test_workload.py").write_text("def test_workload(): pass\n")
    return subprocess.run(
        [sys.executable, pytest_runner.__file__, "--output", str(destination), "--", "-q"],
        cwd=root,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )


@pytest.mark.process
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX FIFO and symlink support")
@pytest.mark.parametrize("occupant", ["fifo", "symlink"])
def test_pytest_recorder_rejects_a_nonregular_event_output(tmp_path: Path, occupant: str) -> None:
    destination = tmp_path / "events.jsonl"
    unrelated = tmp_path / "unrelated.jsonl"
    unrelated.write_bytes(b"previous native bytes\n")
    if occupant == "fifo":
        os.mkfifo(destination)
    else:
        destination.symlink_to(unrelated)

    result = _run_pytest_recorder(tmp_path, destination)

    assert unrelated.read_bytes() == b"previous native bytes\n"
    assert result.returncode != 0, result.stdout + result.stderr
    assert "regular file" in result.stdout + result.stderr


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(prefix_size=st.integers(min_value=1, max_value=24))
def test_pytest_recorder_fails_when_an_event_is_only_partly_written(prefix_size: int) -> None:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        destination = root / "events.jsonl"
        (root / "conftest.py").write_text(
            "import os\n"
            "native_write = os.write\n"
            "def write_prefix(descriptor, data):\n"
            '    if data.startswith(b\'{"event":"run_started"\'):\n'
            f"        return native_write(descriptor, data[:{prefix_size}])\n"
            "    return native_write(descriptor, data)\n"
            "os.write = write_prefix\n"
        )
        result = _run_pytest_recorder(root, destination)

        assert result.returncode != 0, result.stdout + result.stderr
        assert "partially written" in result.stdout + result.stderr
        assert (
            destination.read_bytes()[:prefix_size] == b'{"event":"run_started","run'[:prefix_size]
        )


@pytest.fixture
def shadow_workload_flameox(tmp_path: Path) -> None:
    shadow = tmp_path / "flameox"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("raise ImportError('workload Flameox is incompatible')\n")


@pytest.mark.process
@pytest.mark.usefixtures("shadow_workload_flameox")
@pytest.mark.parametrize("import_mode", ["prepend", "append", "importlib"])
def test_pytest_capture_uses_its_plugin_without_importing_workload_flameox(
    tmp_path: Path, import_mode: str
) -> None:
    (tmp_path / "workload_dependency.py").write_text("VALUE = 7\n")
    suite = tmp_path / "suite"
    suite.mkdir()
    test_file = suite / "test_workload.py"
    test_file.write_text(
        "import pytest\nfrom workload_dependency import VALUE\n"
        "@pytest.fixture(scope='session')\n"
        "def resource():\n"
        "    return VALUE\n"
        "@pytest.mark.parametrize('case', range(4))\n"
        "def test_case(resource, case):\n"
        "    assert resource == 7\n"
    )

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        f"--import-mode={import_mode}",
                        str(test_file),
                    ],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "inspect_pytest_fixtures",
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    assert result["capture"]["outcome"]["status"] == "succeeded"
    assert result["analysis_failure"] is None
    invocations = [
        row
        for row in result["blocks"][1]["rows"]
        if row["row_kind"] == "fixture_invocation" and row["fixture"] == "resource"
    ]
    (invocation,) = invocations
    assert invocation["complete"]


@pytest.mark.process
@pytest.mark.usefixtures("shadow_workload_flameox")
def test_pytest_fixture_capture_attributes_session_work_per_xdist_worker(
    tmp_path: Path,
) -> None:
    (tmp_path / "conftest.py").write_text(
        "import time\n\n"
        "import pytest\n\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        "def database():\n"
        "    time.sleep(0.01)\n"
        "    yield\n"
        "    time.sleep(0.01)\n"
    )
    test_file = tmp_path / "test_parallel.py"
    test_file.write_text(
        "import pytest\n\n"
        "@pytest.fixture(params=['skip', 'xfail'])\n"
        "def optional(request):\n"
        "    getattr(pytest, request.param)('deliberate outcome')\n"
        "def test_optional(optional): pass\n"
        "@pytest.mark.parametrize('case', range(4))\n"
        "def test_case(case):\n"
        "    assert case >= 0\n"
    )

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-m", "pytest", "-q", "-n", "2", str(test_file)],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "inspect_pytest_fixtures",
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    assert result["capture"]["outcome"]["status"] == "succeeded"
    assert result["analysis_failure"] is None
    rows = result["blocks"][1]["rows"]
    assert {
        row["setup_outcome"]
        for row in rows
        if row["row_kind"] == "fixture_invocation" and row["fixture"] == "optional"
    } == {"skipped", "xfailed"}
    aggregate = next(
        row
        for row in rows
        if row["row_kind"] == "fixture_aggregate" and row["fixture"] == "database"
    )
    assert aggregate["scope"] == "session"
    assert aggregate["invocation_count"] == 2
    assert aggregate["worker_count"] == 2
    assert aggregate["setup_work_ns"] > 0
    assert aggregate["teardown_work_ns"] > 0
    assert aggregate["incomplete_invocation_count"] == 0
    invocations = [
        row
        for row in rows
        if row["row_kind"] == "fixture_invocation" and row["fixture"] == "database"
    ]
    assert {row["worker_id"] for row in invocations} == {"gw0", "gw1"}
    assert result["provider"] == {"id": "pytest", "version": "event-stream-v2"}


@pytest.mark.process
@pytest.mark.parametrize("label", ["🚀", "\x01"])
def test_pytest_capture_keeps_long_fixture_and_test_identities_within_the_event_budget(
    tmp_path: Path, label: str
) -> None:
    from hashlib import sha256

    (tmp_path / "pytest.ini").write_text(
        "[pytest]\ndisable_test_id_escaping_and_forfeit_all_rights_to_community_support = True\n"
    )
    name = label * 3500
    test_file = tmp_path / "test_names.py"
    test_file.write_text(
        "import pytest\n"
        f"@pytest.fixture(autouse=True, name={name!r})\n"
        "def marker(): pass\n"
        f"@pytest.mark.parametrize('case', [0, 1], ids={[name + 'a', name + 'b']!r})\n"
        "def test_case(case): pass\n"
    )

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-m", "pytest", "-q", test_file.name],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "inspect_pytest_fixtures",
            )
            native = next(item for item in result["inputs"] if item["format"] == "pytest")
            records = Path(native["path"]).read_bytes().splitlines(keepends=True)
            assert max(map(len, records)) <= 64 * 1024
            events = [json.loads(record) for record in records]
            assert events[-1]["exitstatus"] == 0
            collected = {e["nodeid"] for e in events if e["event"] == "test_collected"}
            cases = [f"{test_file.name}::test_case[{name}{suffix}]" for suffix in "ab"]

            def represents(identity: str, full: str) -> bool:
                return identity == full or identity.endswith(
                    f"...[sha256:{sha256(full.encode()).hexdigest()}]"
                )

            assert len(collected) == 2
            assert all(any(represents(identity, full) for identity in collected) for full in cases)
            phases = [
                (e["nodeid"], e["phase"])
                for e in events
                if e["event"] == "fixture_phase" and represents(e["fixture"], name)
            ]
            assert sorted(phases) == sorted(
                (i, step) for i in collected for step in ("setup", "teardown")
            )
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
def test_pytest_fixture_capture_retains_teardown_failure(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture(autouse=True)\n"
        "def broken_teardown():\n"
        "    yield\n"
        "    raise RuntimeError('teardown failed')\n"
    )
    test_file = tmp_path / "test_teardown.py"
    test_file.write_text("def test_body_passes():\n    pass\n")

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-m", "pytest", "-q", str(test_file)],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "inspect_pytest_fixtures",
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    metrics = result["blocks"][0]["values"]
    assert metrics["teardown_failure_count"] == 1
    invocation = next(
        row
        for row in result["blocks"][1]["rows"]
        if row["row_kind"] == "fixture_invocation" and row["fixture"] == "broken_teardown"
    )
    assert invocation["teardown_failure_reported"] is True
    assert invocation["complete"] is False


@pytest.mark.process
def test_pytest_capture_does_not_instrument_nested_pytest_processes(tmp_path: Path) -> None:
    nested = tmp_path / "test_nested.py"
    nested.write_text("def test_nested():\n    pass\n")
    outer = tmp_path / "test_outer.py"
    outer.write_text(
        "import subprocess\n"
        "import sys\n\n"
        "def test_outer():\n"
        f"    completed = subprocess.run([sys.executable, '-m', 'pytest', '-q', {str(nested)!r}])\n"
        "    assert completed.returncode == 0\n"
    )

    async def exercise() -> dict[str, Any]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-m", "pytest", "-q", str(outer)],
                    cwd=str(tmp_path),
                    provider_id="pytest",
                ),
                "summarize_failures",
            )
        finally:
            runtime.close()

    result = anyio.run(exercise)
    assert result["blocks"][0]["values"]["collected"] == 1
    assert result["blocks"][0]["values"]["executed"] == 1


@pytest.mark.golden
@pytest.mark.parametrize("operation", ["summarize_failures", "inspect_pytest_fixtures"])
@settings(max_examples=12, deadline=None)
@given(
    statuses=st.lists(st.one_of(st.none(), st.integers(0, 255)), max_size=6),
    interruption=st.sampled_from([None, "interrupted", "internal_error"]),
)
@example(statuses=[], interruption=None)
@example(statuses=[None], interruption=None)
@example(statuses=[5], interruption=None)
@example(statuses=[5, 1, None], interruption=None)
@example(statuses=[5, 0], interruption="interrupted")
@example(statuses=[2], interruption="interrupted")
@example(statuses=[5], interruption="internal_error")
def test_pytest_projections_preserve_session_completion(
    operation: str, statuses: list[int | None], interruption: str | None
) -> None:
    reports: list[dict[str, Any]] = [
        {"event": "run_finished", **({"exitstatus": status} if status is not None else {})}
        for status in statuses
    ]
    exit_status = (
        next((status for status in reversed(statuses) if status is not None), None) or None
    )
    if interruption:
        reports.insert(
            0 if interruption == "interrupted" else len(reports), {"event": interruption}
        )
        completion = "interrupted"
    elif not statuses:
        completion = "incomplete"
    else:
        completion = "failed" if exit_status else "complete"
    events = [{"event": "run_started", "run_started_at_ns": 1}, *reports]
    result = _analyze_pytest_events(operation, events)
    metrics = result["blocks"][0]["values"]
    assert metrics["completion"] == completion
    if exit_status is None:
        assert "exit_status" not in metrics
    else:
        assert metrics["exit_status"] == exit_status


@pytest.mark.golden
@pytest.mark.parametrize(
    ("phase", "classification"), [("call", "failed"), ("setup", "errored"), ("teardown", "errored")]
)
def test_pytest_interrupted_retry_metrics_match_diagnostic_classification(
    tmp_path: Path, phase: str, classification: str
) -> None:
    events = tmp_path / "pytest.jsonl"
    payloads = [
        {"event": "test_collected", "nodeid": "test_retry"},
        {"event": "test_phase", "nodeid": "test_retry", "phase": phase, "outcome": "rerun"},
        {"event": "subtest", "nodeid": "pending-failure", "phase": "call", "outcome": "failed"},
        {"event": "subtest", "nodeid": "pending-failure", "phase": "call", "outcome": "passed"},
        {"event": "subtest", "nodeid": "pending-success", "phase": "call", "outcome": "passed"},
        {"event": "interrupted"},
    ]
    events.write_text("\n".join(json.dumps(event) for event in payloads) + "\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "summarize_failures", [PathSource(path=str(events), format="pytest")], {}
        )
    finally:
        runtime.close()
    metrics = result["blocks"][0]["values"]
    assert metrics["completion"] == "interrupted"
    assert metrics["failed"] == 1 + (classification == "failed")
    assert metrics["errored"] == 1 + (classification == "errored")
    assert sum(metrics[key] for key in ("passed", "failed", "skipped", "errored")) == 3
    row = next(row for row in result["blocks"][1]["rows"] if row["nodeid"] == "test_retry")
    assert row["classification"] == classification
    assert row["failing_phase"] == phase
    phases = {
        r["nodeid"]: r["phase_outcomes"] for r in result["blocks"][1]["rows"] if r.get("nodeid")
    }
    assert phases["pending-success"] == {"subtest": "incomplete"}
    assert phases["pending-failure"] == {"subtest": "failed"}


def test_pytest_attempt_boundaries_for_sparse_worker_reports() -> None:
    phases = ("setup", "call", "teardown")
    workers = {f"{first}-{second}": (first, second) for first, second in product(phases, repeat=2)}
    events = [
        {
            "event": "test_phase",
            "nodeid": "same-test",
            "worker_id": worker,
            "phase": sequence[step],
            "outcome": outcome,
        }
        for step, outcome in enumerate(("rerun", "failed"))
        for worker, sequence in workers.items()
    ]
    result = _analyze_pytest_events("summarize_failures", events)
    metrics = result["blocks"][0]["values"]
    assert metrics["executed"] == 9
    assert metrics["retried"] == 6
    rows = result["blocks"][1]["rows"]
    assert len(rows) == len(workers)
    assert {row["worker_id"] for row in rows} == workers.keys()
    same_attempt = {("setup", "call"), ("setup", "teardown"), ("call", "teardown")}
    for row in rows:
        first, second = workers[row["worker_id"]]
        if (first, second) in same_attempt:
            assert row["phase_outcomes"] == {first: "rerun", second: "failed"}
            assert "phase_attempts" not in row
        else:
            assert row["phase_outcomes"] == {second: "failed"}
            history = {first: ["rerun"]}
            history.setdefault(second, []).append("failed")
            assert row["phase_attempts"] == history


def _analyze_pytest_events(operation: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        path.write_text("\n".join(map(json.dumps, events)) + "\n")
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            return runtime.analyze(operation, [PathSource(path=str(path), format="pytest")], {})
        finally:
            runtime.close()


@pytest.mark.parametrize("operation", ["summarize_failures", "inspect_pytest_fixtures"])
@pytest.mark.parametrize("after_finish", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    "malformed",
    [
        {"event": []},
        {"event": "collection_error"},
        {"event": "subtest", "phase": "call", "outcome": "passed"},
        {"event": "subtest", "nodeid": "case", "phase": "setup", "outcome": "passed"},
        {"event": "test_collected", "nodeid": 7},
        {"event": "test_collected", "nodeid": "suite::case\ud800"},
        {"event": "collection_error", "nodeid": "suite\udfff"},
        {
            "event": "test_phase",
            "nodeid": "suite::case\ud800",
            "phase": "call",
            "outcome": "passed",
        },
        {
            "event": "test_phase",
            "nodeid": "suite::case",
            "worker_id": "gw\udfff",
            "phase": "call",
            "outcome": "passed",
        },
        {"event": "test_phase", "phase": "teardown", "outcome": "failed"},
        {"event": "test_phase", "nodeid": "case", "phase": "call"},
        {"event": "test_phase", "nodeid": "case", "phase": "teardown", "outcome": "unknown"},
        {"event": "test_phase", "nodeid": "case", "phase": "other", "outcome": "failed"},
        {
            "event": "test_phase",
            "nodeid": "case",
            "phase": "call",
            "outcome": "failed",
            "worker_id": 1,
        },
    ],
)
def test_malformed_pytest_reports_cannot_disappear_from_a_completed_run(
    operation: str, malformed: dict[str, Any], after_finish: bool
) -> None:
    finish = {"event": "run_finished", "exitstatus": 0}
    with pytest.raises(RuntimeFailure) as failure:
        _analyze_pytest_events(
            operation, [finish, malformed] if after_finish else [malformed, finish]
        )
    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize(
    ("terminal", "classification"),
    [
        ("passed", "passed"),
        ("setup", "errored"),
        ("call", "failed"),
        ("teardown", "errored"),
        ("skipped", "skipped"),
    ],
)
@pytest.mark.parametrize(
    ("previous", "sparse", "subcases"),
    [
        (["call"], True, []),
        (["call"] * 5, True, ["skipped", "passed"]),
        (["setup"], False, ["passed", "passed"]),
        (["call"], False, ["passed", "skipped"]),
        (["teardown", "setup", "call", "call", "setup"], False, ["skipped"]),
    ],
)
def test_pytest_retries_preserve_attempts_and_classify_the_terminal_attempt(
    previous: list[str], terminal: str, classification: str, sparse: bool, subcases: list[str]
) -> None:
    histories: list[dict[str, str]] = []
    final = {"setup": "passed", "call": "passed", "teardown": "passed"}
    for phase in previous:
        attempt = {"call": "rerun"} if sparse else {**final, phase: "rerun"}
        if phase == "setup":
            del attempt["call"]
        histories.append(attempt)
    if terminal == "skipped":
        final = {"setup": "skipped", "teardown": "passed"}
    elif terminal != "passed":
        final[terminal] = "failed"
        if terminal == "setup":
            del final["call"]
    if sparse and terminal == "passed":
        del final["setup"]
    histories.append(final)
    with_subtests: list[dict[str, Any]] = []
    for attempt in histories:
        for phase, outcome in attempt.items():
            event = {"event": "test_phase", "nodeid": "case", "phase": phase, "outcome": outcome}
            outcomes = [] if outcome == "skipped" else subcases.copy()
            if outcome in ("failed", "rerun"):
                outcomes.insert(len(outcomes) // 2, "failed")
            with_subtests.extend(
                {**event, "event": "subtest", "phase": "call", "outcome": value}
                for value in outcomes
            )
            if outcome == "failed":
                event["outcome"] = "passed"
            with_subtests.append(event)
    result = _analyze_pytest_events("summarize_failures", with_subtests)
    metrics = result["blocks"][0]["values"]
    assert metrics["retried"] == len(previous)
    assert metrics["flaky"] == int(terminal == "passed")
    assert metrics[classification] == 1
    rows = result["blocks"][1]["rows"]
    if terminal == "skipped":
        assert rows == []
        return
    (row,) = rows
    assert row["classification"] == ("flaky" if terminal == "passed" else classification)
    assert row["failing_phase"] == (previous[0] if terminal == "passed" else terminal)
    assert row["phase_outcomes"] == final
    assert row["phase_attempts"] == {
        phase: [attempt[phase] for attempt in histories if phase in attempt]
        for phase in ("setup", "call", "teardown")
        if any(phase in attempt for attempt in histories)
    }


@pytest.mark.parametrize("field", ["fixture", "scope", "worker_id", "invocation_id", "nodeid"])
@settings(max_examples=3, deadline=None)
@given(surrogate=st.integers(0xD800, 0xDFFF))
@example(surrogate=0xD800)
def test_fixture_identity_is_validated_outside_the_ranked_rows(field: str, surrogate: int) -> None:
    event = {
        "event": "fixture_phase",
        "phase": "setup",
        "outcome": "passed",
        "fixture": "db",
        "scope": "function",
        "worker_id": "gw0",
        "invocation_id": "last",
        "nodeid": "case",
        "duration_ns": 0,
    }
    # Higher-ranked aggregates fill the worker projection before this invocation.
    prefix = [
        dict(event, fixture=f"fixture{i}", invocation_id=str(i), duration_ns=1)
        for i in range(MAX_ROWS + 1)
    ]
    with pytest.raises(RuntimeFailure) as failure:
        _analyze_pytest_events(
            "inspect_pytest_fixtures", [*prefix, {**event, field: chr(surrogate)}]
        )
    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize(
    ("reports", "nodeid", "expected"),
    [
        ([("setup", "passed", 0)], None, (0, False)),
        ([("setup", "failed", None)], None, (0, False)),
        ([("setup", "passed", 0)], 0, None),
        ([("teardown", "observed", 4)], "", (4, False)),
        ([("teardown", "incomplete", None)], None, (0, False)),
        ([("setup", "failed", 3), ("teardown", "observed", 4)], "case", (7, True)),
        ([("setup", "passed", 0), ("teardown", "observed", 0)], None, (0, True)),
        ([("setup", "xfailed", None), ("teardown", "observed", 5)], None, (5, False)),
        ([("setup", "skipped", 2), ("teardown", "observed", None)], "case", (2, False)),
        ([("setup", "passed", 2), ("teardown", "incomplete", None)], None, (2, False)),
        ([("teardown", "observed", 0), ("setup", "passed", 0)], None, None),
        ([("setup", "passed", 1)] * 2, "case", None),
        ([("teardown", "observed", 1)] * 2, None, None),
        ([("setup", "passed", 1), ("teardown", "observed", 2)] * 2, None, None),
        ([("setup", "observed", None)], "case", None),
        ([("setup", "incomplete", None)], None, None),
        ([("teardown", "passed", 1)], "case", None),
        ([("teardown", "failed", 1)], "case", None),
        ([("teardown", "xfailed", 1)], "case", None),
        ([("teardown", "skipped", 1)], "case", None),
        ([("teardown", "incomplete", 42)], None, None),
        ([("setup", "passed", 0)], 1, None),
    ],
)
def test_fixture_import_accepts_ordered_partial_invocations(
    reports: list[tuple[str, str, int | None]],
    nodeid: str | int | None,
    expected: tuple[int, bool] | None,
) -> None:
    events = [
        {
            "event": "fixture_phase",
            "fixture": "db",
            "nodeid": nodeid,
            "scope": "function",
            "worker_id": "gw0",
            "invocation_id": "gw0:1",
            "phase": phase,
            "outcome": outcome,
            "duration_ns": duration,
        }
        for phase, outcome, duration in reports
    ]
    if expected is not None:
        result = _analyze_pytest_events("inspect_pytest_fixtures", events)
        invocation = result["blocks"][1]["rows"][1]
        assert (invocation["known_work_ns"], invocation["complete"]) == expected
    else:
        with pytest.raises(RuntimeFailure) as failure:
            _analyze_pytest_events("inspect_pytest_fixtures", events)
        assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.golden
@settings(max_examples=12, deadline=None)
@given(
    times=st.lists(
        st.tuples(st.integers(0, 10000), st.none() | st.integers(0, 10000)), min_size=2, max_size=8
    )
)
@example(times=[(10, 5), (12, None)])
def test_pytest_fixture_projection_aggregates_workers_and_preserves_incomplete_runs(
    times: list[tuple[int, int | None]],
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        events = tmp_path / "pytest.jsonl"
        fixture_events: list[dict[str, Any]] = []
        for index, (setup, teardown) in enumerate(times):
            identity = dict(
                event="fixture_phase",
                fixture="database",
                scope="session",
                worker_id=f"gw{index}",
                invocation_id=f"gw{index}:1",
                nodeid="",
            )
            fixture_events.append(
                dict(identity, phase="setup", outcome="passed", duration_ns=setup)
            )
            if teardown is not None:
                fixture_events.append(
                    dict(identity, phase="teardown", outcome="observed", duration_ns=teardown)
                )
        fixture_events.extend(
            [
                dict(
                    event="test_phase",
                    phase="teardown",
                    outcome="failed",
                    worker_id="gw1",
                    nodeid="test_other_worker",
                ),
                dict(event="interrupted"),
            ]
        )
        setup_total = sum(t[0] for t in times)
        teardown_total = sum(t[1] or 0 for t in times)
        incomplete = sum(i == 1 or t[1] is None for i, t in enumerate(times))
        events.write_text("\n".join(json.dumps(event) for event in fixture_events) + "\n")
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = runtime.analyze(
                "inspect_pytest_fixtures", [PathSource(path=str(events), format="pytest")], {}
            )
        finally:
            runtime.close()

        metrics = result["blocks"][0]["values"]
        assert metrics["completion"] == "interrupted"
        assert metrics["worker_count"] == len(times)
        assert metrics["invocation_count"] == len(times)
        assert metrics["incomplete_invocation_count"] == incomplete
        aggregate = result["blocks"][1]["rows"][0]
        assert aggregate == {
            "row_kind": "fixture_aggregate",
            "fixture": "database",
            "scope": "session",
            "invocation_count": len(times),
            "worker_count": len(times),
            "setup_work_ns": setup_total,
            "teardown_work_ns": teardown_total,
            "known_work_ns": setup_total + teardown_total,
            "incomplete_invocation_count": incomplete,
        }


@pytest.mark.process
def test_advertised_pytest_capture_example_runs_the_named_fixture_workflow(tmp_path: Path) -> None:
    (tmp_path / "test_workload.py").write_text(
        "import pytest\n@pytest.fixture\ndef answer():\n    return 42\n"
        "def test_work(answer):\n    assert answer == 42\n"
    )
    example = capture_example(OPERATION_BY_NAME["inspect_pytest_fixtures"])
    example["target"]["argv"][0] = sys.executable
    example["target"]["cwd"] = str(tmp_path)

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(**example["target"], provider_id=example["provider"]["kind"]),
                "inspect_pytest_fixtures",
            )
            assert result["capture"]["outcome"]["status"] == "succeeded"
            assert result["provider"]["id"] == "pytest"
            assert any(row.get("fixture") == "answer" for row in result["blocks"][1]["rows"])
        finally:
            runtime.close()

    anyio.run(exercise)


def test_pytest_completion_model_reaches_a_fixed_point() -> None:
    from collections import deque

    from flameox.providers.pytest_session import Running, SessionState, completion_metrics, observe

    # Compare the reducer to facts about event histories. Explore every edge from
    # each reachable pair, stopping only when an additional step adds no new pair.
    events: list[dict[str, Any]] = [
        {"event": kind} for kind in ("test_phase", "interrupted", "internal_error", "run_finished")
    ] + [{"event": "run_finished", "exitstatus": value} for value in (False, 0, 1, 5)]
    type Facts = tuple[bool, bool, int | None]
    start: tuple[SessionState, Facts] = (Running.ACTIVE, (False, False, None))
    queue = deque([start])
    seen = {start}
    while queue:
        state, (had_finish, had_interrupt, last_valid_code) = queue.popleft()
        for event in events:
            finished = had_finish or event["event"] == "run_finished"
            interrupted = had_interrupt or event["event"] in ("interrupted", "internal_error")
            reported = event.get("exitstatus")
            code = reported if type(reported) is int else last_valid_code
            expected = "incomplete"
            if interrupted:
                expected = "interrupted"
            elif finished:
                expected = "failed" if code else "complete"
            after = observe(state, event)
            assert completion_metrics(after) == {
                "completion": expected,
                **({"exit_status": code} if code else {}),
            }
            node = (after, (finished, interrupted, code))
            if node not in seen:
                queue.append(node)
                seen.add(node)


@pytest.mark.parametrize("format_name", ["pytest", "observations"])
@pytest.mark.parametrize("malformed", [False, True], ids=["valid", "malformed"])
def test_reliability_reads_admitted_event_bytes(
    tmp_path: Path, format_name: str, malformed: bool
) -> None:
    def report(digit: int) -> bytes:
        events: list[dict[str, object]]
        if format_name == "pytest":
            nodeid = f"native.py::test_{digit}"
            events = [
                {"event": "test_collected", "nodeid": nodeid},
                {"event": "test_phase", "nodeid": nodeid, "phase": "call", "outcome": "failed"},
                {"event": "run_finished"},
            ]
        else:
            events = [
                {"name": "work", "phase": None, "monotonic_ns": 0, "values": {"count": digit}}
            ]
        return ("\n".join(map(json.dumps, events)) + "\n").encode()

    artifact = tmp_path / "native.jsonl"
    admitted, revised = report(2), report(3)
    if malformed:
        if format_name == "pytest":
            nodeid = json.dumps("native.py::test_2").encode()
            revised = admitted.replace(nodeid, b"0".ljust(len(nodeid)), 1)
        else:
            revised = admitted.replace(b'"phase": null', b'"phase": true', 1)
    artifact.write_bytes(admitted)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    source = [PathSource(path=str(artifact), format=format_name)]
    try:
        assert_rejects_revision(
            runtime, runtime.reliability, "summarize_failures", source[0], artifact, revised
        )
        cases = [(admitted, 2)]
        if malformed:
            artifact.write_bytes(revised)
            with pytest.raises(RuntimeFailure) as invalid:
                runtime.analyze("summarize_failures", source, {})
            assert invalid.value.code == "DECODE_FAILURE"
        else:
            cases.append((revised, 3))
        for payload, expected in cases:
            artifact.write_bytes(payload)
            result = runtime.analyze("summarize_failures", source, {})
            [row] = result["blocks"][1]["rows"]
            if format_name == "pytest":
                assert row["nodeid"] == f"native.py::test_{expected}"
            else:
                assert row["values"]["count"] == expected
    finally:
        runtime.close()
