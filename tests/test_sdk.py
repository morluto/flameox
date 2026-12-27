from __future__ import annotations

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from multiprocessing.synchronize import Event
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Literal
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.adapters.torch_profiler import decode_config, encode_config
from flameox.atomic import atomic_write_json
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure, TorchProfilerCaptureArguments
from flameox.sdk import observe, phase, torch_profiler


def _append_series(
    output: str,
    name: str,
    paused: Event | None,
    release: Event | None,
    *,
    sample: int = 1,
) -> None:
    from flameox import benchmark_output
    from flameox.benchmark_samples import BenchmarkSeries

    def pause_before_replacement(path: Path, payload: object, **kwargs: Any) -> None:
        if paused is not None and release is not None:
            paused.set()
            assert release.wait(timeout=30)
        atomic_write_json(path, payload, **kwargs)

    with ExitStack() as controls:
        if paused is not None and release is not None:
            controls.enter_context(
                patch.object(benchmark_output, "atomic_write_json", pause_before_replacement)
            )
        benchmark_output.append_torch_benchmark_document(
            Path(output),
            producer_version="test",
            benchmarks=(
                BenchmarkSeries(
                    name=name,
                    unit="ns",
                    measurement_clock="host_monotonic",
                    synchronization="not_required",
                    samples=(sample,),
                ),
            ),
        )


@pytest.mark.e2e
@pytest.mark.process
def test_capture_analyzes_real_sdk_observations(tmp_path: Path) -> None:
    executable = str(Path(sys.executable).with_name("flameox"))
    environment = {**os.environ, "FLAMEOX_DATA_DIR": str(tmp_path / "evidence")}
    script = (
        "from flameox.sdk import observe, phase, torch_profiler\n"
        "with phase('compile'):\n"
        "    observe('compiled', duration_ns=12)\n"
        "observe('finished')\n"
    )

    result = subprocess.run(
        [
            executable,
            "capture",
            "--provider",
            "observations",
            "--operation",
            "summarize_failures",
            "--cwd",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            script,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout)["blocks"][1]["rows"]
    assert [(row["name"], row["phase"]) for row in rows] == [
        ("flameox.phase.start", "compile"),
        ("compiled", "compile"),
        ("flameox.phase.end", "compile"),
        ("finished", None),
    ]
    assert rows[1]["values"] == {"duration_ns": 12}

    # The CLI owns the machine-readable failure on stderr.
    artifact = tmp_path / "invalid.jsonl"
    artifact.write_text('{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":1e999}}\n')
    rejected = subprocess.run(
        [executable, "analyze", "summarize_failures", str(artifact), "--format", "observations"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert rejected.returncode == 1
    assert rejected.stdout == ""
    assert json.loads(rejected.stderr)["code"] == "DECODE_FAILURE"


@pytest.mark.e2e
@pytest.mark.process
@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX fork")
@settings(max_examples=3, deadline=None)
@given(counts=st.lists(st.integers(1, 5), min_size=1, max_size=3))
@example(counts=[1])
@example(counts=[5, 1, 3])
def test_forked_workload_records_observations_while_parent_writer_is_active(
    counts: list[int],
) -> None:
    with TemporaryDirectory() as directory:
        _fork_observers(Path(directory).resolve(), counts)


def _fork_observers(tmp_path: Path, counts: list[int]) -> None:
    executable = str(Path(sys.executable).with_name("flameox"))
    script = (
        "import os, threading\n"
        "from pathlib import Path\n"
        "from flameox.sdk import observe\n"
        "destination = Path(os.environ['FLAMEOX_OBSERVATIONS_PATH'])\n"
        "root = os.getpid()\n"
        "paused, release = threading.Event(), threading.Event()\n"
        "native_open = os.open\n"
        "def pause_parent_writer(path, flags, *args, **kwargs):\n"
        "    if os.getpid() == root and path == destination and flags & os.O_APPEND:\n"
        "        paused.set()\n"
        "        assert release.wait(5)\n"
        "    return native_open(path, flags, *args, **kwargs)\n"
        "os.open = pause_parent_writer\n"
        "writer = threading.Thread(target=observe, args=('parent',))\n"
        "writer.start()\n"
        "assert paused.wait(5)\n"
        "children = []\n"
        f"for index, count in enumerate({counts!r}):\n"
        "    child = os.fork()\n"
        "    if child == 0:\n"
        "        for seq in range(count):\n"
        "            observe(f'child-{index}-{seq}')\n"
        "        os._exit(0)\n"
        "    children.append(child)\n"
        "release.set()\n"
        "writer.join()\n"
        "for child in children:\n"
        "    _, status = os.waitpid(child, 0)\n"
        "    assert os.waitstatus_to_exitcode(status) == 0\n"
    )
    result = subprocess.run(
        [
            executable,
            "capture",
            "--provider",
            "observations",
            "--operation",
            "summarize_failures",
            "--cwd",
            str(tmp_path),
            "--workload-budget",
            '{"timeout_seconds": 4}',
            "--",
            sys.executable,
            "-c",
            script,
        ],
        env={**os.environ, "FLAMEOX_DATA_DIR": str(tmp_path / "evidence")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    capture = json.loads(result.stdout)
    assert capture["capture"]["executions"][0]["status"] == "succeeded"
    expected = ["parent"] + [
        f"child-{index}-{seq}" for index, count in enumerate(counts) for seq in range(count)
    ]
    assert sorted(row["name"] for row in capture["blocks"][1]["rows"]) == sorted(expected)


def _read_observation_values(path: Path) -> list[object]:
    with closing(AnalysisRuntime(evidence_directory=path.parent / "evidence")) as runtime:
        result = runtime.analyze(
            "summarize_failures", [PathSource(path=str(path), format="observations")], {}
        )
        return [row["values"] for row in result["blocks"][1]["rows"]]


# Envelope accepted by the workload SDK before the provider and SDK shared a model.
_LEGACY_PROFILER_CONFIG = (
    '{"mode":"sdk","activities":["cpu"],'
    '"schedule":{"wait":0,"warmup":0,"active":1,"skip_first":0,"repeat":2},'
    '"record_shapes":false,"profile_memory":false,"with_stack":false,'
    '"with_flops":false,"with_modules":false}'
)


@st.composite
def _invalid_profiler_setting(draw: st.DrawFn) -> str:
    config = json.loads(_LEGACY_PROFILER_CONFIG)
    if draw(st.booleans()):
        field = draw(st.sampled_from(("wait", "warmup", "active", "skip_first")))
        config["schedule"][field] = draw(st.integers(-1000, -1))
    else:
        field = draw(
            st.sampled_from(
                ("record_shapes", "profile_memory", "with_stack", "with_flops", "with_modules")
            )
        )
        config[field] = draw(st.sampled_from(("false", 0, 1)))
    return json.dumps(config)


@settings(max_examples=16, deadline=None)
@given(raw=_invalid_profiler_setting())
@example(raw=_LEGACY_PROFILER_CONFIG.replace('["cpu"]', '["cpu","unknown"]'))
@example(raw=_LEGACY_PROFILER_CONFIG.replace('"wait":0', '"wait":true'))
@example(raw=_LEGACY_PROFILER_CONFIG.replace('"wait":0,', ""))
@example(raw=_LEGACY_PROFILER_CONFIG.replace('"schedule":{"wait":0,', '"wait":0,"schedule":{'))
@example(raw=_LEGACY_PROFILER_CONFIG.replace('"mode":"sdk"', '"mode":"sdk","mode":"sdk"'))
@example(raw=_LEGACY_PROFILER_CONFIG.replace('"mode":"sdk"', '"mode":"sdk","unknown":false'))
def test_invalid_profiler_settings_fail_before_creating_output_or_entering_workload(
    raw: str,
) -> None:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "trace"
        with (
            patch.dict(
                os.environ,
                {
                    "FLAMEOX_TORCH_PROFILER_CONFIG": raw,
                    "FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT": str(output),
                },
            ),
            pytest.raises(RuntimeError, match="configuration is invalid"),
            torch_profiler(),
        ):
            pytest.fail("invalid profiler configuration entered the workload")
        assert not output.exists()


@settings(max_examples=8)
@given(raw=st.integers(1, 256).map(lambda threads: f'{{"num_threads":1,"num_threads":{threads}}}'))
@example(raw='{"max_samples":2,"max_samples":2}')
@example(raw='{"cuda_event_timing":true,"cuda_event_timing":false}')
@example(raw="[" * 2000 + "]" * 2000)
def test_invalid_benchmark_configuration_fails_before_the_workload(raw: str) -> None:
    from flameox.sdk import torch_benchmark

    with TemporaryDirectory() as directory:
        output = Path(directory) / "samples.json"
        with (
            patch.dict(
                os.environ, FLAMEOX_TORCH_BENCHMARK_CONFIG=raw, FLAMEOX_BENCHMARK_OUTPUT=str(output)
            ),
            pytest.raises(RuntimeError, match="configuration is invalid"),
        ):
            torch_benchmark(
                "work", lambda: pytest.fail("invalid configuration entered the workload")
            )
        assert not output.exists()


@pytest.mark.skipif(os.name != "posix", reason="Uses native directory aliases and rename")
@pytest.mark.parametrize("change", ["retarget", "replace-directory"])
@settings(max_examples=3, deadline=None)
@given(tag=st.integers(1, 100))
@example(tag=1)
def test_benchmark_publication_stays_with_the_directory_locked_before_reading(
    change: str, tag: int
) -> None:
    from flameox import benchmark_output

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        primary, alternate, selected, displaced = (
            root / name for name in ("primary", "alternate", "selected", "displaced")
        )
        primary.mkdir()
        alternate.mkdir()
        if change == "retarget":
            selected.symlink_to(primary, target_is_directory=True)
            original_root = primary
        else:
            selected = primary
            original_root = displaced
        name = "samples.json"
        _append_series(str(primary / name), f"baseline-{tag}", None, None)
        _append_series(str(alternate / name), f"other-{tag}", None, None)
        baseline = (primary / name).read_bytes()
        unrelated = (alternate / name).read_bytes()

        def switch_parent(path: Path, payload: object, **kwargs: Any) -> None:
            if change == "retarget":
                selected.unlink()
                selected.symlink_to(alternate, target_is_directory=True)
            else:
                primary.rename(displaced)
                alternate.rename(primary)
            atomic_write_json(path, payload, **kwargs)

        with (
            patch.object(benchmark_output, "atomic_write_json", switch_parent),
            pytest.raises(OSError),
        ):
            _append_series(str(selected / name), f"new-{tag}", None, None)
        assert (original_root / name).read_bytes() == baseline
        assert (selected / name).read_bytes() == unrelated

        _append_series(str(selected / name), f"retry-{tag}", None, None)
        result = json.loads((selected / name).read_bytes())
        assert [series["name"] for series in result["benchmarks"]] == [
            f"other-{tag}",
            f"retry-{tag}",
        ]
        assert (original_root / name).read_bytes() == baseline


@pytest.mark.process
@pytest.mark.requires_torch
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires native FIFOs")
def test_benchmark_append_rejects_a_fifo_without_waiting_for_a_writer(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    output = tmp_path / "samples.json"
    os.mkfifo(output)
    program = """
from flameox.sdk import torch_benchmark
try:
    torch_benchmark("benchmark", lambda: 1)
except RuntimeError as error:
    assert "benchmark output is not a valid benchmark document" in str(error), error
else:
    raise AssertionError("Benchmark append accepted the FIFO")
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=dict(
            os.environ,
            FLAMEOX_TORCH_BENCHMARK_CONFIG='{"min_run_time_seconds":0.01,"max_samples":2}',
            FLAMEOX_BENCHMARK_OUTPUT=str(output),
        ),
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_fifo()


@pytest.mark.parametrize("change", ["rewrite-output", "create-output", "replace-lock"])
@pytest.mark.parametrize(
    "readback", [0, 1, 2], ids=["before-staging", "first-readback", "final-readback"]
)
@settings(max_examples=5, deadline=None)
@given(sample=st.integers(0, 1000))
def test_benchmark_append_preserves_changes_made_after_reading(
    change: str, readback: int, sample: int
) -> None:
    from flameox import atomic, benchmark_output
    from flameox.filesystem import owned_binary_stream

    with TemporaryDirectory() as directory:
        root = Path(directory)
        output, independent = root / "benchmark-samples.json", root / "independent.json"
        lock = output.with_name(f".{output.name}.lock")
        if change != "create-output":
            _append_series(str(output), "original", None, None)
        _append_series(str(independent), "independent", None, None)
        expected = output.read_bytes() if change == "replace-lock" else independent.read_bytes()

        def alter_output() -> None:
            if change == "replace-lock":
                lock.rename(root / "retired.lock")
                lock.touch()
            else:
                output.write_bytes(expected)

        def alter_then_write(path: Path, document: object, **kwargs: Any) -> None:
            alter_output()
            atomic_write_json(path, document, **kwargs)

        reads = 0

        @contextmanager
        def change_during_readback(
            descriptor: int, mode: Literal["rb", "wb"]
        ) -> Iterator[BinaryIO]:
            nonlocal reads
            with owned_binary_stream(descriptor, mode) as stream:
                if mode == "rb":
                    reads += 1
                    if reads == readback:
                        alter_output()
                yield stream

        mutation = (
            patch.object(atomic, "owned_binary_stream", change_during_readback)
            if readback
            else patch.object(benchmark_output, "atomic_write_json", alter_then_write)
        )
        with mutation, pytest.raises(OSError):
            _append_series(str(output), "interrupted", None, None, sample=sample)
        assert output.read_bytes() == expected
        _append_series(str(output), "retry", None, None)
        names = [series["name"] for series in json.loads(output.read_bytes())["benchmarks"]]
        assert names == ["original" if change == "replace-lock" else "independent", "retry"]


@given(
    entry=st.sampled_from([["-m", "pytest"], ["-c", "raise SystemExit(0)"], ["script.py"]]),
    tail=st.lists(
        st.sampled_from(["-q", "--", "--output", "", "space here", "{literal}"]), max_size=8
    ),
    warmup=st.integers(0, 10000),
)
@example(entry=["-m", "pytest"], tail=["-q", "--", ""], warmup=0)
def test_provider_profiler_envelope_round_trips_through_the_existing_sdk_format(
    entry: list[str], tail: list[str], warmup: int
) -> None:
    from flameox.providers.capture import build_capture_invocation

    args = TorchProfilerCaptureArguments(activities=["cpu"], warmup=warmup)
    argv = [sys.executable, *entry, *tail]
    invocation = build_capture_invocation(
        "torch-profiler", argv.copy(), {}, args, Path.cwd(), lambda _, name: name
    )
    assert invocation.argv == tuple(argv)
    assert invocation.returncode_scope == "workload"
    expected = json.loads(_LEGACY_PROFILER_CONFIG)
    expected["schedule"].update(repeat=1, warmup=warmup)
    encoded = invocation.environment["FLAMEOX_TORCH_PROFILER_CONFIG"]
    assert json.loads(encoded) == expected
    assert decode_config(encoded) == (args, 1)


@pytest.mark.optional
@pytest.mark.requires_torch
@pytest.mark.parametrize("steps", range(3))
def test_legacy_profiler_envelope_records_each_requested_cycle(tmp_path: Path, steps: int) -> None:
    torch = pytest.importorskip("torch")
    # A native trace may be flushed on close even when the final step was missing.
    with ExitStack() as workload:
        if steps < 2:
            workload.enter_context(pytest.raises(RuntimeError, match=f"completed {steps} of 2"))
        with (
            patch.dict(
                os.environ,
                FLAMEOX_TORCH_PROFILER_CONFIG=_LEGACY_PROFILER_CONFIG,
                FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT=str(tmp_path),
            ),
            torch_profiler() as session,
        ):
            for step in range(2):
                torch.ones(3).sum()
                if step == steps:
                    break
                session.step()
    traces = sorted(tmp_path.iterdir())
    assert [p.name for p in traces] == [
        f"torch-trace-cycle-{cycle:04d}.json" for cycle in range(min(steps + 1, 2))
    ]
    assert all(json.loads(p.read_bytes())["traceEvents"] for p in traces)


@pytest.mark.parametrize(
    "invalid_field",
    [
        {"name": ""},
        {"phase": "p" * 201},
        {"monotonic_ns": True},
        {"values": {"x": float("nan")}},
        {"values": {"x": "\ud800"}},
        {"values": {"\ud800": "x"}},
        {"values": {"x": "x" * (16 * 1024)}},
    ],
    ids=[
        "empty-name",
        "long-phase",
        "bool-timestamp",
        "nan",
        "invalid-text",
        "invalid-key",
        "large-line",
    ],
)
def test_imported_observations_enforce_the_sdk_bounds(
    tmp_path: Path, invalid_field: dict[str, object]
) -> None:
    event = {"name": "event", "phase": None, "monotonic_ns": 1, "values": {}, **invalid_field}
    artifact = tmp_path / "invalid.jsonl"
    artifact.write_text(json.dumps(event) + "\n")
    with pytest.raises(RuntimeFailure) as rejected:
        _read_observation_values(artifact)
    assert rejected.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize("shape", ["array", "object", "nesting"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_observation_writer_and_reader_enforce_collection_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, offset: int
) -> None:
    value: object
    if shape == "array":
        value = list(range(256 + offset))
    elif shape == "object":
        value = {str(i): i for i in range(256 + offset)}
    else:
        # The outer values object is at depth zero; its child is at depth one.
        value = "leaf"
        for _ in range(7 + offset):
            value = [value]
    values = {"sample": value}
    event = {"name": "sample", "phase": None, "monotonic_ns": 1, "values": values}
    native_bytes = (json.dumps(event) + "\n").encode()
    imported = tmp_path / "imported.jsonl"
    imported.write_bytes(native_bytes)
    written = tmp_path / "sdk.jsonl"
    monkeypatch.setenv("FLAMEOX_OBSERVATIONS_PATH", str(written))
    observe("before")
    before = written.read_bytes()

    if offset > 0:
        with pytest.raises(ValueError):
            observe("sample", **values)
        assert written.read_bytes() == before
        with pytest.raises(RuntimeFailure) as rejected:
            _read_observation_values(imported)
        assert rejected.value.code == "DECODE_FAILURE"
    else:
        observe("sample", **values)
        assert [json.loads(line)["values"] for line in written.read_bytes().splitlines()] == [
            {},
            values,
        ]
        assert _read_observation_values(imported) == [values]
    assert imported.read_bytes() == native_bytes


@pytest.mark.process
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX FIFO and symlink support")
@pytest.mark.parametrize("occupant", ["fifo", "symlink", "fifo-during-open"])
def test_observation_writer_rejects_nonregular_sinks_and_can_recover(
    tmp_path: Path, occupant: str
) -> None:
    destination = tmp_path / "observations.jsonl"
    unrelated = tmp_path / "unrelated.jsonl"
    unrelated.write_bytes(b"existing native bytes\n")
    if occupant == "fifo":
        os.mkfifo(destination)
    elif occupant == "symlink":
        destination.symlink_to(unrelated)
    else:
        destination.write_bytes(b"regular sink\n")
    script = (
        "import os\n"
        "from pathlib import Path\n"
        "from sys import argv\n"
        "from unittest.mock import patch\n"
        "from flameox.sdk import observe\n"
        "destination = Path(argv[1])\n"
        "native_open = os.open\n"
        "def swap_before_open(path, flags, *args, **kwargs):\n"
        "    if path == destination and argv[2] == 'fifo-during-open':\n"
        "        destination.unlink()\n"
        "        os.mkfifo(destination)\n"
        "    return native_open(path, flags, *args, **kwargs)\n"
        "try:\n"
        "    with patch.object(os, 'open', swap_before_open):\n"
        "        observe('rejected')\n"
        "except OSError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('observe accepted a nonregular sink')\n"
        "destination.unlink()\n"
        "observe('recovered', count=1)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script, str(destination), occupant],
        env={**os.environ, "FLAMEOX_OBSERVATIONS_PATH": str(destination)},
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert unrelated.read_bytes() == b"existing native bytes\n"
    [event] = destination.read_bytes().splitlines()
    assert json.loads(event)["name"] == "recovered"
    assert _read_observation_values(destination) == [{"count": 1}]


@pytest.mark.skipif(os.name == "nt", reason="Requires renaming an open file")
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=20))
def test_observation_writer_rejects_a_sink_replaced_during_open(name: str) -> None:
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "observations.jsonl"
        displaced = destination.with_suffix(".displaced")
        prior = b"previous observations\n"
        replacement = b"replacement observations\n"
        destination.write_bytes(prior)
        native_open = os.open

        def replace_during_open(path: Path, flags: int, mode: int) -> int:
            descriptor = native_open(path, flags, mode)
            assert path == destination
            destination.rename(displaced)
            destination.write_bytes(replacement)
            return descriptor

        with (
            patch.dict(os.environ, {"FLAMEOX_OBSERVATIONS_PATH": str(destination)}),
            patch.object(os, "open", replace_during_open),
            pytest.raises(OSError),
        ):
            observe(name)
        assert displaced.read_bytes() == prior
        assert destination.read_bytes() == replacement


@given(
    st.lists(st.sampled_from(("load", "build", "emit")), max_size=8), st.booleans(), st.booleans()
)
@example(["load", "build"], True, True)
def test_nested_observations_restore_the_enclosing_phase(
    names: list[str], fail_body: bool, fail_close: bool
) -> None:
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "events.jsonl"
        primary = ArithmeticError("workload failed")
        with patch.dict(os.environ, {"FLAMEOX_OBSERVATIONS_PATH": str(destination)}):
            with ExitStack() as workload:
                body_failure = (
                    workload.enter_context(pytest.raises(ArithmeticError)) if fail_body else None
                )
                if not fail_body and fail_close and names:
                    workload.enter_context(pytest.raises(OSError))
                with ExitStack() as phases:
                    for name in names:
                        phases.enter_context(phase(name))
                    observe("inside")
                    if fail_close:
                        os.environ["FLAMEOX_OBSERVATIONS_PATH"] = directory
                    if fail_body:
                        raise primary
            if body_failure is not None:
                assert body_failure.value is primary
            os.environ["FLAMEOX_OBSERVATIONS_PATH"] = str(destination)
            observe("outside")
        events = [json.loads(line) for line in destination.read_bytes().splitlines()]
    if fail_body and fail_close:
        notes = getattr(primary, "__notes__", [])
        assert len(notes) == len(names)
        assert all(
            "phase-end" in note and "Error" in note and directory not in note for note in notes
        )
    assert [(event["name"], event["phase"]) for event in events] == [
        *(("flameox.phase.start", name) for name in names),
        ("inside", names[-1] if names else None),
        *(("flameox.phase.end", name) for name in reversed(names) if not fail_close),
        ("outside", None),
    ]


@pytest.mark.skipif(not hasattr(os, "pathconf"), reason="Requires a native filename limit")
@settings(max_examples=6, deadline=None)
@given(slack=st.integers(min_value=0, max_value=4), sample=st.integers(0, 1024))
def test_benchmark_append_accepts_a_native_limit_output_name(slack: int, sample: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        limit = os.pathconf(root, "PC_NAME_MAX")
        if limit < 10:
            pytest.skip("Requires a finite native filename limit")
        output = root / ("n" * (limit - slack))
        output.touch()
        output.unlink()

        _append_series(str(output), "first", None, None, sample=sample)
        _append_series(str(output), "second", None, None, sample=sample + 1)

        document = json.loads(output.read_bytes())
        assert [(series["name"], series["samples"]) for series in document["benchmarks"]] == [
            ("first", [sample]),
            ("second", [sample + 1]),
        ]


@pytest.mark.process
@pytest.mark.parametrize("long_name", [False, True], ids=["ordinary-name", "native-limit"])
def test_benchmark_publication_waits_for_a_paused_writer(tmp_path: Path, long_name: bool) -> None:
    if long_name and not hasattr(os, "pathconf"):
        pytest.skip("Requires a native filename limit")
    name = "samples.json"
    if long_name:
        limit = os.pathconf(tmp_path, "PC_NAME_MAX")
        if limit < len(name):
            pytest.skip("Requires a finite native filename limit")
        name = "n" * (limit - len(".json")) + ".json"
    output = tmp_path / name
    marker = tmp_path / "case-probe"
    marker.touch()
    second_output = tmp_path / name.upper() if marker.with_name("CASE-PROBE").exists() else output
    marker.unlink()
    context = multiprocessing.get_context("spawn")
    paused, release = context.Event(), context.Event()
    first = context.Process(target=_append_series, args=(str(output), "first", paused, release))
    second = context.Process(target=_append_series, args=(str(second_output), "second", None, None))
    try:
        first.start()
        assert paused.wait(timeout=30)
        second.start()
        # The second writer must not read or publish while the first holds the document.
        second.join(timeout=2)
        assert second.is_alive()
        assert not output.exists()
        release.set()
        for writer in (first, second):
            writer.join(timeout=30)
            assert writer.exitcode == 0
    finally:
        release.set()
        for writer in (first, second):
            if writer.is_alive():
                writer.kill()
                writer.join()
    names = [item["name"] for item in json.loads(output.read_bytes())["benchmarks"]]
    assert names == ["first", "second"]


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises the previous POSIX lock protocol")
def test_managed_benchmark_waits_for_the_previous_sdk_lock(tmp_path: Path) -> None:
    import fcntl

    output = tmp_path / "benchmark-samples.json"
    record = tmp_path / ".benchmark-samples.json.lock"
    attempted = tmp_path / "attempted"
    program = """
import fcntl
import os
import sys
from pathlib import Path
from flameox.benchmark_output import append_torch_benchmark_document
from flameox.benchmark_samples import BenchmarkSeries

output, record, attempted = map(Path, sys.argv[1:])
identity = record.stat()
native_lock = fcntl.flock
def observe_lock(descriptor, mode):
    if os.path.samestat(os.fstat(descriptor), identity):
        attempted.touch()
    return native_lock(descriptor, mode)
fcntl.flock = observe_lock
append_torch_benchmark_document(output, producer_version="test", benchmarks=(
    BenchmarkSeries(name="retained", unit="ns", measurement_clock="host_monotonic",
                    synchronization="not_required", samples=(1,)),
))
"""
    with record.open("xb") as previous:
        fcntl.flock(previous.fileno(), fcntl.LOCK_EX)
        with subprocess.Popen(
            [sys.executable, "-c", program, str(output), str(record), str(attempted)],
            stderr=subprocess.PIPE,
            text=True,
        ) as current:
            try:
                expires = time.monotonic() + 8
                while (
                    current.poll() is None and not attempted.exists() and time.monotonic() < expires
                ):
                    time.sleep(0.01)
                assert attempted.exists(), "the current SDK did not open the previous lock"
                assert current.poll() is None and not output.exists()
            finally:
                fcntl.flock(previous.fileno(), fcntl.LOCK_UN)
                try:
                    _, stderr = current.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    current.kill()
                    current.communicate()
                    raise
            assert current.returncode == 0, stderr
    assert [series["name"] for series in json.loads(output.read_bytes())["benchmarks"]] == [
        "retained"
    ]


@pytest.mark.process
@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX fork")
@pytest.mark.parametrize("parent_exits", [False, True], ids=["commits", "exits"])
@settings(max_examples=4, deadline=None)
@given(sample=st.integers(0, 1024))
@example(sample=0)
def test_forked_benchmark_writer_can_publish_after_its_parent_releases_the_lock(
    parent_exits: bool, sample: int
) -> None:
    script = """
import fcntl
import os
import sys
import threading
from pathlib import Path

from flameox import benchmark_output
from flameox.benchmark_samples import BenchmarkSeries

output = Path(sys.argv[1])
parent_exits = sys.argv[2] == 'True'
sample = int(sys.argv[3])

def append(name, value):
    benchmark_output.append_torch_benchmark_document(
        output,
        producer_version='fixture',
        benchmarks=(BenchmarkSeries(
            name=name, unit='ns', measurement_clock='host_monotonic',
            synchronization='not_required', samples=(value,),
        ),),
    )

append('existing', sample)
commit = benchmark_output.atomic_write_json
paused, release = threading.Event(), threading.Event()
def hold_parent(path, document, **kwargs):
    paused.set()
    assert release.wait(10)
    commit(path, document, **kwargs)
benchmark_output.atomic_write_json = hold_parent

writer = threading.Thread(target=append, args=('parent', sample + 1))
writer.start()
assert paused.wait(10)
checked_read, checked_write = os.pipe()
child = os.fork()
if child == 0:
    os.close(checked_read)
    flock = fcntl.flock
    def check_parent_still_owns_lock(descriptor, operation):
        try:
            flock(descriptor, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            os.write(checked_write, b'1')
        else:
            raise AssertionError('child acquired the still-active parent lock')
        finally:
            os.close(checked_write)
        return flock(descriptor, operation)

    fcntl.flock = check_parent_still_owns_lock
    benchmark_output.atomic_write_json = commit
    append('child', sample + 2)
    os._exit(0)
os.close(checked_write)
assert os.read(checked_read, 1) == b'1'
os.close(checked_read)
if parent_exits:
    os._exit(0)
release.set()
writer.join(10)
assert not writer.is_alive()
_, status = os.waitpid(child, 0)
assert os.waitstatus_to_exitcode(status) == 0
"""
    with TemporaryDirectory() as directory:
        output = Path(directory) / "samples.json"
        with subprocess.Popen(
            [sys.executable, "-c", script, str(output), str(parent_exits), str(sample)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as workload:
            try:
                _, stderr = workload.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(workload.pid, signal.SIGKILL)
                _, stderr = workload.communicate()
                pytest.fail(f"Benchmark publisher stalled after fork. Child output: {stderr}")
        assert workload.returncode == 0, stderr
        records = json.loads(output.read_bytes())["benchmarks"]
        expected = [
            ("existing", [sample]),
            *([] if parent_exits else [("parent", [sample + 1])]),
            ("child", [sample + 2]),
        ]
        assert [(series["name"], series["samples"]) for series in records] == expected


@pytest.mark.optional
@pytest.mark.requires_torch
@pytest.mark.parametrize("interrupt", [None, ArithmeticError, SystemExit])
@settings(max_examples=6, deadline=None)
@given(names=st.lists(st.text(alphabet="abc012", min_size=1, max_size=8), min_size=1, max_size=4))
@example(names=["first", "second"])
def test_profiler_handle_expires_across_later_sessions(
    names: list[str], interrupt: type[BaseException] | None
) -> None:
    torch = pytest.importorskip("torch")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        observations = root / "observations.jsonl"
        # Leave the last recording active on SystemExit so export must happen during cleanup.
        active = len(names) + int(interrupt is SystemExit)
        config = TorchProfilerCaptureArguments(activities=["cpu"], warmup=0, active=active)
        with patch.dict(
            os.environ,
            FLAMEOX_OBSERVATIONS_PATH=str(observations),
            FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT=str(root / "first"),
            FLAMEOX_TORCH_PROFILER_CONFIG=encode_config(config),
        ):
            with ExitStack() as workload:
                if interrupt:
                    workload.enter_context(pytest.raises(interrupt))
                with torch_profiler() as session:
                    deferred = []
                    for name in names:
                        deferred.append(session.phase(f"deferred-{name}"))
                        with session.phase(name):
                            torch.ones(1)
                        session.step()
                    if interrupt:
                        raise interrupt(0)

            # A successful SystemExit must finalize the same native trace as normal return (#311).
            trace = json.loads((root / "first" / "torch-trace-cycle-0000.json").read_bytes())
            assert [
                event["name"]
                for event in trace["traceEvents"]
                if event.get("name", "").startswith("flameox.phase:")
            ] == [f"flameox.phase:{name}" for name in names]

            before = observations.read_bytes()
            events = [json.loads(line) for line in before.splitlines()]
            assert [(event["name"], event["phase"]) for event in events] == [
                (f"flameox.phase.{boundary}", name)
                for name in names
                for boundary in ("start", "end")
            ]
            with pytest.raises(RuntimeError, match="session is closed"):
                session.step()

            replacement_config = TorchProfilerCaptureArguments(activities=["cpu"], warmup=0)
            with (
                patch.dict(
                    os.environ,
                    FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT=str(root / "second"),
                    FLAMEOX_TORCH_PROFILER_CONFIG=encode_config(replacement_config),
                ),
                torch_profiler() as replacement,
            ):
                for delayed in (*deferred, session.phase("created-after-close")):
                    with pytest.raises(RuntimeError, match="session is closed"), delayed:
                        pytest.fail("An expired profiler handle was reactivated.")
                with pytest.raises(RuntimeError, match="session is closed"):
                    session.step()
                assert observations.read_bytes() == before
                with replacement.phase("replacement"):
                    torch.ones(1)
                replacement.step()
            assert b'"phase":"replacement"' in observations.read_bytes()


@pytest.mark.integration
@pytest.mark.optional
@pytest.mark.requires_torch
@pytest.mark.serial
@pytest.mark.parametrize("cleanup_fault", ["none", "phase", "export", "both"])
@settings(max_examples=4, deadline=None)
@given(active_steps=st.integers(2, 5))
@example(active_steps=3)
def test_workload_exception_survives_partial_cpu_trace_cleanup(
    cleanup_fault: str, active_steps: int
) -> None:
    torch = pytest.importorskip("torch")
    original_exit = torch.profiler.record_function.__exit__

    def fail_after_closing_range(recording: Any, *exception: Any) -> None:
        original_exit(recording, *exception)
        if recording.name == "flameox.phase:interrupted":
            raise OSError("recording range cleanup failed")

    with TemporaryDirectory() as directory, ExitStack() as resources:
        root = Path(directory)
        config = TorchProfilerCaptureArguments(activities=["cpu"], warmup=1, active=active_steps)
        resources.enter_context(
            patch.dict(
                os.environ,
                FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT=str(root),
                FLAMEOX_TORCH_PROFILER_CONFIG=encode_config(config),
                FLAMEOX_OBSERVATIONS_PATH=str(root / "observations.jsonl"),
            )
        )
        output = root / "torch-trace-cycle-0000.json"
        if cleanup_fault in {"export", "both"}:
            output.write_bytes(b"prior trace")
        if cleanup_fault in {"phase", "both"}:
            resources.enter_context(
                patch.object(torch.profiler.record_function, "__exit__", fail_after_closing_range)
            )

        failure = LookupError("workload stopped during recording")
        with pytest.raises(LookupError) as caught, torch_profiler() as session:
            session.step()
            with session.phase("interrupted"):
                torch.ones(1)
                raise failure

        assert caught.value is failure
        notes = getattr(caught.value, "__notes__", [])
        assert any("phase" in note and "OSError" in note for note in notes) == (
            cleanup_fault in {"phase", "both"}
        )
        assert any("profiler cleanup" in note and "RuntimeError" in note for note in notes) == (
            cleanup_fault in {"export", "both"}
        )
        with pytest.raises(RuntimeError, match="session is closed"):
            session.step()
        observations = [
            json.loads(line) for line in (root / "observations.jsonl").read_bytes().splitlines()
        ]
        assert [(event["name"], event["phase"]) for event in observations] == [
            ("flameox.phase.start", "interrupted"),
            ("flameox.phase.end", "interrupted"),
        ]
        if cleanup_fault in {"export", "both"}:
            assert output.read_bytes() == b"prior trace"
        else:
            trace = json.loads(output.read_bytes())
            assert any(
                event.get("name") == "flameox.phase:interrupted" for event in trace["traceEvents"]
            )
