from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from contextlib import ExitStack
from multiprocessing.synchronize import Event
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from flameox.sdk import observe, phase, torch_profiler


def _append_series(
    output: str,
    name: str,
    paused: Event | None,
    release: Event | None,
) -> None:
    from flameox import sdk
    from flameox.atomic import atomic_write_json
    from flameox.benchmark_samples import BenchmarkSeries

    def pause_before_replacement(path: Path, payload: object) -> None:
        if paused is not None and release is not None:
            paused.set()
            assert release.wait(timeout=30)
        atomic_write_json(path, payload)

    with patch("flameox.sdk.atomic_write_json", pause_before_replacement):
        sdk._append_torch_benchmark_document(
            Path(output),
            producer_version="test",
            benchmarks=(
                BenchmarkSeries(
                    name=name,
                    unit="ns",
                    measurement_clock="host_monotonic",
                    synchronization="not_required",
                    samples=(1,),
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

    invalid_events = (
        b'{"name":"","phase":null,"monotonic_ns":1,"values":{}}\n',
        b'{"name":"event","phase":"' + b"p" * 201 + b'","monotonic_ns":1,"values":{}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":true,"values":{}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":NaN}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":"\\ud800"}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":"\\ud800"}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":1e999}}\n',
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":'
        + b"[" * 9
        + b"0"
        + b"]" * 9
        + b"}}\n",
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":['
        + b",".join([b"0"] * 257)
        + b"]}}\n",
        b'{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":"'
        + b"x" * (16 * 1024)
        + b'"}}\n',
    )
    for index, invalid_event in enumerate(invalid_events):
        artifact = tmp_path / f"invalid-{index}.jsonl"
        artifact.write_bytes(invalid_event)
        rejected = subprocess.run(
            [
                executable,
                "analyze",
                "summarize_failures",
                str(artifact),
                "--format",
                "observations",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert rejected.returncode == 1
        assert rejected.stdout == ""
        assert json.loads(rejected.stderr)["code"] == "DECODE_FAILURE"


@given(st.lists(st.sampled_from(("load", "build", "emit")), max_size=8), st.booleans())
def test_nested_observations_restore_the_enclosing_phase(names: list[str], fail: bool) -> None:
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "events.jsonl"
        with patch.dict(os.environ, {"FLAMEOX_OBSERVATIONS_PATH": str(destination)}):
            with ExitStack() as workload:
                if fail:
                    workload.enter_context(pytest.raises(ArithmeticError))
                with ExitStack() as phases:
                    for name in names:
                        phases.enter_context(phase(name))
                    observe("inside")
                    if fail:
                        raise ArithmeticError
            observe("outside")
        events = [json.loads(line) for line in destination.read_bytes().splitlines()]
    assert [(event["name"], event["phase"]) for event in events] == [
        *(("flameox.phase.start", name) for name in names),
        ("inside", names[-1] if names else None),
        *(("flameox.phase.end", name) for name in reversed(names)),
        ("outside", None),
    ]


@pytest.mark.process
def test_benchmark_publication_waits_for_a_paused_writer(tmp_path: Path) -> None:
    output = tmp_path / "samples.json"
    context = multiprocessing.get_context("spawn")
    paused, release = context.Event(), context.Event()
    first = context.Process(target=_append_series, args=(str(output), "first", paused, release))
    second = context.Process(target=_append_series, args=(str(output), "second", None, None))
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


@pytest.mark.integration
@pytest.mark.optional
@pytest.mark.requires_torch
@pytest.mark.serial
def test_workload_exception_preserves_its_partial_cpu_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_PROFILER_CONFIG",
        json.dumps(
            {
                "mode": "sdk",
                "activities": ["cpu"],
                "schedule": {"wait": 0, "warmup": 1, "active": 3, "repeat": 1, "skip_first": 0},
                "record_shapes": False,
                "profile_memory": False,
                "with_stack": False,
                "with_flops": False,
                "with_modules": False,
            }
        ),
    )
    failure = LookupError("workload stopped during recording")
    with pytest.raises(LookupError) as caught, torch_profiler() as session:
        session.step()
        with session.phase("interrupted"):
            torch.ones(1)
            raise failure

    assert caught.value is failure
    trace = json.loads((tmp_path / "torch-trace-cycle-0000.json").read_bytes())
    assert any(event.get("name") == "flameox.phase:interrupted" for event in trace["traceEvents"])
