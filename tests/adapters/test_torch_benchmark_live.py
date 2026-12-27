from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Callable
from multiprocessing.synchronize import Barrier
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.sdk import torch_benchmark

pytestmark = [
    pytest.mark.integration,
    pytest.mark.optional,
    pytest.mark.serial,
    pytest.mark.requires_torch,
]


@pytest.mark.parametrize(
    "failure", ["name", "event_name", "reserved_dimension", "unavailable_device"]
)
def test_invalid_benchmark_never_invokes_the_workload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    torch = pytest.importorskip("torch")
    if failure == "unavailable_device" and torch.cuda.is_available():
        pytest.skip("requires a host without CUDA")
    output = tmp_path / "samples.json"
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_BENCHMARK_CONFIG",
        json.dumps({"cuda_event_timing": failure in {"event_name", "unavailable_device"}}),
    )

    def unexpected() -> None:
        pytest.fail("invalid benchmark ran the workload")

    name = {"name": "invalid name", "event_name": "a" * 200}.get(failure, "valid")
    dimensions = {"producer": "native"} if failure == "reserved_dimension" else {}
    expected_error = RuntimeError if failure == "unavailable_device" else ValueError
    message = {
        "name": "name",
        "event_name": "at most 200 characters",
        "reserved_dimension": "reserved keys: producer",
        "unavailable_device": "CUDA is unavailable",
    }[failure]
    with pytest.raises(expected_error, match=message):
        torch_benchmark(name, unexpected, dimensions=dimensions)
    assert not output.exists()


def test_torch_benchmark_preserves_ambiguous_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "samples.json"
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_BENCHMARK_CONFIG", '{"min_run_time_seconds":0.002,"max_samples":1}'
    )
    torch_benchmark("first", lambda: None)
    ambiguous = output.read_bytes().replace(b'"samples":', b'"samples": [202], "samples":')
    output.write_bytes(ambiguous)

    with pytest.raises(RuntimeError, match="not a valid benchmark document"):
        torch_benchmark("second", lambda: None)

    assert output.read_bytes() == ambiguous


@settings(max_examples=4, deadline=None)
@given(samples=st.integers(1, 8), threads=st.integers(1, 3))
@example(samples=2, threads=1)
def test_sdk_applies_integral_json_benchmark_controls(samples: int, threads: int) -> None:
    torch = pytest.importorskip("torch")
    observed_threads: set[int] = set()

    def workload() -> None:
        observed_threads.add(torch.get_num_threads())

    with TemporaryDirectory() as directory:
        output = Path(directory) / "samples.json"
        config = {
            "min_run_time_seconds": 0.01,
            "max_samples": float(samples),
            "num_threads": float(threads),
        }
        with patch.dict(
            os.environ,
            {
                "FLAMEOX_BENCHMARK_OUTPUT": str(output),
                "FLAMEOX_TORCH_BENCHMARK_CONFIG": json.dumps(config),
            },
        ):
            torch_benchmark("host", workload)
        (host,) = json.loads(output.read_bytes())["benchmarks"]
    assert host["intra_op_threads"] == threads
    assert observed_threads == {threads}
    assert host["measurement_clock"] == "host_monotonic"
    assert host["synchronization"] == (
        "device_synchronize" if torch.accelerator.is_available() else "not_required"
    )
    assert 1 <= len(host["samples"]) <= samples


def test_host_samples_include_work_completed_at_the_accelerator_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    output = tmp_path / "samples.json"
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv("FLAMEOX_TORCH_BENCHMARK_CONFIG", '{"min_run_time_seconds":0.001}')
    # Each invocation queues one second of device work on a deterministic clock.
    # Timer's real calibration and sampling run normally, without a wall-clock sleep.
    queued = completed = 0
    monotonic = time.perf_counter

    def enqueue() -> None:
        nonlocal queued
        queued += 1

    def synchronize() -> None:
        nonlocal queued, completed
        completed += queued
        queued = 0

    def read_clock() -> float:
        assert queued == 0
        return monotonic() + completed

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)
    monkeypatch.setattr(time, "perf_counter", read_clock)
    torch_benchmark("queued_work", enqueue)
    (series,) = json.loads(output.read_bytes())["benchmarks"]
    assert completed > 0 and queued == 0
    assert series["synchronization"] == "device_synchronize"
    assert min(series["samples"]) >= 1_000_000_000


def _supply_event_clock(
    patch: pytest.MonkeyPatch, torch: Any, backend: str, read: Callable[[], object]
) -> Callable[[], int]:
    current = SimpleNamespace(cuda_stream=17)
    pending: list[Event] = []
    ready: list[Event] = []
    allocated = 0

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            nonlocal allocated
            assert enable_timing
            allocated += 1

        def record(self, stream: object) -> None:
            assert stream is current
            pending.append(self)

        def elapsed_time(self, end: Event) -> object:
            assert ready == [self, end] and self is not end
            ready.clear()
            return read()

    def synchronize(device: int) -> None:
        if device == 3:
            ready.extend(pending)
            pending.clear()

    # The fake CUDA availability would otherwise trigger a real host-timer device barrier.
    patch.setattr(torch.accelerator, "is_available", lambda: False)
    patch.setattr(torch.version, "hip", "6.0" if backend == "hip" else None)
    patch.setattr(torch.cuda, "is_available", lambda: True)
    patch.setattr(torch.cuda, "current_device", lambda: 3)
    patch.setattr(torch.cuda, "current_stream", lambda: current)
    patch.setattr(torch.cuda, "synchronize", synchronize)
    patch.setattr(torch.cuda, "Event", Event)
    return lambda: allocated


@pytest.mark.parametrize("clock", ["host", "cuda"])
@settings(max_examples=8, deadline=None)
@given(
    reading=st.one_of(
        st.floats(min_value=0, max_value=10).map(lambda value: (value, True)),
        st.sampled_from([None, True, 1, -1.0, float("-inf"), float("nan")]).map(
            lambda value: (value, False)
        ),
    )
)
@example(reading=(float("inf"), False))
@example(reading=(1e308, False))
def test_native_benchmark_readings_must_convert_to_finite_nanoseconds(
    clock: str, reading: tuple[object, bool]
) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.benchmark import Timer

    value, valid = reading
    elapsed: object = 0.125

    def timer_result(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(times=[elapsed if clock == "host" else 0.125], number_per_run=1)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        output = Path(directory) / "samples.json"
        patch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
        patch.setenv("FLAMEOX_TORCH_BENCHMARK_CONFIG", '{"max_samples": 1}')
        patch.setattr(Timer, "blocked_autorange", timer_result)
        torch_benchmark("baseline", lambda: None)
        baseline = output.read_bytes()
        prior_threads = torch.get_num_threads()
        if clock == "cuda":
            patch.setenv(
                "FLAMEOX_TORCH_BENCHMARK_CONFIG", '{"cuda_event_timing":true,"max_samples":1}'
            )
            _supply_event_clock(patch, torch, "cuda", lambda: elapsed)

        elapsed = value
        if valid:
            torch_benchmark("candidate", lambda: None)
            series = json.loads(output.read_bytes())["benchmarks"]
            assert series[0] == json.loads(baseline)["benchmarks"][0]
            assert isinstance(value, float)
            scale = 1_000_000 if clock == "cuda" else 1_000_000_000
            assert series[-1]["samples"] == [round(value * scale)]
        else:
            with pytest.raises(RuntimeError, match="returned an invalid sample"):
                torch_benchmark("candidate", lambda: None)
            assert output.read_bytes() == baseline
        assert torch.get_num_threads() == prior_threads


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_event_series_uses_the_active_backend_and_requested_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    torch = pytest.importorskip("torch")
    output = tmp_path / "samples.json"
    prior = torch.get_num_threads()
    threads = 2 if prior == 1 else 1
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_BENCHMARK_CONFIG",
        json.dumps(
            {
                "cuda_event_timing": True,
                "min_run_time_seconds": 0.001,
                "num_threads": threads,
                "max_samples": 2,
            }
        ),
    )

    readings = iter((0.125, 0.25))

    def read_event() -> float:
        if (value := next(readings, None)) is None:
            raise RuntimeError("event timing failed")
        return value

    event_count = _supply_event_clock(monkeypatch, torch, backend, read_event)
    seen: set[int] = set()
    torch_benchmark("op", lambda: seen.add(torch.get_num_threads()))
    host, device = json.loads(output.read_bytes())["benchmarks"]
    assert seen == {threads}
    assert torch.get_num_threads() == prior
    assert host["intra_op_threads"] == device["intra_op_threads"] == threads
    assert device["measurement_clock"] == f"{backend}_event"
    assert device["name"] == f"op.{backend}_event"
    assert device["device"]["type"] == backend

    saved = output.read_bytes()
    assert device["samples"] == [125_000, 250_000]
    assert event_count() == 2
    assert device["device"] == {"type": backend, "index": 3, "stream": "17"}
    with pytest.raises(RuntimeError, match="event timing failed"):
        torch_benchmark("interrupted", lambda: None)
    assert torch.get_num_threads() == prior
    assert output.read_bytes() == saved


def test_torch_benchmark_records_distinct_host_and_cuda_event_series(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip(
        "torch",
        reason="optional provider unavailable: install the PyTorch provider",
    )
    if not torch.cuda.is_available():
        pytest.skip("PyTorch is installed, but no usable CUDA device is available")

    output = tmp_path / "benchmark-samples.json"
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_BENCHMARK_CONFIG",
        json.dumps(
            {
                "min_run_time_seconds": 0.01,
                "max_samples": 3,
                "num_threads": 1,
                "cuda_event_timing": True,
            }
        ),
    )

    prior_threads = torch.get_num_threads()
    observed_threads: set[int] = set()
    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        left = torch.randn((256, 256), device=device)
        right = torch.randn((256, 256), device=device)
        result = torch.empty((256, 256), device=device)

        def operation() -> None:
            observed_threads.add(torch.get_num_threads())
            torch.mm(left, right, out=result)

        operation()
        observed_threads.clear()
        torch.cuda.synchronize()
        expected_stream = str(torch.cuda.current_stream().cuda_stream)

        torch_benchmark(
            "cuda.matmul",
            operation,
            dimensions={"shape": "256x256", "dtype": "float32"},
        )

    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["producer"] == "torch.utils.benchmark"
    assert document["producer_version"] == str(torch.__version__)
    assert len(document["benchmarks"]) == 2

    host, cuda_event = document["benchmarks"]
    assert observed_threads == {1}
    assert torch.get_num_threads() == prior_threads
    assert host["intra_op_threads"] == cuda_event["intra_op_threads"] == 1
    assert host["name"] == "cuda.matmul"
    assert host["measurement_clock"] == "host_monotonic"
    assert host["synchronization"] == "device_synchronize"
    assert host["scope"] == "operator"
    assert host["device"] is None

    backend = "hip" if torch.version.hip else "cuda"
    assert cuda_event["name"] == f"cuda.matmul.{backend}_event"
    assert cuda_event["measurement_clock"] == f"{backend}_event"
    assert cuda_event["synchronization"] == "device_synchronize"
    assert cuda_event["scope"] == "device"
    assert cuda_event["loop_count"] == 1
    assert cuda_event["device"] == {
        "type": backend,
        "index": device_index,
        "stream": expected_stream,
    }

    for series in (host, cuda_event):
        assert 1 <= len(series["samples"]) <= 3
        assert len(series["warmups"]) == 0
        assert series["dimensions"] == {"shape": "256x256", "dtype": "float32"}
    assert all(sample >= 0 for sample in host["samples"])
    assert all(sample > 0 for sample in cuda_event["samples"])


def _record_on_cpu(name: str, start: Barrier) -> None:
    from torch.utils.benchmark import Timer

    Timer(stmt="None").blocked_autorange(min_run_time=0.002)
    start.wait(timeout=45)
    torch_benchmark(name, lambda: None)


@pytest.mark.process
def test_concurrent_torch_benchmarks_retain_each_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    output = tmp_path / "samples.json"
    monkeypatch.setenv("FLAMEOX_BENCHMARK_OUTPUT", str(output))
    monkeypatch.setenv(
        "FLAMEOX_TORCH_BENCHMARK_CONFIG", '{"min_run_time_seconds":0.002,"max_samples":1}'
    )
    # A populated document exercises the read/append/replace path for both writers.
    output.write_text(
        json.dumps(
            {
                "schema_version": "flameox.benchmark-samples.v1",
                "producer": "torch.utils.benchmark",
                "producer_version": str(torch.__version__),
                "benchmarks": [
                    {
                        "name": "existing",
                        "unit": "ns",
                        "measurement_clock": "cuda_event",
                        "synchronization": "device_synchronize",
                        "samples": [7] * 120_000,
                    }
                ],
            }
        )
    )
    context = multiprocessing.get_context("spawn")
    start = context.Barrier(2)
    writers = [
        context.Process(target=_record_on_cpu, args=(name, start)) for name in ("left", "right")
    ]
    try:
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(timeout=50)
            assert writer.exitcode == 0
    finally:
        for writer in writers:
            if writer.is_alive():
                writer.kill()
                writer.join()
    published = output.read_bytes()
    series = json.loads(published)["benchmarks"]
    assert Counter(item["name"] for item in series) == {"existing": 1, "left": 1, "right": 1}
    assert series[0]["samples"] == [7] * 120_000
    with pytest.raises(ValueError, match="timing clocks or synchronization"):
        torch_benchmark("existing", lambda: None)
    assert output.read_bytes() == published
    torch_benchmark("right", lambda: None)
    names = [item["name"] for item in json.loads(output.read_bytes())["benchmarks"]]
    assert Counter(names) == {"existing": 1, "left": 1, "right": 2}
