from __future__ import annotations

import contextvars
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from flameox.atomic import atomic_write_json
from flameox.benchmark_samples import (
    BenchmarkDevice,
    BenchmarkSamplesV1,
    BenchmarkSeries,
    BenchmarkSeriesLabel,
)
from flameox.canonical import unique_json_object
from flameox.observations import (
    MAX_OBSERVATION_EVENT_BYTES,
    bounded_observation_value,
    validate_observation_label,
)

if TYPE_CHECKING:
    from flameox.runtime_contracts import TorchBenchmarkRuntimeArguments


_PHASE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "flameox_phase",
    default=None,
)
_WRITE_LOCK = threading.Lock()
# Keep descriptor registration and closure consistent with the fork snapshot.
_BENCHMARK_FORK_GUARD = threading.Lock()
_BENCHMARK_LOCK_DESCRIPTORS: set[int] = set()
_TORCH_BENCHMARK_CONFIG = "FLAMEOX_TORCH_BENCHMARK_CONFIG"
_TORCH_BENCHMARK_OUTPUT = "FLAMEOX_BENCHMARK_OUTPUT"


def _reset_writer_locks_after_fork() -> None:
    # Threads other than the forking thread do not survive in the child.
    global _WRITE_LOCK
    _WRITE_LOCK = threading.Lock()
    try:
        # A child's copy of a flock descriptor can keep its parent's lock alive.
        for descriptor in _BENCHMARK_LOCK_DESCRIPTORS:
            with suppress(OSError):
                os.close(descriptor)
        _BENCHMARK_LOCK_DESCRIPTORS.clear()
    finally:
        _BENCHMARK_FORK_GUARD.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_BENCHMARK_FORK_GUARD.acquire,
        after_in_parent=_BENCHMARK_FORK_GUARD.release,
        after_in_child=_reset_writer_locks_after_fork,
    )


def observe(name: str, **values: Any) -> None:
    """Emit one bounded semantic observation when capture has enabled the SDK."""
    validate_observation_label(name)
    path = os.environ.get("FLAMEOX_OBSERVATIONS_PATH")
    if path is None:
        return
    payload = {
        "name": name,
        "phase": _PHASE.get(),
        "monotonic_ns": time.monotonic_ns(),
        "values": bounded_observation_value(values),
    }
    encoded = (
        json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    if len(encoded) > MAX_OBSERVATION_EVENT_BYTES:
        raise ValueError("observation exceeds the 16 KiB event limit")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK, destination.open("ab") as stream:
        stream.write(encoded)
        stream.flush()


@contextmanager
def phase(name: str) -> Iterator[None]:
    """Annotate a bounded logical phase around user code.

    Observation I/O remains fatal when the body succeeds. If both the body and
    the closing observation fail, the body failure remains primary and receives
    a bounded note naming the secondary instrumentation failure.
    """
    validate_observation_label(name)
    token = _PHASE.set(name)
    body_error: BaseException | None = None
    try:
        observe("flameox.phase.start", phase_name=name)
        try:
            yield
        except BaseException as error:
            body_error = error
            raise
        finally:
            try:
                observe("flameox.phase.end", phase_name=name)
            except BaseException as observation_error:
                if body_error is None:
                    raise
                body_error.add_note(
                    "Flameox phase-end observation also failed "
                    f"({type(observation_error).__name__}); the workload failure remains primary."
                )
    finally:
        _PHASE.reset(token)


def torch_benchmark(
    name: str,
    operation: Callable[[], object],
    *,
    dimensions: Mapping[str, str] | None = None,
) -> None:
    """Measure one prepared callable with PyTorch's Timer and publish bounded samples.

    Setup, lazy initialization, and correctness checks belong to the workload before this call.
    The optional CUDA-event series is deliberately a separately named device metric.
    Processes sharing a capture append their completed series to one benchmark document.
    """

    if not callable(operation):
        raise TypeError("torch_benchmark operation must be callable")
    config = _torch_benchmark_config()
    output = _torch_benchmark_output()
    host_label = BenchmarkSeriesLabel(name=name, dimensions=dict(dimensions or {}))
    try:
        import torch
        from torch.utils.benchmark import Timer
    except ImportError as exc:
        raise RuntimeError("PyTorch is unavailable in the workload environment") from exc

    event_clock: Literal["hip_event", "cuda_event"] = (
        "hip_event" if torch.version.hip else "cuda_event"
    )
    event_label = (
        BenchmarkSeriesLabel(name=f"{name}.{event_clock}", dimensions=host_label.dimensions)
        if config.cuda_event_timing
        else None
    )
    if event_label is not None and not torch.cuda.is_available():
        raise RuntimeError("CUDA-event timing was requested, but CUDA is unavailable")
    synchronize = torch.accelerator.is_available()

    def host_timer() -> float:
        if synchronize:
            torch.accelerator.synchronize()
        return time.perf_counter()

    measurement = Timer(
        stmt="operation()",
        timer=host_timer,
        globals={"operation": operation},
        num_threads=config.num_threads,
    ).blocked_autorange(min_run_time=config.min_run_time_seconds)
    host_samples = _timer_samples_ns(measurement, config.max_samples)
    host = BenchmarkSeries(
        name=host_label.name,
        unit="ns",
        measurement_clock="host_monotonic",
        synchronization="device_synchronize" if synchronize else "not_required",
        scope="operator",
        intra_op_threads=config.num_threads,
        loop_count=_timer_loop_count(measurement),
        dimensions=host_label.dimensions,
        samples=host_samples,
    )
    benchmarks = [host]
    if event_label is not None:
        prior_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(config.num_threads)
            device, event_samples = _cuda_event_samples(
                torch,
                operation,
                sample_count=config.max_samples,
                device_type="hip" if event_clock == "hip_event" else "cuda",
            )
        finally:
            torch.set_num_threads(prior_threads)
        benchmarks.append(
            BenchmarkSeries(
                name=event_label.name,
                unit="ns",
                measurement_clock=event_clock,
                synchronization="device_synchronize",
                scope="device",
                intra_op_threads=config.num_threads,
                loop_count=1,
                device=device,
                dimensions=event_label.dimensions,
                samples=event_samples,
            )
        )
    _append_torch_benchmark_document(
        output,
        producer_version=str(torch.__version__),
        benchmarks=tuple(benchmarks),
    )


def _torch_benchmark_config() -> TorchBenchmarkRuntimeArguments:
    from flameox.runtime_contracts import TorchBenchmarkRuntimeArguments

    raw = os.environ.get(_TORCH_BENCHMARK_CONFIG)
    if raw is None:
        raise RuntimeError("torch_benchmark() requires Flameox benchmark capture configuration")
    try:
        return TorchBenchmarkRuntimeArguments.model_validate(
            json.loads(raw, object_pairs_hook=unique_json_object), strict=True
        )
    except (ValueError, RecursionError) as exc:
        raise RuntimeError("Flameox torch.benchmark configuration is invalid") from exc


def _torch_benchmark_output() -> Path:
    value = os.environ.get(_TORCH_BENCHMARK_OUTPUT)
    if value is None:
        raise RuntimeError("torch_benchmark() requires a Flameox benchmark output path")
    return Path(value)


def _timer_loop_count(measurement: Any) -> int:
    count = getattr(measurement, "number_per_run", None)
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise RuntimeError("torch.utils.benchmark.Timer returned no valid loop count")
    return count


def _timer_samples_ns(measurement: Any, max_samples: int) -> tuple[int, ...]:
    values = getattr(measurement, "times", None)
    if not isinstance(values, list | tuple) or not values:
        raise RuntimeError("torch.utils.benchmark.Timer returned no samples")
    return tuple(
        _sample_nanoseconds(value, scale=1_000_000_000, source="torch.utils.benchmark.Timer")
        for value in values[:max_samples]
    )


def _sample_nanoseconds(value: object, *, scale: int, source: str) -> int:
    if isinstance(value, float) and value >= 0:
        nanoseconds = value * scale
        if math.isfinite(nanoseconds):
            return round(nanoseconds)
    raise RuntimeError(f"{source} returned an invalid sample")


def _cuda_event_samples(
    torch: Any,
    operation: Callable[[], object],
    *,
    sample_count: int,
    device_type: Literal["cuda", "hip"],
) -> tuple[BenchmarkDevice, tuple[int, ...]]:
    index = torch.cuda.current_device()
    stream = torch.cuda.current_stream()
    stream_id = getattr(stream, "cuda_stream", None)
    device = BenchmarkDevice(
        type=device_type,
        index=index,
        stream=str(stream_id) if stream_id is not None else None,
    )
    samples: list[int] = []
    for _ in range(sample_count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end)
        samples.append(_sample_nanoseconds(elapsed_ms, scale=1_000_000, source="CUDA event timing"))
    return device, tuple(samples)


@contextmanager
def _benchmark_output_lock(output: Path) -> Iterator[None]:
    # Atomic publication replaces the output inode. Keep a stable lock in request scratch.
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(f".{output.name}.lock")
    owner = os.getpid()
    with _BENCHMARK_FORK_GUARD:
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        _BENCHMARK_LOCK_DESCRIPTORS.add(descriptor)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        # The child hook has already closed this descriptor in a forked child.
        if os.getpid() == owner:
            with _BENCHMARK_FORK_GUARD:
                try:
                    os.close(descriptor)
                finally:
                    _BENCHMARK_LOCK_DESCRIPTORS.remove(descriptor)


def _append_torch_benchmark_document(
    output: Path,
    *,
    producer_version: str,
    benchmarks: tuple[BenchmarkSeries, ...],
) -> None:
    with _benchmark_output_lock(output):
        if output.exists():
            try:
                existing = BenchmarkSamplesV1.read_file(output)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise RuntimeError(
                    "Flameox benchmark output is not a valid benchmark document"
                ) from exc
            if (
                existing.producer != "torch.utils.benchmark"
                or existing.producer_version != producer_version
            ):
                raise RuntimeError("Flameox benchmark output belongs to another producer")
            document = BenchmarkSamplesV1(
                schema_version="flameox.benchmark-samples.v1",
                producer=existing.producer,
                producer_version=existing.producer_version,
                benchmarks=(*existing.benchmarks, *benchmarks),
            )
        else:
            document = BenchmarkSamplesV1(
                schema_version="flameox.benchmark-samples.v1",
                producer="torch.utils.benchmark",
                producer_version=producer_version,
                benchmarks=benchmarks,
            )
        atomic_write_json(output, document.model_dump(mode="json"))


@contextmanager
def _profiler_cleanup(component: str) -> Iterator[ExitStack]:
    """Run profiler exits while retaining a failure from inside the scope."""
    with ExitStack() as cleanup:
        try:
            yield cleanup
        except BaseException as error:
            try:
                cleanup.__exit__(type(error), error, error.__traceback__)
            except BaseException as close_error:
                error.add_note(
                    f"Flameox {component} cleanup also failed ({type(close_error).__name__})."
                )
            raise


class TorchProfilerSession:
    """Narrow scheduled-profiler handle exposed to an approved workload."""

    def __init__(self, profile: Any, torch: Any) -> None:
        self._profile: Any | None = profile
        self._torch = torch

    def _close(self) -> None:
        self._profile = None

    def _active_profile(self) -> Any:
        if self._profile is None:
            raise RuntimeError("torch profiler session is closed")
        return self._profile

    def step(self) -> None:
        """Advance one declared workload step in the configured schedule."""
        self._active_profile().step()

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Emit both a semantic phase and a trace-visible record-function range."""
        self._active_profile()
        with phase(name), _profiler_cleanup("profiler phase") as cleanup:
            cleanup.enter_context(self._torch.profiler.record_function(f"flameox.phase:{name}"))
            yield


@contextmanager
def torch_profiler() -> Iterator[TorchProfilerSession]:
    """Run the scheduled profiler configuration bound into the live capture request."""
    from flameox.adapters import torch_profiler as config_adapter

    raw_config = os.environ.get(config_adapter.CONFIG_ENV)
    output_root_value = os.environ.get(config_adapter.OUTPUT_ROOT_ENV)
    if raw_config is None or output_root_value is None:
        raise RuntimeError("torch_profiler() requires Flameox profiler capture configuration")
    try:
        config, cycle_count = config_adapter.decode_config(raw_config)
    except (ValueError, RecursionError) as exc:
        raise RuntimeError("Flameox torch.profiler SDK configuration is invalid") from exc
    activities = config.activities
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is unavailable in the workload environment") from exc

    selected_activities = []
    if "cpu" in activities:
        selected_activities.append(torch.profiler.ProfilerActivity.CPU)
    if "cuda" in activities or "cuda_if_available" in activities:
        if torch.cuda.is_available():
            selected_activities.append(torch.profiler.ProfilerActivity.CUDA)
        elif "cuda" in activities:
            raise RuntimeError("the Flameox capture request requires CUDA, but CUDA is unavailable")
        elif not selected_activities:
            selected_activities.append(torch.profiler.ProfilerActivity.CPU)
    if not selected_activities:
        raise RuntimeError("no requested torch.profiler activity is available")
    output_root = Path(output_root_value)
    output_root.mkdir(parents=True, exist_ok=True)
    cycle = 0

    def export_trace(profile: Any) -> None:
        nonlocal cycle
        if cycle >= cycle_count:
            raise RuntimeError("torch.profiler emitted more than the requested trace cycle")
        output = output_root / f"torch-trace-cycle-{cycle:04d}.json"
        if output.exists():
            raise RuntimeError(f"torch.profiler cycle output already exists: {output.name}")
        profile.export_chrome_trace(str(output))
        cycle += 1

    profile = torch.profiler.profile(
        activities=selected_activities,
        schedule=torch.profiler.schedule(
            wait=config.wait,
            warmup=config.warmup,
            active=config.active,
            repeat=cycle_count,
            skip_first=config.skip_first,
        ),
        on_trace_ready=export_trace,
        record_shapes=config.record_shapes,
        profile_memory=config.profile_memory,
        with_stack=config.with_stack,
        with_flops=config.with_flops,
        with_modules=config.with_modules,
    )
    with _profiler_cleanup("profiler") as cleanup:
        cleanup.enter_context(profile)
        session = TorchProfilerSession(profile, torch)
        try:
            yield session
            # PyTorch can also export an unfinished recording when the context closes.
            completed_cycles = cycle
        finally:
            session._close()
    if completed_cycles != cycle_count:
        raise RuntimeError(
            f"torch.profiler completed {completed_cycles} of {cycle_count} requested trace cycles. "
            "Call session.step() after each scheduled workload step."
        )
