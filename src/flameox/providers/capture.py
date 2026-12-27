"""Provider-owned construction of native capture commands and artifacts."""

from __future__ import annotations

import base64
import json
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import tomlkit

from flameox.adapters import torch_profiler
from flameox.benchmark_samples import BENCHMARK_SAMPLES_FILENAME
from flameox.runtime_contracts import (
    BenchmarkSamplesCaptureArguments,
    CaptureArguments,
    ComputeSanitizerCaptureArguments,
    CoverageCaptureArguments,
    EmptyArguments,
    MemrayCaptureArguments,
    NsightComputeCaptureArguments,
    NsightSystemsCaptureArguments,
    PerfCaptureArguments,
    PyperfCaptureArguments,
    PySpyCaptureArguments,
    RocprofCaptureArguments,
    RuntimeFailure,
    TorchProfilerCaptureArguments,
    XctraceCaptureArguments,
)
from flameox.source_files import (
    NativeSource,
    NativeSourceIOError,
    directory_files,
    inventory_native_source,
)


@dataclass(frozen=True, slots=True)
class CaptureArtifact:
    path: Path
    format_name: str
    role: str


@dataclass(frozen=True, slots=True)
class CapturedNativeOutput:
    sources: tuple[NativeSource, ...]


@dataclass(frozen=True, slots=True)
class MissingNativeOutput:
    role: str


@dataclass(frozen=True, slots=True)
class RejectedNativeOutput:
    role: str
    code: str


type NativeOutput = CapturedNativeOutput | MissingNativeOutput | RejectedNativeOutput


@dataclass(frozen=True, slots=True)
class CaptureInvocation:
    argv: tuple[str, ...]
    environment: dict[str, str]
    artifact: CaptureArtifact | None
    # Wrapper processes cannot prove the workload's exit without a separate receipt.
    returncode_scope: Literal["workload", "collector"] = "collector"

    output_directory: Path | None = None
    support_files: tuple[tuple[Path, bytes], ...] = ()

    def prepare_support(self) -> None:
        if self.output_directory is not None:
            self.output_directory.mkdir()
        for path, content in self.support_files:
            path.write_bytes(content)


@dataclass(frozen=True, slots=True)
class CaptureBuildRequest:
    target_argv: list[str]
    environment: dict[str, str]
    arguments: CaptureArguments
    directory: Path


type ManagedExecutable = Callable[[str, str], str]
type CaptureBuilder = Callable[[CaptureBuildRequest, ManagedExecutable], CaptureInvocation]


def _arguments(request: CaptureBuildRequest, expected: type[CaptureArguments]) -> CaptureArguments:
    if not isinstance(request.arguments, expected):
        raise RuntimeFailure("INVALID_INPUT", "Capture provider arguments do not match its schema")
    return request.arguments


def _triton(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    output = request.directory / "triton-cache"
    return CaptureInvocation(
        tuple(request.target_argv),
        {**request.environment, "TRITON_CACHE_DIR": str(output), "TRITON_CACHE_AUTOTUNING": "1"},
        CaptureArtifact(output, "triton-cache", "autotune"),
        "workload",
        output_directory=output,
    )


def _direct(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    return CaptureInvocation(tuple(request.target_argv), request.environment, None, "workload")


def _pyperf(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(PyperfCaptureArguments, _arguments(request, PyperfCaptureArguments))
    output = request.directory / "benchmark.json"
    target = tuple(request.target_argv)
    # Both pyperf's manager and worker consume a separator immediately after program.
    if target[1:2] == ("--",) or any("\n" in item or "\r" in item for item in target):
        encoded = base64.urlsafe_b64encode(
            json.dumps(request.target_argv, ensure_ascii=False).encode()
        ).decode("ascii")
        target = (sys.executable, "-m", "flameox.workers.pyperf_target", encoded)
    argv = (
        sys.executable,
        "-m",
        "pyperf",
        "command",
        "--quiet",
        "--copy-env",
        "--output",
        str(output),
        "--processes",
        str(arguments.processes),
        "--values",
        str(arguments.values),
        "--warmups",
        str(arguments.warmups),
        "--loops",
        str(arguments.loops),
        "--min-time",
        str(arguments.min_time),
        "--name",
        arguments.name,
        *target,
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "pyperf", "benchmark")
    )


def _py_spy(request: CaptureBuildRequest, managed: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(PySpyCaptureArguments, _arguments(request, PySpyCaptureArguments))
    output = request.directory / "profile.speedscope.json"
    options = ["--rate", str(arguments.rate)]
    if arguments.gil:
        options.append("--gil")
    if arguments.native:
        options.append("--native")
    if arguments.subprocesses:
        options.append("--subprocesses")
    argv = (
        managed("py-spy", "py-spy"),
        "record",
        "--format",
        "speedscope",
        "--output",
        str(output),
        *options,
        "--",
        *request.target_argv,
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "py-spy", "cpu-profile")
    )


def _memray(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(MemrayCaptureArguments, _arguments(request, MemrayCaptureArguments))
    if len(request.target_argv) < 2:
        raise RuntimeFailure(
            "INVALID_INPUT",
            "memray capture requires a Python interpreter followed by a script, -m, or -c",
        )
    output = request.directory / "memory.bin"
    options = ["--output", str(output)]
    if arguments.native:
        options.append("--native")
    argv = (request.target_argv[0], "-m", "memray", "run", *options, *request.target_argv[1:])
    return CaptureInvocation(argv, request.environment, CaptureArtifact(output, "memray", "memory"))


def _node_cpu(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    output = request.directory / "cpu-profiles"
    argv = (
        request.target_argv[0],
        "--cpu-prof",
        f"--cpu-prof-dir={output}",
        *request.target_argv[1:],
    )
    return CaptureInvocation(
        argv,
        request.environment,
        CaptureArtifact(output, "cpuprofile", "cpu-profile"),
        "workload",
        output_directory=output,
    )


def _node_heap(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    output = request.directory / "heap-profiles"
    argv = (
        request.target_argv[0],
        "--heap-prof",
        f"--heap-prof-dir={output}",
        *request.target_argv[1:],
    )
    return CaptureInvocation(
        argv,
        request.environment,
        CaptureArtifact(output, "heapprofile", "memory-profile"),
        "workload",
        output_directory=output,
    )


def _benchmark_samples(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(
        BenchmarkSamplesCaptureArguments,
        _arguments(request, BenchmarkSamplesCaptureArguments),
    )
    output = request.directory / BENCHMARK_SAMPLES_FILENAME
    environment = {**request.environment, "FLAMEOX_BENCHMARK_OUTPUT": str(output)}
    if arguments.torch_benchmark is not None:
        environment["FLAMEOX_TORCH_BENCHMARK_CONFIG"] = json.dumps(
            arguments.torch_benchmark.model_dump(mode="json"),
            separators=(",", ":"),
            sort_keys=True,
        )
    return CaptureInvocation(
        tuple(request.target_argv),
        environment,
        CaptureArtifact(output, "samples", "benchmark"),
        "workload",
    )


def _nvbench(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    output_root = request.directory / "nvbench"
    output = output_root / "results.json"
    return CaptureInvocation(
        (*request.target_argv, "--jsonbin", str(output)),
        request.environment,
        CaptureArtifact(output_root, "nvbench", "benchmark"),
        "workload",
        output_directory=output_root,
    )


def _torch_profiler(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(
        TorchProfilerCaptureArguments, _arguments(request, TorchProfilerCaptureArguments)
    )
    output_root = request.directory / "torch-profiler"
    output = output_root / "torch-trace-cycle-0000.json"
    environment = {
        **request.environment,
        torch_profiler.CONFIG_ENV: torch_profiler.encode_config(arguments),
        torch_profiler.OUTPUT_ROOT_ENV: str(output_root),
    }
    return CaptureInvocation(
        tuple(request.target_argv),
        environment,
        CaptureArtifact(output, "pytorch", "trace"),
        "workload",
        output_directory=output_root,
    )


def _compute_sanitizer(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(
        ComputeSanitizerCaptureArguments,
        _arguments(request, ComputeSanitizerCaptureArguments),
    )
    output = request.directory / "compute-sanitizer.log"
    argv = (
        "compute-sanitizer",
        "--tool",
        arguments.tool,
        "--print-limit",
        "0",
        "--xml",
        "--save",
        str(output),
        "--error-exitcode",
        "99",
        *request.target_argv,
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "compute-sanitizer", "sanitizer")
    )


def _perf(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(PerfCaptureArguments, _arguments(request, PerfCaptureArguments))
    output = request.directory / "perf.data"
    argv = (
        "perf",
        "record",
        "--freq",
        str(arguments.frequency),
        "--call-graph",
        arguments.call_graph,
        "--output",
        str(output),
        "--",
        *request.target_argv,
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "perf-data", "cpu-profile")
    )


def _nsight_systems(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(
        NsightSystemsCaptureArguments, _arguments(request, NsightSystemsCaptureArguments)
    )
    output_stem = request.directory / "nsight-systems"
    output = output_stem.with_suffix(".nsys-rep")
    argv = (
        "nsys",
        "profile",
        f"--trace={','.join(arguments.trace)}",
        "--sample=none",
        "--cpuctxsw=none",
        "--resolve-symbols=false",
        "--force-overwrite=true",
        "--output",
        str(output_stem),
        *request.target_argv,
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "nsys-rep", "trace")
    )


def _nsight_compute(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(
        NsightComputeCaptureArguments, _arguments(request, NsightComputeCaptureArguments)
    )
    output = request.directory / "nsight-compute.ncu-rep"
    options = [
        "--export",
        str(output),
        "--force-overwrite",
        "--replay-mode",
        arguments.replay_mode,
        "--launch-skip",
        str(arguments.launch_skip),
        "--launch-count",
        str(arguments.launch_count),
    ]
    for section in arguments.section:
        options.extend(("--section", section))
    return CaptureInvocation(
        ("ncu", *options, *request.target_argv),
        request.environment,
        CaptureArtifact(output, "nsight-compute", "kernel-metrics"),
    )


def _rocprof(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(RocprofCaptureArguments, _arguments(request, RocprofCaptureArguments))
    output_root = request.directory / "rocprof"
    output = output_root / "rocprofv3_results.pftrace"
    argv = (
        "rocprofv3",
        "--output-format",
        "pftrace",
        "-o",
        "rocprofv3",
        "-d",
        str(output_root),
        *("--" + domain.replace("_", "-") for domain in arguments.enabled_domains),
        "--",
        *request.target_argv,
    )
    return CaptureInvocation(
        argv,
        request.environment,
        CaptureArtifact(output, "rocprof-pftrace", "trace"),
        output_directory=output_root,
    )


def _xctrace(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(XctraceCaptureArguments, _arguments(request, XctraceCaptureArguments))
    output = request.directory / "capture.trace"
    argv = (
        "xcrun",
        "xctrace",
        "record",
        "--template",
        arguments.template,
        "--output",
        str(output),
        "--launch",
        "--",
        *request.target_argv,
    )
    return CaptureInvocation(argv, request.environment, CaptureArtifact(output, "xctrace", "trace"))


def _coverage(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    arguments = cast(CoverageCaptureArguments, _arguments(request, CoverageCaptureArguments))
    if len(request.target_argv) < 2:
        raise RuntimeFailure(
            "INVALID_INPUT",
            "coverage capture requires a Python interpreter followed by a script or -m",
        )
    output = request.directory / ".coverage"
    selectors = {
        name: values
        for name, values in (
            ("source", arguments.source),
            ("include", arguments.include),
            ("omit", arguments.omit),
        )
        if values
    }
    options = ["--branch"] if arguments.branch else []
    needs_array = any("," in value for values in selectors.values() for value in values)
    if sys.platform == "win32":
        needs_array |= any(
            values[0].startswith("'") or values[-1].endswith("'") for values in selectors.values()
        )
    if needs_array:
        # Native argv splits commas and strips surrounding quotes on Windows.
        # TOML preserves each item, then coverage expands dollars inside it.
        config = request.directory / "coverage.toml"
        literal = {
            name: [value.replace("$", "$$") for value in values]
            for name, values in selectors.items()
        }
        content = tomlkit.dumps({"tool": {"coverage": {"run": literal}}}).encode("utf-8")
    else:
        # Python 3.10 coverage installations can read INI without an optional TOML reader.
        config = request.directory / "coverage.ini"
        content = b"[run]\n"
        for name, values in selectors.items():
            options.extend((f"--{name}", ",".join(values)))
    argv = (
        request.target_argv[0],
        "-m",
        "coverage",
        "run",
        "--data-file",
        str(output),
        "--rcfile",
        str(config),
        *options,
        *request.target_argv[1:],
    )
    return CaptureInvocation(
        argv,
        request.environment,
        CaptureArtifact(output, "coverage", "coverage"),
        support_files=((config, content),),
    )


def _observations(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    output = request.directory / "observations.jsonl"
    environment = {**request.environment, "FLAMEOX_OBSERVATIONS_PATH": str(output)}
    return CaptureInvocation(
        tuple(request.target_argv),
        environment,
        CaptureArtifact(output, "observations", "observations"),
        "workload",
    )


def _pytest(request: CaptureBuildRequest, _: ManagedExecutable) -> CaptureInvocation:
    _arguments(request, EmptyArguments)
    executable = Path(request.target_argv[0]).name
    if not executable.startswith("python") or request.target_argv[1:3] != ["-m", "pytest"]:
        raise RuntimeFailure("INVALID_INPUT", "pytest capture requires a python -m pytest argv")
    output = request.directory / "pytest.jsonl"
    runner = Path(__file__).parents[1] / "pytest_runner.py"
    argv = (
        request.target_argv[0],
        "-c",
        "import runpy,sys; runner=sys.argv.pop(1); runpy.run_path(runner,run_name='__main__')",
        str(runner.resolve()),
        "--output",
        str(output),
        "--",
        *request.target_argv[3:],
    )
    return CaptureInvocation(
        argv, request.environment, CaptureArtifact(output, "pytest", "reliability")
    )


CAPTURE_BUILDERS: dict[str, CaptureBuilder] = {
    "benchmark-samples": _benchmark_samples,
    "compute-sanitizer": _compute_sanitizer,
    "coverage": _coverage,
    "direct": _direct,
    "memray": _memray,
    "node-cpu-profile": _node_cpu,
    "node-heap-profile": _node_heap,
    "nsight-compute": _nsight_compute,
    "nsight-systems": _nsight_systems,
    "nvbench": _nvbench,
    "observations": _observations,
    "perf": _perf,
    "py-spy": _py_spy,
    "pyperf": _pyperf,
    "pytest": _pytest,
    "rocprofv3": _rocprof,
    "torch-profiler": _torch_profiler,
    "triton": _triton,
    "xctrace": _xctrace,
}


def build_capture_invocation(
    provider_id: str,
    target_argv: list[str],
    environment: dict[str, str],
    arguments: CaptureArguments,
    directory: Path,
    managed_executable: ManagedExecutable,
) -> CaptureInvocation:
    try:
        builder = CAPTURE_BUILDERS[provider_id]
    except KeyError as error:
        raise RuntimeFailure(
            "UNKNOWN_OPERATION", f"Unknown capture provider: {provider_id}"
        ) from error
    return builder(
        CaptureBuildRequest(target_argv, environment, arguments, directory), managed_executable
    )


def collect_capture_artifact(
    artifact: CaptureArtifact,
    *,
    provider_id: str,
    max_bytes: int,
    max_files: int,
) -> NativeOutput:
    try:
        sources = resolve_capture_artifacts(
            artifact.path,
            format_name=artifact.format_name,
            role=artifact.role,
            provider_id=provider_id,
            max_bytes=max_bytes,
            max_files=max_files,
        )
    except (NativeSourceIOError, OSError):
        return RejectedNativeOutput(artifact.role, "ARTIFACT_IO_FAILURE")
    except RuntimeFailure as error:
        return RejectedNativeOutput(artifact.role, error.code)
    if not sources:
        return MissingNativeOutput(artifact.role)
    return CapturedNativeOutput(tuple(sources))


def resolve_capture_artifacts(
    path: Path,
    *,
    format_name: str,
    role: str,
    provider_id: str,
    max_bytes: int,
    max_files: int,
) -> list[NativeSource]:
    """Admit native output, retaining Node's distinct process/thread profile filenames."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return []
    if stat.S_ISLNK(mode):
        raise RuntimeFailure("INVALID_INPUT", "Capture artifact must not be a symlink")
    is_directory = stat.S_ISDIR(mode)
    if not (stat.S_ISREG(mode) or is_directory):
        raise RuntimeFailure(
            "INVALID_INPUT", "Capture artifact must be a regular file or directory"
        )
    profiles = is_directory and provider_id in {"node-cpu-profile", "node-heap-profile"}
    members = directory_files(path, max_files=max_files) if profiles else [path]
    sources: list[NativeSource] = []
    remaining_bytes = max_bytes
    remaining_files = max_files
    for member in members:
        if profiles and (member.parent != path or member.suffix != f".{format_name}"):
            raise RuntimeFailure(
                "INVALID_INPUT", "Node capture directory contains unexpected output"
            )
        inventory = inventory_native_source(
            member, max_bytes=remaining_bytes, max_files=remaining_files
        )
        # Even a sample-free perf.data has a header. An empty placeholder is no profile.
        if format_name == "perf-data" and inventory.size_bytes == 0:
            continue
        remaining_bytes -= inventory.size_bytes
        remaining_files -= inventory.file_count
        if inventory.file_count:
            sources.append(
                NativeSource(
                    member,
                    inventory.sha256,
                    inventory.size_bytes,
                    format_name,
                    provider_id,
                    f"{role}/{member.name}" if profiles else role,
                    directory_members=inventory.directory_members,
                )
            )
    return sources
