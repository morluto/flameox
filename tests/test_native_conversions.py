from __future__ import annotations

import errno
import os
import shutil
import sys
import tempfile
from contextlib import AbstractContextManager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox import source_files
from flameox.execution import ProcessExecutionError
from flameox.filesystem import BoundedFileSystem
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RequestLimits, RuntimeFailure


@pytest.mark.process
@pytest.mark.parametrize("exporter", ["xcrun", "nsys"])
@pytest.mark.parametrize("failure_mode", ["nonzero", "missing", "timeout", "mutate-input"])
def test_native_export_failure_discards_partial_files_and_retry_reuses_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exporter: str, failure_mode: str
) -> None:
    """Real fault-injection executables exercise the broker, not native vendor exporters."""
    mode = tmp_path / "mode"
    mode.write_text(failure_mode)
    calls = tmp_path / "calls"
    fixture = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"name": ["work"], "duration": [42]}), fixture)
    executable = tmp_path / exporter
    executable.write_text(
        f"#!{sys.executable}\n"
        "import shutil, sys, time\n"
        "from pathlib import Path\n"
        f"mode = Path({str(mode)!r}).read_text()\n"
        f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')\n"
        "output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "(output.parent / 'partial-sidecar').write_text('partial')\n"
        "if mode != 'missing':\n"
        f"    if {exporter!r} == 'nsys':\n"
        "        output = output.with_suffix('.parquetdir')\n"
        "        output.mkdir()\n"
        f"        shutil.copyfile({str(fixture)!r}, output / 'CUDA_GPU_KERN_SUM.parquet')\n"
        "    else:\n"
        "        output.write_text('<trace><run name=\"sample\"/></trace>')\n"
        "if mode == 'mutate-input':\n"
        f"    source = Path(sys.argv[-1] if {exporter!r} == 'nsys' "
        "else sys.argv[sys.argv.index('--input') + 1])\n"
        "    source.write_bytes(b'staged artifact')\n"
        "if mode == 'timeout': time.sleep(30)\n"
        "if mode == 'success': print('x' * 2048)\n"
        "sys.exit(7 if mode == 'nonzero' else 0)\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    native = tmp_path / "native"
    native.write_bytes(b"native artifact")
    source = PathSource(path=str(native), format="xctrace" if exporter == "xcrun" else "nsys-rep")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "summarize_trace",
                [source],
                {},
                limits=RequestLimits(timeout_seconds=2 if failure_mode == "timeout" else 20),
            )
        assert failure.value.code == (
            "DECODE_FAILURE" if failure_mode in {"nonzero", "mutate-input"} else "EXECUTION_FAILURE"
        )
        if failure_mode == "timeout":
            cause = failure.value.__cause__
            assert isinstance(cause, ProcessExecutionError)
            assert cause.process.cancellation_cause is not None
            assert cause.process.cancellation_cause.value == "timeout"
            assert cause.process.cleanup_complete
        assert not list((runtime.scratch / "conversions").iterdir())
        assert not list(runtime.scratch.glob("native-input-*"))
        assert native.read_bytes() == b"native artifact"

        mode.write_text("success")
        first = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=1))
        second = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=2))
        assert first["coverage"]["rows_returned"] >= 1
        assert second["coverage"]["complete"]
        assert calls.read_text().splitlines() == ["run", "run"]
        with pytest.raises(RuntimeFailure) as constrained:
            runtime.analyze(
                "summarize_trace", [source], {}, limits=RequestLimits(max_output_bytes=1024)
            )
        assert constrained.value.code == "EXECUTION_FAILURE"
        # Each change to an execution ceiling requires one new native export.
        for limits in (
            RequestLimits(timeout_seconds=60),
            RequestLimits(max_memory_bytes=512 * 1024**2),
        ):
            for page_size in (1, 2):
                request = limits.model_copy(update={"max_rows": page_size})
                runtime.analyze("summarize_trace", [source], {}, limits=request)
        assert calls.read_text().splitlines() == ["run"] * 5
    finally:
        runtime.close()


def _seen_before(seen: set[Path], path: Path, root: Path) -> bool:
    if not path.is_relative_to(root):
        return False
    repeated = path in seen
    seen.add(path)
    return repeated


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize(
    ("stage", "converter"),
    [
        ("free-space", "perf"),
        ("directory", "perf"),
        ("copy-source", "perf"),
        ("verify-file", "perf"),
        ("verify-tree", "xcrun"),
        ("output-root", "perf"),
        ("output-root", "xcrun"),
        ("output-directory", "perf"),
        ("output-directory", "xcrun"),
        ("read-export-file", "xcrun"),
        ("read-export-directory", "nsys"),
        ("reread-export-file", "xcrun"),
        ("reread-export-directory", "nsys"),
    ],
)
@settings(max_examples=3, deadline=None)
@given(
    payload=st.binary(min_size=1, max_size=32), reason=st.sampled_from([errno.EIO, errno.EACCES])
)
def test_native_converter_io_failure_preserves_input_and_allows_retry(
    stage: str, converter: str, payload: bytes, reason: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as settings:
        root = Path(directory).resolve()
        uses_tree = converter == "xcrun"
        tool = root / converter
        format_name = {"perf": "perf-data", "xcrun": "xctrace", "nsys": "nsys-rep"}[converter]
        source = root / format_name
        if uses_tree:
            source.mkdir()
        native = source / "member" if uses_tree else source
        native.write_bytes(payload)
        ran = root / "ran"
        table = root / "output.parquet"
        if converter == "nsys":
            pq.write_table(pa.table({"start_ns": [1]}), table)
        tool.write_text(f"""#!{sys.executable}
from pathlib import Path
import shutil, sys

Path({str(ran)!r}).touch()
if {converter!r} == "perf":
    print(' 1 unit+0x0')
else:
    out = Path(sys.argv[sys.argv.index('--output') + 1])
    if {converter!r} == "xcrun":
        out.write_text('<trace><run name="unit"/></trace>')
    else:
        out = out.with_suffix('.parquetdir')
        out.mkdir()
        shutil.copyfile({str(table)!r}, out / 'CUDA_GPU_KERN_SUM.parquet')
""")
        tool.chmod(0o755)
        settings.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        fault = OSError(reason, "test native staging storage failure")
        operation = "rank_cpu_hotspots" if converter == "perf" else "summarize_trace"
        sources = [PathSource(path=str(source), format=format_name)]
        output_root = runtime.scratch / "conversions"
        disk_usage, mkdtemp, mkdir = shutil.disk_usage, tempfile.mkdtemp, Path.mkdir
        open_regular = BoundedFileSystem.open_regular
        directory_files = source_files.directory_files

        def probe(path: str | Path) -> Any:
            if stage == "free-space" and Path(path).resolve() == runtime.scratch.resolve():
                raise fault
            return disk_usage(path)

        def make_directory(
            suffix: str | None = None, prefix: str | None = None, dir: str | Path | None = None
        ) -> str:
            if (stage == "directory" and prefix == "native-input-") or (
                stage == "output-directory" and dir == output_root
            ):
                raise fault
            return mkdtemp(suffix, prefix, dir)

        def make_root(
            path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
        ) -> None:
            if stage == "output-root" and path == output_root:
                raise fault
            mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

        def is_staged(path: Path) -> bool:
            return any(parent.name.startswith("native-input-") for parent in path.parents)

        source_opens = 0
        hashed_exports: set[Path] = set()

        def open_file(
            fs: BoundedFileSystem, path: Path, **kwargs: Any
        ) -> AbstractContextManager[int]:
            nonlocal source_opens
            # Let the initial export hash succeed, then fail a later verified read.
            if stage.startswith("reread-export-") and _seen_before(
                hashed_exports, path, output_root
            ):
                raise fault
            if stage == "copy-source" and path.resolve() == native.resolve():
                source_opens += 1
                if source_opens > 1:
                    raise fault
            if (stage == "verify-file" and is_staged(path)) or (
                stage == "read-export-file" and path.is_relative_to(output_root)
            ):
                raise fault
            return open_regular(fs, path, **kwargs)

        def unreadable_directory(_path: Path) -> Any:
            raise fault

        def enumerate_files(path: Path, *, max_files: int | None = None) -> list[Path]:
            with pytest.MonkeyPatch.context() as scan:
                if (stage == "verify-tree" and is_staged(path)) or (
                    stage == "read-export-directory" and path.is_relative_to(output_root)
                ):
                    scan.setattr(os, "scandir", unreadable_directory)
                return directory_files(path, max_files=max_files)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(Path, "mkdir", make_root)
                patch.setattr(shutil, "disk_usage", probe)
                patch.setattr(tempfile, "mkdtemp", make_directory)
                patch.setattr(BoundedFileSystem, "open_regular", open_file)
                patch.setattr(source_files, "directory_files", enumerate_files)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == "IO_FAILURE"
            assert ran.exists() == stage.startswith(("verify-", "read-export-", "reread-export-"))
            assert hashed_exports or not stage.startswith("reread-export-")
            assert native.read_bytes() == payload
            assert not list(runtime.scratch.glob("native-input-*"))
            assert not output_root.exists() or not list(output_root.iterdir())
            result = runtime.analyze(operation, sources, {})
            assert result["coverage"]["rows_returned"] > 0
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize("stage", ["allocate", "attach", "write", "flush"])
@settings(max_examples=4, deadline=None)
@given(samples=st.integers(1, 12))
def test_perf_cache_publication_failure_releases_files_and_descriptors(
    stage: str, samples: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as settings:
        root = Path(directory).resolve()
        native = root / "perf.data"
        original = b"native samples"
        native.write_bytes(original)
        perf = root / "perf"
        output = " 1 leaf+0x0\n" * samples
        perf.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({output!r})\n")
        perf.chmod(0o755)
        settings.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [PathSource(path=str(native), format="perf-data")]
        mkstemp, fdopen = tempfile.mkstemp, os.fdopen
        descriptor: int | None = None

        def create_file(
            suffix: str | None = None,
            prefix: str | None = None,
            dir: str | Path | None = None,
            text: bool = False,
        ) -> tuple[int, str]:
            nonlocal descriptor
            if prefix != "perf-":
                return mkstemp(suffix, prefix, dir, text)
            if stage == "allocate":
                raise OSError(errno.ENOSPC, "test perf output allocation failed")
            descriptor, filename = mkstemp(suffix, prefix, dir, text)
            return descriptor, filename

        class FaultyStream:
            """Fail the perf output write itself, or the buffered flush when the stream closes."""

            def __init__(self, stream: Any) -> None:
                self.stream = stream

            def __enter__(self) -> FaultyStream:
                return self

            def __exit__(self, *exc: object) -> None:
                try:
                    if stage == "flush" and exc[0] is None:
                        raise OSError(errno.ENOSPC, "test perf output flush failed")
                finally:
                    self.stream.close()

            def write(self, data: bytes) -> int:
                if stage == "write":
                    raise OSError(errno.EIO, "test perf output write failed")
                return int(self.stream.write(data))

        def open_file(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if fd == descriptor and mode == "wb":
                if stage == "attach":
                    raise OSError(errno.EIO, "test perf output stream attachment failed")
                return FaultyStream(fdopen(fd, mode, *args, **kwargs))
            return fdopen(fd, mode, *args, **kwargs)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(tempfile, "mkstemp", create_file)
                patch.setattr(os, "fdopen", open_file)
                with pytest.raises(RuntimeFailure) as rejected:
                    runtime.analyze("rank_cpu_hotspots", sources, {})
                if stage != "allocate":
                    assert descriptor is not None
                    with pytest.raises(OSError) as closed:
                        os.fstat(descriptor)
                    assert closed.value.errno == errno.EBADF
                    descriptor = None
                assert rejected.value.code == "IO_FAILURE"

            assert not list((runtime.scratch / "conversions").iterdir())
            assert native.read_bytes() == original
            result = runtime.analyze("rank_cpu_hotspots", sources, {})
            assert result["blocks"][0]["values"]["sample_count"] == samples
        finally:
            if descriptor is not None:
                with suppress(OSError):
                    os.close(descriptor)
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@settings(max_examples=4, deadline=None)
@given(samples=st.integers(1, 20), reason=st.sampled_from([errno.EIO, errno.ENOSPC]))
def test_perf_conversion_releases_staged_descriptor_when_stream_creation_fails(
    samples: int, reason: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as environment:
        root = Path(directory)
        perf = root / "perf"
        line = " 1 leaf+0x0\n"
        perf.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({line!r} * {samples})")
        perf.chmod(0o755)
        environment.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        native = root / "perf.data"
        native.write_bytes(b"native profile")
        sources = [PathSource(path=str(native), format="perf-data")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        conversions = runtime.scratch / "conversions"
        descriptors: list[int] = []
        fdopen = os.fdopen

        def reject_conversion_stream(descriptor: int, mode: str, **kwargs: Any) -> Any:
            if mode == "wb" and any(
                os.path.samestat(os.fstat(descriptor), path.stat())
                for path in conversions.glob("perf-*")
            ):
                descriptors.append(descriptor)
                raise OSError(reason, "Cannot wrap the staged conversion")
            return fdopen(descriptor, mode, **kwargs)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "fdopen", reject_conversion_stream)
                with pytest.raises(RuntimeFailure):
                    runtime.analyze("rank_cpu_hotspots", sources, {})
            (descriptor,) = descriptors
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF
            assert not list(conversions.iterdir())
            assert native.read_bytes() == b"native profile"
            retry = runtime.analyze("rank_cpu_hotspots", sources, {})
            assert retry["blocks"][0]["values"]["sample_count"] == samples
        finally:
            for descriptor in descriptors:
                with suppress(OSError):
                    os.close(descriptor)
            runtime.close()


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(samples=st.integers(100, 230), headroom=st.integers(1, 1024))
def test_perf_decoder_budget_applies_after_an_unconstrained_conversion(
    samples: int, headroom: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        perf = root / "perf"
        line = " 1 leaf+0x0\n"
        perf.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write({line!r} * {samples})")
        perf.chmod(0o755)
        patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        native = root / "perf.data"
        native.write_bytes(b"native profile")
        sources = [PathSource(path=str(native), format="perf-data")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            tight = RequestLimits(max_output_bytes=1024)
            with pytest.raises(RuntimeFailure) as cold:
                runtime.analyze("rank_cpu_hotspots", sources, {}, limits=tight)
            enough = RequestLimits(max_output_bytes=len(line) * samples + headroom)
            full = runtime.analyze("rank_cpu_hotspots", sources, {}, limits=enough)
            assert full["blocks"][0]["values"]["sample_count"] == samples
            with pytest.raises(RuntimeFailure) as warm:
                runtime.analyze("rank_cpu_hotspots", sources, {}, limits=tight)
            assert warm.value.code == cold.value.code
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize(
    ("converter", "format_name", "operation", "bundle"),
    [
        ("perf", "perf-data", "rank_cpu_hotspots", False),
        ("nsys", "nsys-rep", "summarize_trace", False),
        ("xcrun", "xctrace", "summarize_trace", False),
        ("xcrun", "xctrace", "summarize_trace", True),
    ],
)
@pytest.mark.parametrize("restore", [False, True])
@settings(max_examples=4, deadline=None)
@given(value=st.integers(2, 8))
def test_native_converter_does_not_cache_output_from_replaced_input(
    converter: str, format_name: str, operation: str, bundle: bool, restore: bool, value: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / ("recording.trace" if bundle else "native")
        if bundle:
            source.mkdir()
        artifact = source / "marker" if bundle else source
        original, revised = str(value), str(value ^ 1)
        artifact.write_text(original)
        calls = root / "reads"
        if converter == "nsys":
            for item in (original, revised):
                pq.write_table(pa.table({"value": [int(item)]}), root / f"{item}.parquet")

        executable = root / converter
        executable.write_text(
            f"#!{sys.executable}\n"
            "import shutil, sys\n"
            "from pathlib import Path\n"
            f"converter = {converter!r}\n"
            "source = Path(sys.argv[-1] if converter == 'nsys' "
            "else sys.argv[sys.argv.index('--input') + 1])\n"
            "if source.is_dir(): source = source / 'marker'\n"
            "measurement = source.read_text()\n"
            f"with Path({str(calls)!r}).open('a') as log: log.write(measurement + '\\n')\n"
            "if converter == 'perf':\n"
            "    print(' 1 value-' + measurement + '+0x0')\n"
            "else:\n"
            "    output = Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "    if converter == 'nsys':\n"
            "        output = output.with_suffix('.parquetdir')\n"
            "        output.mkdir()\n"
            f"        shutil.copyfile(Path({str(root)!r}) / (measurement + '.parquet'), "
            "output / 'CUDA_GPU_KERN_SUM.parquet')\n"
            "    else:\n"
            "        output.write_text('<trace><run value=\"' + measurement + '\"/></trace>')\n"
        )
        executable.chmod(0o755)

        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
            runtime = AnalysisRuntime(evidence_directory=root / "store")
            subject = "_perf_data_hotspots" if converter == "perf" else "_export_trace"
            decode = getattr(runtime, subject)
            inputs = [PathSource(path=str(source), format=format_name)]

            def substitute(*args: Any, **kwargs: Any) -> Any:
                artifact.write_text(revised)
                try:
                    return decode(*args, **kwargs)
                finally:
                    if restore:
                        artifact.write_text(original)

            try:
                with pytest.MonkeyPatch.context() as mutation:
                    mutation.setattr(runtime, subject, substitute)
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze(operation, inputs, {})
                    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                artifact.write_text(original)
                result = runtime.analyze(operation, inputs, {})
                rows = result["blocks"][1]["rows"]
                if converter == "perf":
                    assert rows[0]["function"] == f"value-{original}"
                elif converter == "nsys":
                    assert rows[0]["value"] == value
                else:
                    assert rows[0]["attributes"]["value"] == original
                assert calls.read_text().splitlines() == [original]
            finally:
                runtime.close()


@settings(max_examples=6, deadline=None)
@given(value=st.integers(2, 8))
def test_nsight_parquet_projection_reads_the_admitted_members(value: int) -> None:
    def encode(number: int) -> bytes:
        sink = pa.BufferOutputStream()
        pq.write_table(
            pa.table({"value": [number]}),
            sink,
            compression="none",
            use_dictionary=False,
            write_statistics=False,
        )
        return sink.getvalue().to_pybytes()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "native.parquetdir"
        bundle.mkdir()
        table = bundle / "CUDA_GPU_KERN_SUM.parquet"
        original, revised = encode(value), encode(value ^ 1)
        assert len(original) == len(revised) and original != revised
        table.write_bytes(original)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        sources = [PathSource(path=str(bundle), format="nsys-parquet")]
        decode = runtime._native_conversion_analysis

        def substitute(*args: Any, **kwargs: Any) -> Any:
            table.write_bytes(revised)
            try:
                return decode(*args, **kwargs)
            finally:
                table.write_bytes(original)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime, "_native_conversion_analysis", substitute)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("summarize_trace", sources, {})
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            for data, expected in ((original, value), (revised, value ^ 1)):
                table.write_bytes(data)
                result = runtime.analyze("summarize_trace", sources, {})
                assert result["blocks"][1]["rows"][0]["value"] == expected
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize(
    ("converter", "format_name", "operation"),
    [
        ("perf", "perf-data", "rank_cpu_hotspots"),
        ("nsys", "nsys-rep", "summarize_trace"),
        ("xcrun", "xctrace", "summarize_trace"),
    ],
)
@pytest.mark.parametrize("fail_after_rebuild", [False, True], ids=["repair", "failed-rebuild"])
@settings(max_examples=3, deadline=None)
@given(native=st.text(alphabet="abcdef", min_size=1, max_size=8), remove=st.booleans())
@example(native="a", remove=False)
@example(native="b", remove=True)
def test_warm_conversion_rebuilds_a_changed_output(
    converter: str,
    format_name: str,
    operation: str,
    fail_after_rebuild: bool,
    native: str,
    remove: bool,
) -> None:
    def measured(result: dict[str, Any]) -> list[str]:
        rows = result["blocks"][-1]["rows"]
        if converter == "xcrun":
            return [row["attributes"]["name"] for row in rows if row["element"] == "run"]
        field = "function" if converter == "perf" else "name"
        return [row[field] for row in rows]

    with TemporaryDirectory() as directory:
        root = Path(directory)
        original, revised = f"original-{native}", f"revision-{native}"
        initial_table = root / "original.parquet"
        calls = root / "calls"
        pq.write_table(pa.table({"name": [original]}), initial_table)
        executable = root / converter
        executable.write_text(
            f"#!{sys.executable}\n"
            "import sys,shutil\n"
            "from pathlib import Path\n"
            f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')\n"
            f"name={converter!r}\n"
            f"if name=='perf': print(' 1 ' + {original!r} + '+0x0')\n"
            "else:\n"
            "    out = Path(sys.argv[sys.argv.index('--output')+1])\n"
            "    if name=='xcrun':\n"
            f"        out.write_text({f'<trace><run name="{original}"/></trace>'!r})\n"
            "    else:\n"
            "        out = out.with_suffix('.parquetdir')\n"
            "        out.mkdir()\n"
            f"        shutil.copyfile({str(initial_table)!r}, out/'CUDA_GPU_KERN_SUM.parquet')\n"
        )
        executable.chmod(0o755)
        source = root / "native"
        payload = b"unchanged native input"
        source.write_bytes(payload)
        inputs = [PathSource(path=str(source), format=format_name)]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
                initial = runtime.analyze(operation, inputs, {}, limits=RequestLimits(max_rows=1))
                assert measured(initial) == [original]
                conversions = runtime.scratch / "conversions"
                pattern = {"perf": "perf-*", "xcrun": "toc.xml", "nsys": "*.parquet"}[converter]
                artifact = next(conversions.rglob(pattern))
                if remove:
                    artifact.unlink()
                elif converter == "nsys":
                    pq.write_table(pa.table({"name": [revised]}), artifact)
                else:
                    artifact.write_text(artifact.read_text().replace(original, revised))
                limits = RequestLimits(max_rows=2)
                if fail_after_rebuild:
                    project = runtime._provider_analysis

                    def change_after_projection(*args: Any, **kwargs: Any) -> Any:
                        result = project(*args, **kwargs)
                        source.write_bytes(payload[:-1] + b"!")
                        return result

                    with pytest.MonkeyPatch.context() as failure:
                        failure.setattr(runtime, "_provider_analysis", change_after_projection)
                        with pytest.raises(RuntimeFailure) as error:
                            runtime.analyze(operation, inputs, {}, limits=limits)
                    assert error.value.code == "MISSING_OR_CHANGED_INPUT"
                    assert not list(conversions.iterdir())
                    assert not runtime.scratch_artifacts
                    source.write_bytes(payload)
                repaired = runtime.analyze(operation, inputs, {}, limits=limits)
            assert repaired["inputs"][0]["sha256"] == initial["inputs"][0]["sha256"]
            assert measured(repaired) == [original]
            assert calls.read_text().splitlines() == ["run"] * (3 if fail_after_rebuild else 2)
            assert not artifact.exists()
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize("headroom", [-1, 0, 1], ids=["evicted", "exact", "room"])
@settings(max_examples=4, deadline=None)
@given(samples=st.integers(100, 180))
def test_warm_conversion_reuses_output_when_a_private_copy_cannot_fit(
    headroom: int, samples: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        source = root / "perf.data"
        source.write_bytes(b"native profile")
        calls = root / "calls"
        output = " 1 leaf+0x0\n" * samples
        perf = root / "perf"
        perf.write_text(
            f"#!{sys.executable}\n"
            "from pathlib import Path\n"
            "import sys\n"
            f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')\n"
            f"sys.stdout.write({output!r})\n"
        )
        perf.chmod(0o755)
        patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        patch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_BYTES", 2 * len(output) + headroom)
        limits = RequestLimits(max_rows=1, max_output_bytes=len(output))
        inputs = [PathSource(path=str(source), format="perf-data")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            first = runtime.analyze("rank_cpu_hotspots", inputs, {}, limits=limits)
            second = runtime.analyze(
                "rank_cpu_hotspots", inputs, {}, limits=limits.model_copy(update={"max_rows": 2})
            )
            assert second["blocks"] == first["blocks"]
            assert second["blocks"][0]["values"]["sample_count"] == samples
            assert calls.read_text().splitlines() == ["run"]
            assert not list(runtime.scratch.glob("native-input-*"))
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
def test_fresh_nsight_export_fits_when_a_second_copy_would_exceed_the_file_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_ceiling = 24
    export_files = 16
    monkeypatch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_FILES", file_ceiling)
    calls = tmp_path / "calls"
    fixture = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"name": ["work"], "duration": [42]}), fixture)
    executable = tmp_path / "nsys"
    executable.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import shutil, sys",
                "from pathlib import Path",
                f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')",
                (
                    "output = Path(sys.argv[sys.argv.index('--output') + 1])"
                    ".with_suffix('.parquetdir')"
                ),
                "output.mkdir()",
                f"shutil.copyfile({str(fixture)!r}, output / 'CUDA_GPU_KERN_SUM.parquet')",
                f"for index in range(1, {export_files}):",
                "    source = output / 'CUDA_GPU_KERN_SUM.parquet'",
                "    (output / f'part-{index}.parquet').write_bytes(source.read_bytes())",
            ]
        )
        + "\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    native = tmp_path / "native"
    native.write_bytes(b"native artifact")
    source = PathSource(path=str(native), format="nsys-rep")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        first = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=1))
        second = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=2))
        assert first["blocks"][1]["rows"][0]["name"] == "work"
        assert second["blocks"][1]["rows"][0]["name"] == "work"
        assert calls.read_text().splitlines() == ["run"]
        assert not list(runtime.scratch.glob("native-input-*"))
        regular = [path for path in runtime.scratch.rglob("*") if path.is_file()]
        assert len(regular) <= file_ceiling
        assert len(list((runtime.scratch / "conversions").rglob("*.parquet"))) == export_files
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize("different_kind", [False, True], ids=["working-directory", "input-kind"])
@settings(max_examples=4, deadline=None)
@given(tag=st.text(alphabet="abcdef", min_size=1, max_size=6))
def test_conversion_reuse_distinguishes_its_input_context(different_kind: bool, tag: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        tool = root / "xcrun"
        tool.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "from pathlib import Path\n"
            "source = Path(sys.argv[sys.argv.index('--input')+1])\n"
            f"label = ('directory' if source.is_dir() else 'file') if {different_kind!r} "
            "else Path.cwd().name\n"
            "output = Path(sys.argv[sys.argv.index('--output')+1])\n"
            "output.write_text('<trace><run label=\"' + label + '\"/></trace>')\n"
        )
        tool.chmod(0o755)
        if different_kind:
            first, second = root / "file", root / "directory"
            first.touch()
            second.mkdir()
            labels = ["file", "directory"]
        else:
            labels = [f"first-{tag}", f"second-{tag}"]
            first, second = [root / label / "trace" for label in labels]
            for source in (first, second):
                source.parent.mkdir()
                source.touch()
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
                results = [
                    runtime.analyze(
                        "summarize_trace", [PathSource(path=str(path), format="xctrace")], {}
                    )
                    for path in (first, second)
                ]
            assert results[0]["inputs"][0]["sha256"] == results[1]["inputs"][0]["sha256"]
            assert [
                result["blocks"][1]["rows"][0]["attributes"]["label"] for result in results
            ] == labels
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
def test_in_place_conversion_reuse_rebuilds_a_damaged_cached_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_ceiling = 24
    export_files = 16
    monkeypatch.setattr("flameox.runtime.MAX_SESSION_SCRATCH_FILES", file_ceiling)
    calls = tmp_path / "calls"
    fixture = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"name": ["work"], "duration": [42]}), fixture)
    executable = tmp_path / "nsys"
    executable.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import shutil, sys",
                "from pathlib import Path",
                f"with Path({str(calls)!r}).open('a') as stream: stream.write('run\\n')",
                "output = Path("
                "sys.argv[sys.argv.index('--output') + 1]"
                ").with_suffix('.parquetdir')",
                "output.mkdir()",
                f"shutil.copyfile({str(fixture)!r}, output / 'CUDA_GPU_KERN_SUM.parquet')",
                f"for index in range(1, {export_files}):",
                "    source = output / 'CUDA_GPU_KERN_SUM.parquet'",
                "    (output / f'part-{index}.parquet').write_bytes(source.read_bytes())",
            ]
        )
        + "\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    native = tmp_path / "native"
    native.write_bytes(b"native artifact")
    source = PathSource(path=str(native), format="nsys-rep")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        first = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=1))
        damaged = next(path for path in (runtime.scratch / "conversions").rglob("part-1.parquet"))
        damaged.write_bytes(damaged.read_bytes()[:20])
        second = runtime.analyze("summarize_trace", [source], {}, limits=RequestLimits(max_rows=2))
        assert first["blocks"][1]["rows"][0]["name"] == "work"
        assert second["blocks"][1]["rows"][0]["name"] == "work"
        assert calls.read_text().splitlines() == ["run", "run"]
        assert not damaged.exists()
        assert len(list((runtime.scratch / "conversions").rglob("*.parquet"))) == export_files
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize("change", ["installation", "symlink", "child-path", "after-admission"])
@settings(max_examples=4, deadline=None)
@given(tag=st.text(alphabet="abcdef", min_size=1, max_size=6))
def test_native_conversion_uses_its_admitted_invocation(change: str, tag: str) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        admitted = root / f"admitted-{tag}"
        later = root / f"later-{tag}"
        admitted.mkdir()
        later.mkdir()
        script = (
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "from pathlib import Path\n"
            "output = Path(sys.argv[sys.argv.index('--output')+1])\n"
            "selected = Path(sys.argv[0])\n"
            f"label = {change!r}\n"
            "if label in {'installation', 'symlink'}: label = selected.resolve().parent.name\n"
            "else: label = Path(os.environ['PATH'].split(os.pathsep)[0]).name\n"
            "output.write_text('<trace><run label=\"' + label + '\"/></trace>')\n"
        )
        for location in (admitted, later):
            if location == later and change == "child-path":
                continue
            executable = location / "xcrun"
            distinct_bytes = location == later and change == "after-admission"
            executable.write_text(script + ("# changed executable\n" if distinct_bytes else ""))
            executable.chmod(0o755)
        system_path = os.environ.get("PATH", os.defpath)
        first_path = os.pathsep.join((str(admitted), system_path))
        second_path = os.pathsep.join((str(later), first_path))
        entry = root / "bin"
        if change == "symlink":
            entry.symlink_to(admitted, target_is_directory=True)
            first_path = second_path = os.pathsep.join((str(entry), system_path))

        source = root / "recording.trace"
        source.write_bytes(b"admitted recording")
        inputs = [PathSource(path=str(source), format="xctrace")]
        runtime = AnalysisRuntime(evidence_directory=root / "store")

        def analyze(max_rows: int, *, timeout: int = 30) -> tuple[str, str, str]:
            result = runtime.analyze(
                "summarize_trace",
                inputs,
                {},
                limits=RequestLimits(max_rows=max_rows, timeout_seconds=timeout),
            )
            evidence = runtime.preserve_evidence(result["analysis_id"])["evidence_id"]
            body = runtime.read_evidence(evidence)["body"]
            identity = body["analysis_request"]["projection_implementation"]["xcrun"]
            row = result["blocks"][1]["rows"][0]
            return row["attributes"]["label"], result["provider"]["version"], identity

        try:
            patch.setenv("PATH", first_path)
            first = analyze(1)
            assert first[0] == admitted.name
            if change == "after-admission":
                decode = runtime._provider_analysis

                def switch_path(*args: Any, **kwargs: Any) -> Any:
                    with pytest.MonkeyPatch.context() as ambient:
                        ambient.setenv("PATH", second_path)
                        return decode(*args, **kwargs)

                # A different timeout forces both projection and conversion to run.
                with pytest.MonkeyPatch.context() as during_projection:
                    during_projection.setattr(runtime, "_provider_analysis", switch_path)
                    assert analyze(2, timeout=20) == first
            else:
                if change == "symlink":
                    entry.unlink()
                    entry.symlink_to(later, target_is_directory=True)
                patch.setenv("PATH", second_path)
                second, resized = analyze(1), analyze(2)
                assert (second[0], resized[0]) == (later.name, later.name)
                assert second[1] == first[1]
                assert second[2] != first[2]
                assert resized == second
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a local converter executable")
@pytest.mark.parametrize("change", ["working-directory", "decoder-dependency"])
@settings(max_examples=3, deadline=None)
@given(tag=st.text(alphabet="abcdef", min_size=1, max_size=6))
def test_native_continuation_rejects_a_different_projection(change: str, tag: str) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        original_context = f"original-{tag}"
        original = root / original_context / "recording.trace"
        original.parent.mkdir()
        original.write_bytes(b"native trace")
        marker = root / "dependency"
        marker.write_text(original_context)
        script = root / "xcrun"
        script.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "from pathlib import Path\n"
            f"label = Path({str(marker)!r}).read_text()\n"
            + ("label = Path.cwd().name\n" if change == "working-directory" else "")
            + "output = Path(sys.argv[sys.argv.index('--output')+1])\n"
            "rows = ''.join(f'<run label=\"{label}-{i}\"/>' for i in range(2))\n"
            "output.write_text('<trace>' + rows + '</trace>')\n"
        )
        script.chmod(0o755)
        patch.setenv("PATH", os.pathsep.join((str(root), os.environ.get("PATH", os.defpath))))
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        limits = RequestLimits(max_rows=1)

        def label(result: dict[str, Any]) -> str:
            return str(result["blocks"][-1]["rows"][0]["attributes"]["label"])

        try:
            first = runtime.analyze(
                "summarize_trace",
                [PathSource(path=str(original), format="xctrace")],
                {},
                limits=limits,
            )
            assert label(first) == f"{original_context}-0"
            _, next_page = runtime.preserve_evidence_page(first["analysis_id"])
            assert next_page is not None
        finally:
            runtime.close()
        original.unlink()
        original.parent.rmdir()
        preserved = [EvidenceSource.model_validate(item) for item in next_page["sources"]]
        token = next_page["continuation"]

        if change == "decoder-dependency":
            stable = AnalysisRuntime(evidence_directory=store)
            try:
                second = stable.analyze(
                    "summarize_trace", preserved, {}, limits=limits, continuation=token
                )
                assert label(second) == f"{original_context}-1"
            finally:
                stable.close()
            marker.write_text(f"revised-{tag}")

        restarted = AnalysisRuntime(evidence_directory=store)
        try:
            with pytest.raises(RuntimeFailure) as cold:
                restarted.analyze(
                    "summarize_trace", preserved, {}, limits=limits, continuation=token
                )
            assert cold.value.code == "MISSING_OR_CHANGED_INPUT"

            revised = restarted.analyze("summarize_trace", preserved, {}, limits=limits)
            assert label(revised) != label(first)
            second = restarted.analyze(
                "summarize_trace",
                preserved,
                {},
                limits=limits,
                continuation=revised["continuation"],
            )
            assert label(second) == label(revised).removesuffix("-0") + "-1"
            with pytest.raises(RuntimeFailure) as warm:
                restarted.analyze(
                    "summarize_trace", preserved, {}, limits=limits, continuation=token
                )
            assert warm.value.code == cold.value.code
        finally:
            restarted.close()
