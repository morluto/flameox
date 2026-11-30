from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.command_binding import ExecutableResolver
from flameox.executable_models import (
    ExecutableResolutionRequest,
    ExecutableTrustPolicy,
)
from flameox.execution import ExecutionRequest, SubprocessBroker
from flameox.runtime_errors import DomainError, ErrorCode

pytestmark = [pytest.mark.integration, pytest.mark.process, pytest.mark.serial]


@pytest.mark.skipif(os.name != "posix", reason="Uses a local executable script")
@pytest.mark.parametrize(
    "change", ["replace-before-open", "rewrite-after-open", "replace-after-open"]
)
@settings(max_examples=4, deadline=None)
@given(exit_status=st.integers(0, 255))
def test_executable_binding_rejects_a_changed_fingerprint_source(
    change: str, exit_status: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        executable, replacement, saved = (root / name for name in ("tool", "new", "saved"))
        original_bytes = f"#!/bin/sh\nexit {exit_status}\n".encode()
        replacement_bytes = original_bytes + b"# changed bytes\n"
        executable.write_bytes(original_bytes)
        executable.chmod(0o700)
        replacement.write_bytes(replacement_bytes)
        replacement.chmod(0o700)
        original_metadata = executable.stat()
        resolver = ExecutableResolver()
        expected = resolver.require_host_tool(str(executable))
        native_open, native_fstat = os.open, os.fstat
        interrupted = False

        def replace() -> None:
            executable.rename(saved)
            replacement.rename(executable)

        def restore() -> None:
            executable.rename(replacement)
            saved.rename(executable)

        def open_file(path: str | bytes | Path, flags: int, *args: int) -> int:
            nonlocal interrupted
            if path != executable or change != "replace-before-open":
                return native_open(path, flags, *args)
            interrupted = True
            replace()
            try:
                return native_open(path, flags, *args)
            finally:
                restore()

        def observe_descriptor(descriptor: int) -> os.stat_result:
            nonlocal interrupted
            metadata = native_fstat(descriptor)
            if (
                not interrupted
                and change != "replace-before-open"
                and os.path.samestat(metadata, original_metadata)
            ):
                interrupted = True
                if change == "rewrite-after-open":
                    executable.write_bytes(replacement_bytes)
                else:
                    replace()
            return metadata

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "open", open_file)
            patch.setattr(os, "fstat", observe_descriptor)
            with pytest.raises(DomainError) as failure:
                resolver.require_host_tool(str(executable))
        assert interrupted
        assert failure.value.code is ErrorCode.EXECUTION_FAILURE
        if saved.exists():
            restore()
        if change == "rewrite-after-open":
            executable.write_bytes(original_bytes)
            os.utime(executable, ns=(original_metadata.st_atime_ns, original_metadata.st_mtime_ns))
        assert resolver.require_host_tool(str(executable)) == expected


@pytest.mark.skipif(os.name != "posix", reason="Uses a local executable script")
@settings(max_examples=6, deadline=None)
@given(exit_status=st.integers(0, 255), reason=st.sampled_from([errno.EIO, errno.EACCES]))
def test_executable_binding_releases_descriptor_when_stream_creation_fails(
    exit_status: int, reason: int
) -> None:
    with TemporaryDirectory() as directory:
        executable = Path(directory) / "tool"
        executable.write_text(f"#!/bin/sh\nexit {exit_status}\n")
        executable.chmod(0o700)
        resolver = ExecutableResolver()
        expected = resolver.require_host_tool(str(executable))
        descriptors: list[int] = []

        def reject_stream(descriptor: int, *_args: object, **_kwargs: object) -> None:
            descriptors.append(descriptor)
            raise OSError(reason, "Cannot wrap the executable")

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "fdopen", reject_stream)
                with pytest.raises(DomainError) as failure:
                    resolver.require_host_tool(str(executable))
            assert failure.value.code is ErrorCode.EXECUTION_FAILURE
            (descriptor,) = descriptors
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF
            assert resolver.require_host_tool(str(executable)) == expected
        finally:
            for descriptor in descriptors:
                with suppress(OSError):
                    os.close(descriptor)


@pytest.mark.anyio
@pytest.mark.parametrize("cwd_name", ["nested", f"left{os.pathsep}right"])
@pytest.mark.parametrize(
    "token",
    [
        "tool",
        pytest.param(
            r"tool\sample",
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX filename with backslash"),
        ),
    ],
)
async def test_broker_executes_the_bound_executable_without_repeating_path_search(
    tmp_path: Path,
    token: str,
    cwd_name: str,
) -> None:
    cwd = tmp_path / cwd_name
    cwd.mkdir()
    executable = cwd / "bin" / (f"{token}.exe" if os.name == "nt" else token)
    executable.parent.mkdir()
    try:
        executable.symlink_to(sys.executable)
    except OSError:
        pytest.skip("creating an executable symlink is unavailable on this host")
    if os.name == "posix":
        shadow = cwd / token
        shadow.write_text("#!/bin/sh\necho cwd executable\n")
        shadow.chmod(0o755)
    binding = ExecutableResolver().resolve(
        ExecutableResolutionRequest(
            token=token,
            cwd=cwd,
            environment={"PATH": os.pathsep.join(("missing", "bin"))},
            policy=ExecutableTrustPolicy.TRUSTED_HOST_TOOL,
        )
    )

    outcome = await SubprocessBroker().run(
        ExecutionRequest(
            argv=(token, "-c", "print('bound executable')"),
            executable_binding=binding,
            cwd=cwd,
            environment_allowlist=(),
            environment_overrides={"PATH": ""},
            allowed_working_roots=(cwd,),
        )
    )

    assert outcome.stdout == b"bound executable\n"
    assert outcome.executable_binding == binding
    assert binding.matched_path_entry == (cwd / "bin").resolve()


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable and filesystem timestamps")
@settings(max_examples=12, deadline=None)
@example(modified_ns=-1_000_000_000)
@given(modified_ns=st.integers(min_value=-(10**18), max_value=10**18))
def test_executable_binding_preserves_signed_filesystem_times(modified_ns: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        executable = root / "tool"
        executable.write_text("#!/bin/sh\necho bound\n")
        executable.chmod(0o755)
        os.utime(executable, ns=(0, modified_ns))
        observed = executable.stat().st_mtime_ns
        binding = ExecutableResolver().require_host_tool(str(executable), cwd=root)
        request = ExecutionRequest(
            argv=(str(executable),),
            executable_binding=binding,
            cwd=root,
            allowed_working_roots=(root,),
        )
        broker = SubprocessBroker()
        outcome = broker.run_sync(request)
        assert outcome.stdout == b"bound\n"
        assert outcome.executable_binding.identity.modified_ns == observed

        os.utime(executable, ns=(0, observed + 5_000_000_000))
        with pytest.raises(DomainError) as caught:
            broker.run_sync(request)
        assert caught.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT


@pytest.mark.anyio
async def test_broker_rejects_an_executable_changed_after_binding(tmp_path: Path) -> None:
    executable = tmp_path / ("tool.exe" if os.name == "nt" else "tool")
    shutil.copy2(sys.executable, executable)
    executable.chmod(0o755)
    binding = ExecutableResolver().resolve(
        ExecutableResolutionRequest(
            token=str(executable),
            cwd=tmp_path,
            environment={},
            policy=ExecutableTrustPolicy.PROJECT_BOUND,
            allowed_roots=(tmp_path,),
        )
    )
    with executable.open("ab") as stream:
        stream.write(b"changed after planning")

    with pytest.raises(DomainError) as caught:
        await SubprocessBroker().run(
            ExecutionRequest(
                argv=(str(executable), "-c", "from pathlib import Path; Path('executed').touch()"),
                executable_binding=binding,
                cwd=tmp_path,
                allowed_working_roots=(tmp_path,),
            )
        )

    assert caught.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
    assert not (tmp_path / "executed").exists()


@pytest.mark.skipif(os.name != "posix", reason="FIFOs require POSIX")
@pytest.mark.parametrize(
    "boundary",
    [
        "filesystem",
        "executable",
        "repository",
        "manifest",
        "artifact_metadata",
        "native_copy",
        "native_hash",
    ],
)
def test_special_files_are_rejected_without_blocking(tmp_path: Path, boundary: str) -> None:
    script = """
import os, shutil, sys
from pathlib import Path
from flameox.command_binding import ExecutableResolver
from flameox.executable_models import ExecutableResolutionRequest, ExecutableTrustPolicy
from flameox.filesystem import BoundedFileSystem
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
from flameox.source_files import NativeSource, copy_verified_file, sha256_file
root = Path(sys.argv[1])
path = root / 'native'
if sys.argv[2] in {'native_copy', 'native_hash'}:
    path.write_bytes(b'admitted')
    digest, size = sha256_file(path)
    source = NativeSource(path, digest, size, 'text', None, 'input')
    path.unlink()
repository_boundary = sys.argv[2] in {'repository', 'manifest', 'artifact_metadata'}
if repository_boundary:
    path.write_text('native evidence')
    runtime = AnalysisRuntime(evidence_directory=root / 'store')
    result = runtime.analyze('preview_artifact', [PathSource(path=str(path))], {})
    evidence_id = runtime.preserve_evidence(result['analysis_id'])['evidence_id']
    if sys.argv[2] == 'repository':
        path = root / 'store' / 'repository.json'
    elif sys.argv[2] == 'manifest':
        path = (root / 'store' / 'evidence' / 'sha256'
                / evidence_id[:2] / evidence_id / 'manifest.json')
    else:
        path = next((root / 'store' / 'artifacts' / 'sha256').glob('*/*/artifact.json'))
    path.unlink()
if sys.argv[2] == 'executable':
    shutil.copy2(sys.executable, path)
    resolver = ExecutableResolver()
    binding = resolver.resolve(ExecutableResolutionRequest(
        token=str(path), cwd=root, environment={},
        policy=ExecutableTrustPolicy.TRUSTED_HOST_TOOL))
    path.unlink()
os.mkfifo(path)
try:
    if repository_boundary:
        runtime.read_evidence(evidence_id)
    elif sys.argv[2] == 'filesystem':
        BoundedFileSystem((root,)).read_bytes(path, max_bytes=1024)
    elif sys.argv[2] == 'native_copy':
        copy_verified_file(source, root / 'copy')
    elif sys.argv[2] == 'native_hash':
        sha256_file(path)
    else:
        resolver.revalidate(binding)
except (DomainError, RuntimeFailure) as error:
    expected = ('REPOSITORY_CORRUPTION' if repository_boundary
                else 'EXECUTION_FAILURE' if sys.argv[2] == 'filesystem'
                else 'INVALID_INPUT' if sys.argv[2] == 'native_hash'
                else 'MISSING_OR_CHANGED_INPUT')
    assert error.code == expected
else:
    raise AssertionError('special file was accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), boundary],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.anyio
@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink fixture")
async def test_executable_symlink_loops_return_typed_failures_before_launch(tmp_path: Path) -> None:
    from flameox.runtime import AnalysisRuntime
    from flameox.runtime_contracts import CaptureTarget, RuntimeFailure

    executable = tmp_path / "tool"
    executable.symlink_to(sys.executable)
    resolver = ExecutableResolver()
    binding = resolver.require_host_tool(str(executable), cwd=tmp_path)
    executable.unlink()
    executable.symlink_to(executable)
    with pytest.raises(DomainError) as changed:
        await SubprocessBroker().run(
            ExecutionRequest(
                argv=(str(executable), "-c", "pass"),
                executable_binding=binding,
                cwd=tmp_path,
                allowed_working_roots=(tmp_path,),
            )
        )
    assert changed.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as admission:
            await runtime.capture_and_analyze(
                CaptureTarget(argv=[str(executable)], cwd=str(tmp_path), provider_id="direct"),
                "preview_artifact",
            )
        assert admission.value.code == "EXECUTION_FAILURE"
        assert str(tmp_path) not in admission.value.message
        assert not (tmp_path / "store").exists()
    finally:
        runtime.close()


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="POSIX path traversal semantics")
@pytest.mark.parametrize("boundary", ["capture", "broker_cwd", "broker_root", "resolver"])
@pytest.mark.parametrize("obstruction", ["loop", "file", "missing"])
async def test_working_directories_require_native_traversal(
    tmp_path: Path, boundary: str, obstruction: str
) -> None:
    from flameox.runtime import AnalysisRuntime
    from flameox.runtime_contracts import CaptureTarget, RuntimeFailure

    entry = tmp_path / "entry"
    if obstruction == "loop":
        entry.symlink_to(entry)
    elif obstruction == "file":
        entry.touch()
    invalid = entry / ".."
    marker = tmp_path / "launched"
    argv = (sys.executable, "-c", "from pathlib import Path; Path('launched').touch()")
    resolver = ExecutableResolver()
    if boundary == "capture":
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            with pytest.raises(RuntimeFailure) as admission:
                await runtime.capture_and_analyze(
                    CaptureTarget(argv=list(argv), cwd=str(invalid), provider_id="direct"),
                    "preview_artifact",
                )
        finally:
            runtime.close()
        assert admission.value.code == "INVALID_INPUT"
    elif boundary == "resolver":
        with pytest.raises(DomainError) as resolution:
            resolver.require_host_tool(sys.executable, cwd=invalid)
        assert resolution.value.code is ErrorCode.EXECUTION_FAILURE
    else:
        binding = resolver.require_host_tool(sys.executable, cwd=tmp_path)
        with pytest.raises(DomainError) as execution:
            await SubprocessBroker().run(
                ExecutionRequest(
                    argv=argv,
                    executable_binding=binding,
                    cwd=invalid if boundary == "broker_cwd" else tmp_path,
                    allowed_working_roots=(invalid if boundary == "broker_root" else tmp_path,),
                )
            )
        assert execution.value.code is ErrorCode.INVALID_INPUT
        assert str(tmp_path) not in execution.value.message
    assert not marker.exists()


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="POSIX path traversal semantics")
async def test_capture_cwd_can_traverse_a_directory_symlink_before_parent(tmp_path: Path) -> None:
    from flameox.runtime import AnalysisRuntime
    from flameox.runtime_contracts import CaptureTarget

    physical = tmp_path / "physical"
    leaf = physical / "child"
    leaf.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(leaf, target_is_directory=True)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "from pathlib import Path; print(Path.cwd().name)"],
                cwd=str(link / ".."),
                provider_id="direct",
            ),
            "preview_artifact",
        )
    finally:
        runtime.close()
    assert [row["text"] for row in result["blocks"][1]["rows"]] == ["physical"]


@pytest.mark.skipif(os.name != "posix", reason="FIFOs require POSIX")
@pytest.mark.parametrize("format_name", ["text", "json", "jsonl", "csv", "parquet", "decoder"])
def test_native_reader_rejects_fifo_replacement_after_admission(
    tmp_path: Path, format_name: str
) -> None:
    script = """
import os, sys
from pathlib import Path
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
root = Path(sys.argv[1])
path = root / "native"
path.write_text('{"row":1}')
runtime = AnalysisRuntime(evidence_directory=root / "store")
if sys.argv[2] == "decoder":
    reader = root / "trace_processor"
    os.mkfifo(reader)
    os.environ["FLAMEOX_TRACE_PROCESSOR"] = str(reader)
    try:
        runtime.analyze("summarize_trace", [PathSource(path=str(path), format="chrome-trace")], {})
    except RuntimeFailure as error:
        assert error.code == "UNAVAILABLE_CAPABILITY", error.code
    else:
        raise AssertionError("special decoder accepted")
else:
    original = runtime._read_rows
    def changed(*args, **kwargs):
        path.unlink()
        os.mkfifo(path)
        return original(*args, **kwargs)
    runtime._read_rows = changed
    try:
        runtime.analyze("preview_artifact", [PathSource(path=str(path), format=sys.argv[2])], {})
    except RuntimeFailure as error:
        assert error.code == "MISSING_OR_CHANGED_INPUT", error.code
    else:
        raise AssertionError("special input accepted")
runtime.close()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), format_name],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 0, result.stderr
