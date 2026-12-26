from __future__ import annotations

import cProfile
import errno
import hashlib
import os
import shlex
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, cast
from uuid import uuid4

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import Field, TypeAdapter

from flameox.execution import ProcessCancelledError
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import EvidenceSource, PathSource, RequestLimits, RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import NativeSource, sha256_file
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.protocol import (
    TYPED_WORKER_RESPONSE,
    WORKER_NATIVE_INPUT,
    WorkerApplication,
    WorkerDefinition,
    WorkerFailed,
    WorkerFailureKind,
    WorkerOperationId,
    WorkerOutputFile,
    WorkerRequestEnvelope,
    WorkerSucceeded,
    run_typed_worker,
)
from flameox.workers.pstats_contract import PSTATS_WORKER
from tests.support.processes import process_is_alive, wait_for_pid_file


def worker_definition() -> WorkerDefinition[int, int]:
    return WorkerDefinition(
        operation=WorkerOperationId.PSTATS_PARSE,
        module="lifecycle_worker",
        request=TypeAdapter(Annotated[int, Field(gt=0)]),
        response=TypeAdapter(int),
        name="lifecycle",
        implementation="test",
        timeout_seconds=10,
    )


def _worker_launcher(root: Path, startup: str) -> Path:
    (root / "sitecustomize.py").write_text(startup)
    launcher = root / "python-launcher"
    launcher.write_text(
        f"#!/bin/sh\nexport PYTHONPATH={shlex.quote(str(root))}\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    launcher.chmod(0o700)
    return launcher


@pytest.mark.process
@pytest.mark.parametrize("revision", ["unchanged", "same-length", "grown", "removed"])
@settings(max_examples=4, deadline=None)
@given(original=st.binary(min_size=1, max_size=64))
def test_worker_success_requires_the_staged_input_to_remain_identical(
    revision: str, original: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        path = root / "caller-input"
        path.write_bytes(original)
        digest, size = sha256_file(path)
        source = NativeSource(path, digest, size, "coverage", None, "input")
        edit = {
            "unchanged": "pass",
            "same-length": f"staged.write_bytes({bytes([original[0] ^ 1]) + original[1:]!r})",
            "grown": f"staged.write_bytes({original + bytes(1)!r})",
            "removed": "staged.unlink()",
        }[revision]
        (root / "lifecycle_worker.py").write_text(
            "import json, pathlib, sys\n"
            "request = pathlib.Path(sys.argv[2])\n"
            f"staged = request.parent / {WORKER_NATIVE_INPUT!r}\n"
            f"assert staged.read_bytes() == {original!r}\n"
            "staged.chmod(0o600)\n"
            f"{edit}\n"
            "response = json.loads(request.read_text())\n"
            "response['kind'] = 'success'\n"
            "pathlib.Path(sys.argv[4]).write_text(json.dumps(response))\n"
        )
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        if revision == "unchanged":
            with harness.run_staged_input_session(worker_definition(), 1, source) as (result, _):
                assert result == 1
        else:
            with (
                pytest.raises(DomainError) as failure,
                harness.run_staged_input_session(worker_definition(), 1, source),
            ):
                pytest.fail("a changed staged input was admitted")
            assert failure.value.code is ErrorCode.DECODE_FAILURE
        assert path.read_bytes() == original
        assert not list((root / "artifact-workers").iterdir())


@pytest.mark.process
@pytest.mark.parametrize(
    "duplicate",
    [
        None,
        ('"operation":', '"operation":"coverage.parse","operation":'),
        ('"max_rows":2', '"max_rows":1,"max_rows":2'),
        ('"max_rows":2', r'"max_rows":2,"max_\u0072ows":1'),
    ],
)
def test_pstats_worker_requires_unambiguous_request_members(
    tmp_path: Path, duplicate: tuple[str, str] | None
) -> None:
    native = tmp_path / "native-input"
    profiler = cProfile.Profile()
    profiler.runcall(sum, range(10))
    profiler.dump_stats(native)
    request = tmp_path / "request"
    response = tmp_path / "response"
    wire = WorkerRequestEnvelope(
        request_id="a" * 32,
        operation=PSTATS_WORKER.operation,
        implementation=PSTATS_WORKER.implementation,
        payload={
            "source": {
                "path": str(native),
                "sha256": sha256(native.read_bytes()).hexdigest(),
                "byte_length": native.stat().st_size,
            },
            "max_rows": 2,
        },
    ).model_dump_json()
    request.write_text(wire.replace(*duplicate, 1) if duplicate else wire)
    child = subprocess.run(
        [sys.executable, "-m", PSTATS_WORKER.module, "--request", request, "--response", response],
        check=False,
        timeout=10,
    )
    if duplicate is None:
        assert child.returncode == 0
        envelope = TYPED_WORKER_RESPONSE.validate_json(response.read_bytes())
        assert isinstance(envelope, WorkerSucceeded)
        profile = PSTATS_WORKER.response.validate_python(envelope.payload)
        assert 0 < len(profile.rows) <= 2
    else:
        assert child.returncode == 2
        assert not response.exists()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX interpreter launcher")
@pytest.mark.parametrize(
    ("preserved", "fault", "expected"),
    [
        (False, errno.EIO, "IO_FAILURE"),
        (False, errno.ENOENT, "MISSING_OR_CHANGED_INPUT"),
        (True, errno.EIO, "REPOSITORY_IO_FAILURE"),
        (True, errno.ENOENT, "REPOSITORY_CORRUPTION"),
        (True, None, "IO_FAILURE"),
    ],
)
@settings(max_examples=3, deadline=None)
@given(elements=st.integers(min_value=1, max_value=50))
def test_pstats_worker_failure_tracks_the_file_it_could_not_access(
    preserved: bool, fault: int | None, expected: str, elements: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        profile = root / "native.pstats"
        profiler = cProfile.Profile()
        profiler.runcall(sum, range(elements))
        profiler.dump_stats(profile)
        store = root / "store"
        source: EvidenceSource | PathSource = PathSource(path=str(profile))
        target = profile
        seed = AnalysisRuntime(evidence_directory=store)
        try:
            baseline = seed.analyze("rank_cpu_hotspots", [source], {})
            if preserved:
                evidence_id = seed.preserve_evidence(baseline["analysis_id"])["evidence_id"]
                source = EvidenceSource(kind="evidence", evidence_id=evidence_id)
                digest = sha256(profile.read_bytes()).hexdigest()
                target = store / "artifacts" / "sha256" / digest[:2] / digest / "payload"
        finally:
            seed.close()

        observed = root / "worker-fault"
        launcher = _worker_launcher(
            root,
            f"""import os
from pathlib import Path
from flameox.filesystem import BoundedFileSystem

fault = {fault!r}
marker = Path({str(observed)!r})
target = Path({str(target)!r})
open_beneath = BoundedFileSystem._open_beneath
sync = os.fsync

def open_input(parent, relative):
    if fault is not None and parent / relative == target and not marker.exists():
        marker.touch()
        raise OSError(fault, "fixture input error")
    return open_beneath(parent, relative)

def sync_reply(descriptor):
    if fault is None and not marker.exists():
        marker.touch()
        raise OSError({errno.EIO!r}, "fixture reply error")
    return sync(descriptor)

BoundedFileSystem._open_beneath = staticmethod(open_input)
os.fsync = sync_reply
""",
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "executable", str(launcher))
            runtime = AnalysisRuntime(evidence_directory=store)
            try:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("rank_cpu_hotspots", [source], {})
                assert observed.exists()
                assert failure.value.code == expected
                assert str(root) not in failure.value.message
                assert target.read_bytes() == profile.read_bytes()
                retry = runtime.analyze("rank_cpu_hotspots", [source], {})
                assert retry["blocks"] == baseline["blocks"]
            finally:
                runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Uses a POSIX interpreter launcher")
@settings(max_examples=3, deadline=None)
@given(version_delta=st.integers(1, 10))
def test_pstats_continuation_rejects_changed_worker_metadata(version_delta: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        profile = root / "native.pstats"
        profiler = cProfile.Profile()
        profiler.runcall(sum, range(10))
        profiler.dump_stats(profile)
        store = root / "store"
        operation = "rank_cpu_hotspots"
        limits = RequestLimits(max_rows=1)
        first_runtime = AnalysisRuntime(evidence_directory=store)
        try:
            first = first_runtime.analyze(
                operation, [PathSource(path=str(profile))], {}, limits=limits
            )
            assert first["continuation"]
            saved = first_runtime.preserve_evidence(first["analysis_id"])
        finally:
            first_runtime.close()
        sources = [EvidenceSource(kind="evidence", evidence_id=saved["evidence_id"])]
        profile.unlink()

        launcher = _worker_launcher(
            root,
            f"""import sys
from collections import namedtuple

Version = namedtuple("Version", "major minor micro releaselevel serial")
major, minor, micro, level, serial = sys.version_info
sys.version_info = Version(major, minor, micro + {version_delta!r}, level, serial)
""",
        )
        patch.setattr(sys, "executable", str(launcher))
        restarted = AnalysisRuntime(evidence_directory=store)
        try:
            with pytest.raises(RuntimeFailure) as failure:
                restarted.analyze(
                    operation, sources, {}, limits=limits, continuation=first["continuation"]
                )
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            fresh = restarted.analyze(operation, sources, {}, limits=limits)
            assert first["blocks"][-1]["rows"] == fresh["blocks"][-1]["rows"]
            assert (
                first["blocks"][0]["values"]["reader_python_version"]
                != (fresh["blocks"][0]["values"]["reader_python_version"])
            )
        finally:
            restarted.close()


@pytest.mark.process
@pytest.mark.parametrize(
    ("values", "storage"),
    [
        ((1,), "readable"),
        ((1, 2), "readable"),
        ((2, 1), "readable"),
        ((1,), "read-error"),
        ((), "missing"),
        ((), "directory"),
    ],
)
def test_harness_requires_one_result_for_a_worker_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: tuple[int, ...], storage: str
) -> None:
    members = ",".join(f'"payload":{value}' for value in values)
    (tmp_path / "lifecycle_worker.py").write_text(
        "import json, pathlib, sys\n"
        "response = json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "del response['payload']\n"
        "response['kind'] = 'success'\n"
        f"wire = json.dumps(response)[:-1] + ',' + {members!r} + '}}'\n"
        "target = pathlib.Path(sys.argv[4])\n"
        f"storage = {storage!r}\n"
        "if storage == 'directory':\n"
        "    target.mkdir()\n"
        "elif storage != 'missing':\n"
        "    target.write_text(wire)\n"
    )
    harness = IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    if storage == "read-error":
        load = harness._load_typed_response
        original_read = os.read

        def read_reply(
            exit_code: int | None,
            stderr: bytes,
            response_path: Path,
            *,
            definition: WorkerDefinition[int, int],
            request_id: str,
        ) -> int:
            identity = response_path.stat()

            def fail_reply_read(descriptor: int, count: int) -> bytes:
                if os.path.samestat(os.fstat(descriptor), identity):
                    raise OSError(errno.EIO, "controlled worker response read failure")
                return original_read(descriptor, count)

            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(os, "read", fail_reply_read)
                return load(
                    exit_code, stderr, response_path, definition=definition, request_id=request_id
                )

        monkeypatch.setattr(harness, "_load_typed_response", read_reply)

    if len(values) == 1 and storage == "readable":
        assert harness.run_typed_sync(worker_definition(), 1) == values[0]
    else:
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(worker_definition(), 1)
        expected = ErrorCode.IO_FAILURE if storage == "read-error" else ErrorCode.DECODE_FAILURE
        assert failure.value.code is expected
    assert not list((tmp_path / "artifact-workers").iterdir())


@pytest.mark.process
@pytest.mark.parametrize(
    "stage",
    [
        "directory",
        "request",
        "request-write",
        "request-open",
        "request-read",
        "reply-stage",
        "reply-commit",
        "reply-exists",
        "reply-parent",
        pytest.param(
            "reply-changed",
            marks=pytest.mark.skipif(os.name != "posix", reason="Moves an open staged file"),
        ),
    ],
)
@settings(max_examples=3, deadline=None)
@given(value=st.integers(1, 100), rejected=st.booleans())
@example(value=5, rejected=True)
def test_worker_protocol_reports_request_and_reply_io_failures(
    stage: str, value: int, rejected: bool
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        job_parent = root / "artifact-workers"
        job_parent.mkdir()
        occupied = job_parent / "occupied"
        pending, handled, prior_reply = (
            root / name for name in ("pending", "handled", "prior-reply")
        )
        (root / "lifecycle_worker.py").write_text(
            f"""import errno
import os
import sys
from pathlib import Path
from pydantic import TypeAdapter
from flameox.filesystem import BoundedFileSystem
from flameox.workers.protocol import (
    WorkerApplication, WorkerDefinition, WorkerFailureKind, WorkerOperationId, run_typed_worker,
)

stage = {stage!r}
pending = Path({str(pending)!r})
request = Path(sys.argv[sys.argv.index("--request") + 1])
if stage == "request-open":
    open_beneath = BoundedFileSystem._open_beneath

    def open_request(parent, relative):
        if parent / relative == request and pending.exists():
            pending.unlink()
            raise OSError(errno.EACCES, "fixture request open failed")
        return open_beneath(parent, relative)

    BoundedFileSystem._open_beneath = staticmethod(open_request)
elif stage == "request-read":
    identity = request.stat()
    read_descriptor = os.read

    def read_request(descriptor, count):
        if os.path.samestat(os.fstat(descriptor), identity) and pending.exists():
            pending.unlink()
            raise OSError(errno.EIO, "fixture request read failed")
        return read_descriptor(descriptor, count)

    os.read = read_request

def handle(value, job):
    Path({str(handled)!r}).touch()
    if pending.exists():
        pending.unlink()
        response = Path(sys.argv[sys.argv.index("--response") + 1])
        stage = {stage!r}
        if stage == 'reply-commit':
            response.mkdir()
        elif stage == 'reply-exists':
            response.write_bytes(b'earlier reply')
        elif stage in ('reply-stage', 'reply-changed'):
            original_sync = os.fsync
            def interrupt_sync(descriptor):
                if stage == 'reply-stage':
                    raise OSError(errno.ENOSPC, 'fixture reply stage is full')
                original_sync(descriptor)
                if not Path({str(prior_reply)!r}).exists():
                    current = os.fstat(descriptor)
                    temporary, = (path for path in job.rglob('*')
                                  if path.is_file() and os.path.samestat(path.stat(), current))
                    temporary.rename(Path({str(prior_reply)!r}))
                    temporary.write_bytes(b'changed worker reply')
            os.fsync = interrupt_sync
        if {rejected!r}:
            raise ValueError("fixture decoder failure")
    return value + 1

definition = WorkerDefinition(
    WorkerOperationId.PSTATS_PARSE, "lifecycle_worker", TypeAdapter(int), TypeAdapter(int),
    "lifecycle", "test",
)
status = run_typed_worker(WorkerApplication(
    definition, handle, WorkerFailureKind.INPUT_MALFORMED, "Fixture decode failure", (ValueError,),
))
response = Path(sys.argv[sys.argv.index("--response") + 1])
if {stage == "reply-exists"!r} and response.is_file() and Path({str(handled)!r}).exists():
    Path({str(prior_reply)!r}).write_bytes(response.read_bytes())
if {stage == "reply-parent"!r} and not response.parent.exists():
    Path({str(prior_reply)!r}).touch()
raise SystemExit(status)
"""
        )
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        prepare = harness._prepare_request

        def block_request(
            definition: WorkerDefinition[int, int], request: int, job_root: Path
        ) -> tuple[Path, Path, str]:
            (job_root / "request.json").mkdir()
            return prepare(definition, request, job_root)

        def obstruct_publication(
            definition: WorkerDefinition[int, int], request: int, job_root: Path
        ) -> tuple[Path, Path, str]:
            if stage == "request":
                (job_root / "request.json").mkdir()
            request_path, response_path, request_id = prepare(definition, request, job_root)
            return request_path, job_root / "missing" / response_path.name, request_id

        with pytest.MonkeyPatch.context() as fault:
            if stage == "directory":
                occupied.mkdir()
                (occupied / "marker").touch()
                fault.setattr(harness, "_job_root", lambda _name: occupied)
            elif stage == "request-write":
                fault.setattr(harness, "_prepare_request", block_request)
            elif stage in {"request", "reply-parent"}:
                fault.setattr(harness, "_prepare_request", obstruct_publication)
            else:
                pending.touch()

            with pytest.raises(DomainError) as failure:
                harness.run_typed_sync(worker_definition(), value)
            assert failure.value.code is ErrorCode.IO_FAILURE
            assert handled.exists() == stage.startswith("reply-")
            assert not pending.exists()
            if stage == "reply-exists":
                assert prior_reply.read_bytes() == b"earlier reply"
            if stage in {"reply-changed", "reply-parent"}:
                assert prior_reply.is_file()

        remaining = [occupied] if stage == "directory" else []
        assert list(job_parent.iterdir()) == remaining
        if stage == "directory":
            assert (occupied / "marker").is_file()
        assert harness.run_typed_sync(worker_definition(), value) == value + 1
        assert list(job_parent.iterdir()) == remaining


@pytest.mark.parametrize("length", [1, 16_384])
@pytest.mark.parametrize("size_delta", [-1, 0, 1, 100_000])
def test_worker_file_verification_rejects_size_changes_after_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, length: int, size_delta: int
) -> None:
    path = tmp_path / "projection.jsonl"
    path.write_bytes(b"x" * length)
    changed_payload = b"x" * (length + size_delta)
    # A digest for the actual bytes cannot authorize a different byte count.
    receipt = WorkerOutputFile(
        role="projection",
        relative_path=path.name,
        byte_length=length,
        media_type="application/jsonl",
        sha256="sha256:" + hashlib.sha256(changed_payload).hexdigest(),
    )
    native_read = os.read
    bytes_read: list[int] = []

    def mutate_during_read(descriptor: int, count: int) -> bytes:
        if not bytes_read and size_delta:
            path.write_bytes(changed_payload)
        chunk = native_read(descriptor, count)
        bytes_read.append(len(chunk))
        return chunk

    monkeypatch.setattr("flameox.workers.harness.os.read", mutate_during_read)
    harness = IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    if size_delta:
        with (
            pytest.raises(DomainError) as failure,
            harness.open_verified_outputs(tmp_path, (receipt,), max_bytes=length),
        ):
            pytest.fail("changed worker output reached the consumer")
        assert failure.value.code is ErrorCode.MISSING_OR_CHANGED_INPUT
    else:
        with harness.open_verified_outputs(tmp_path, (receipt,), max_bytes=length) as files:
            assert files[receipt.role].read() == changed_payload
    assert sum(bytes_read) <= length + 1


@pytest.mark.parametrize("fits", [True, False])
@settings(max_examples=10, deadline=None)
@given(left=st.binary(min_size=1, max_size=128), right=st.binary(min_size=1, max_size=128))
def test_verified_worker_outputs_are_bounded_and_keep_the_admitted_bytes(
    fits: bool, left: bytes, right: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        originals = {"left": left, "right": right}
        receipts = []
        for role, payload in originals.items():
            (root / role).write_bytes(payload)
            receipts.append(
                WorkerOutputFile(
                    role=role,
                    relative_path=role,
                    media_type="application/octet-stream",
                    byte_length=len(payload),
                    sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
                )
            )
        total = len(left) + len(right)
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        if fits:
            with harness.open_verified_outputs(root, receipts, max_bytes=total) as files:
                for role, payload in originals.items():
                    (root / role).write_bytes(payload + b"later write")
                    assert files[role].read() == payload
            assert all(file.closed for file in files.values())
        else:
            with (
                pytest.raises(DomainError) as failure,
                harness.open_verified_outputs(root, receipts, max_bytes=total - 1),
            ):
                pytest.fail("over-budget worker outputs reached the consumer")
            assert failure.value.code is ErrorCode.LIMIT_EXCEEDED


@pytest.mark.parametrize("stage", ["open", "read"])
@settings(max_examples=5)
@given(payload=st.binary(min_size=1, max_size=128))
def test_worker_output_storage_failure_never_reaches_consumer(stage: str, payload: bytes) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "derived"
        artifact.write_bytes(payload)
        receipt = WorkerOutputFile(
            role="result",
            relative_path=artifact.name,
            media_type="application/octet-stream",
            byte_length=len(payload),
            sha256="sha256:" + hashlib.sha256(payload).hexdigest(),
        )
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        original_open, original_read = os.open, os.read
        identity = artifact.stat()

        def open_file(
            target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            if Path(os.fsdecode(target)).name == artifact.name:
                raise PermissionError(errno.EACCES, "test output open failure")
            return original_open(target, flags, mode, dir_fd=dir_fd)

        def read_file(descriptor: int, count: int) -> bytes:
            if os.path.samestat(os.fstat(descriptor), identity):
                raise OSError(errno.EIO, "test output read failure")
            return original_read(descriptor, count)

        with pytest.MonkeyPatch.context() as patch:
            if stage == "open":
                patch.setattr(os, "open", open_file)
            else:
                patch.setattr(os, "read", read_file)
            with (
                pytest.raises(DomainError) as failure,
                harness.open_verified_outputs(root, [receipt], max_bytes=len(payload)),
            ):
                pytest.fail("unreadable worker output reached the consumer")
            assert failure.value.code is ErrorCode.IO_FAILURE

        with harness.open_verified_outputs(root, [receipt], max_bytes=len(payload)) as files:
            assert files[receipt.role].read() == payload


@pytest.mark.process
@pytest.mark.serial
@pytest.mark.parametrize("cancelled", [False, True])
def test_worker_session_settles_child_before_releasing_staging(
    tmp_path: Path, cancelled: bool
) -> None:
    pid_path = tmp_path / "child.pid"
    (tmp_path / "lifecycle_worker.py").write_text(
        "import json, os, pathlib, sys, time\n"
        "pathlib.Path('child.pid').write_text(str(os.getpid()))\n"
        "request = json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "if request['payload'] == 1: time.sleep(30)\n"
        "request['kind'] = 'success'\n"
        "pathlib.Path(sys.argv[4]).write_text(json.dumps(request))\n"
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "evidence")
    harness = IsolatedWorkerHarness(
        WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path), broker=runtime.broker
    )
    receipts: list[ProcessCancelledError] = []

    def consume() -> None:
        try:
            with harness.run_typed_sync_session(worker_definition(), 1 if cancelled else 2) as (
                result,
                root,
            ):
                assert result == 2
                assert root.is_dir()
                raise RuntimeError("consumer failed")
        except ProcessCancelledError as error:
            receipts.append(error)
            raise

    async def exercise() -> None:
        try:
            with anyio.fail_after(10), anyio.CancelScope() as scope:

                async def cancel_started_child() -> None:
                    await wait_for_pid_file(pid_path)
                    scope.cancel()

                if cancelled:
                    async with anyio.create_task_group() as group:
                        group.start_soon(cancel_started_child)
                        await runtime.run_in_request(consume)
                else:
                    with pytest.raises(RuntimeError, match="consumer failed"):
                        await runtime.run_in_request(consume)
            if cancelled:
                assert len(receipts) == 1
                assert receipts[0].process.cleanup_complete
            pid = int(pid_path.read_text())
            assert not process_is_alive(pid)
            assert not list((tmp_path / "artifact-workers").iterdir())
        finally:
            if (
                pid_path.exists()
                and (value := pid_path.read_text().strip())
                and process_is_alive(int(value))
            ):
                os.kill(int(value), signal.SIGKILL)
            runtime.close()

    anyio.run(exercise)


@pytest.mark.parametrize("excess", [-1, 0, 1])
@pytest.mark.parametrize("operation_matches", [True, False], ids=["same-op", "other-op"])
@pytest.mark.parametrize("implementation_matches", [True, False], ids=["same-impl", "other-impl"])
def test_worker_handles_only_addressed_requests_within_byte_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    excess: int,
    operation_matches: bool,
    implementation_matches: bool,
) -> None:
    definition = worker_definition()
    envelope = WorkerRequestEnvelope(
        request_id=uuid4().hex,
        operation=definition.operation if operation_matches else WorkerOperationId.COVERAGE_PARSE,
        implementation=definition.implementation if implementation_matches else "other",
        payload=1,
    )
    request = tmp_path / "request"
    response = tmp_path / "response"
    request.write_bytes(envelope.model_dump_json().encode().ljust(4 * 1024 * 1024 + excess))
    monkeypatch.setattr(
        sys, "argv", ["worker", "--request", str(request), "--response", str(response)]
    )
    handled: list[int] = []

    def handle(value: int, _: Path) -> int:
        handled.append(value)
        return value + 1

    application = WorkerApplication(
        definition=definition,
        handler=handle,
        invalid_failure=WorkerFailureKind.INVALID_REQUEST,
        invalid_message="Invalid integer",
        caught=(),
    )
    code = run_typed_worker(application)
    if excess > 0 or not operation_matches or not implementation_matches:
        assert code == 2 and not response.exists()
        assert handled == []
    else:
        assert code == 0
        assert handled == [1]
        result = TYPED_WORKER_RESPONSE.validate_json(response.read_bytes())
        assert result == WorkerSucceeded(
            request_id=envelope.request_id,
            operation=envelope.operation,
            implementation=envelope.implementation,
            payload=2,
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, WorkerFailureKind.INVALID_REQUEST),
        (1, WorkerFailureKind.INPUT_MALFORMED),
        (2, WorkerFailureKind.OUTPUT_INVALID),
    ],
)
def test_worker_failure_identifies_the_rejected_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: int, expected: WorkerFailureKind
) -> None:
    definition = worker_definition()
    request, response = tmp_path / "request", tmp_path / "response"
    envelope = WorkerRequestEnvelope(
        request_id="b" * 32,
        operation=definition.operation,
        implementation=definition.implementation,
        payload=value,
    )
    request.write_text(envelope.model_dump_json())
    monkeypatch.setattr(
        sys, "argv", ["worker", "--request", str(request), "--response", str(response)]
    )

    def handle(number: int, _: Path) -> int:
        if number == 1:
            raise ValueError("unreadable native artifact")
        return cast(int, "invalid worker output")

    code = run_typed_worker(
        WorkerApplication(
            definition,
            handle,
            WorkerFailureKind.INPUT_MALFORMED,
            "Malformed native artifact",
            (ValueError,),
        )
    )
    assert code == 1
    result = TYPED_WORKER_RESPONSE.validate_json(response.read_bytes())
    assert isinstance(result, WorkerFailed)
    assert result.request_id == envelope.request_id
    assert result.failure.kind == expected


def _numeric_worker_definition() -> WorkerDefinition[int, dict[str, list[float]]]:
    return WorkerDefinition(
        operation=WorkerOperationId.PSTATS_PARSE,
        module="lifecycle_worker",
        request=TypeAdapter(int),
        response=TypeAdapter(dict[str, list[float]]),
        name="lifecycle",
        implementation="test",
    )


@pytest.mark.process
@pytest.mark.parametrize("token", ["-2.5", "NaN", "Infinity", "-Infinity", "1e9999"])
def test_harness_requires_finite_numbers_in_nested_worker_results(
    tmp_path: Path, token: str
) -> None:
    (tmp_path / "lifecycle_worker.py").write_text(
        "import json, pathlib, sys\n"
        "response = json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "del response['payload']\n"
        "response['kind'] = 'success'\n"
        f"payload = {(',"payload":{"series":[' + token + ']}}')!r}\n"
        "pathlib.Path(sys.argv[4]).write_text(json.dumps(response)[:-1] + payload)\n"
    )
    harness = IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    if token == "-2.5":
        assert harness.run_typed_sync(_numeric_worker_definition(), 1) == {"series": [-2.5]}
    else:
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(_numeric_worker_definition(), 1)
        assert failure.value.code is ErrorCode.DECODE_FAILURE


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_worker_cannot_serialize_nonfinite_handler_results_as_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    definition = _numeric_worker_definition()
    request, response = tmp_path / "request", tmp_path / "response"
    envelope = WorkerRequestEnvelope(
        request_id="b" * 32,
        operation=definition.operation,
        implementation=definition.implementation,
        payload=1,
    )
    request.write_text(envelope.model_dump_json())
    monkeypatch.setattr(
        sys, "argv", ["worker", "--request", str(request), "--response", str(response)]
    )
    application = WorkerApplication(
        definition=definition,
        handler=lambda _value, _root: {"series": [value]},
        invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
        invalid_message="Invalid test input",
        caught=(),
    )
    assert run_typed_worker(application) == 1
    emitted = TYPED_WORKER_RESPONSE.validate_json(response.read_bytes())
    assert isinstance(emitted, WorkerFailed)
    assert emitted.failure.kind is WorkerFailureKind.OUTPUT_INVALID
