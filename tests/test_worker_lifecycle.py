from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from typing import Annotated

import anyio
import psutil
import pytest
from pydantic import Field, TypeAdapter

from flameox.execution import ProcessCancelledError
from flameox.runtime import AnalysisRuntime
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.protocol import (
    TYPED_WORKER_RESPONSE,
    WorkerApplication,
    WorkerDefinition,
    WorkerFailureKind,
    WorkerOperationId,
    WorkerRequestEnvelope,
    WorkerSucceeded,
    run_typed_worker,
)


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
                    while not pid_path.exists():
                        await anyio.sleep(0.01)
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
            assert (
                not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            )
            assert not list((tmp_path / "artifact-workers").iterdir())
        finally:
            if pid_path.exists() and psutil.pid_exists(int(pid_path.read_text())):
                os.kill(int(pid_path.read_text()), signal.SIGKILL)
            runtime.close()

    anyio.run(exercise)


@pytest.mark.parametrize("excess", [-1, 0, 1])
def test_worker_accepts_request_up_to_byte_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, excess: int
) -> None:
    definition = worker_definition()
    envelope = WorkerRequestEnvelope(
        request_id="a" * 32,
        operation=definition.operation,
        implementation=definition.implementation,
        payload=1,
    )
    request = tmp_path / "request"
    response = tmp_path / "response"
    request.write_bytes(envelope.model_dump_json().encode().ljust(4 * 1024 * 1024 + excess))
    monkeypatch.setattr(
        sys, "argv", ["worker", "--request", str(request), "--response", str(response)]
    )
    application = WorkerApplication(
        definition=definition,
        handler=lambda value, _: value,
        invalid_failure=WorkerFailureKind.INVALID_REQUEST,
        invalid_message="Invalid integer",
        caught=(),
    )
    code = run_typed_worker(application)
    if excess > 0:
        assert code == 2 and not response.exists()
    else:
        assert code == 0
        result = TYPED_WORKER_RESPONSE.validate_json(response.read_bytes())
        assert isinstance(result, WorkerSucceeded) and result.payload == 1


@pytest.mark.process
@pytest.mark.parametrize("contents", [b"original", b"modified", b"longer-than-original"])
def test_worker_success_requires_the_staged_input_to_remain_identical(
    tmp_path: Path,
    contents: bytes,
) -> None:
    from flameox.runtime_errors import DomainError, ErrorCode
    from flameox.source_files import NativeSource, sha256_file
    from flameox.workers.protocol import WORKER_NATIVE_INPUT

    path = tmp_path / "caller-data"
    path.write_bytes(b"original")
    digest, size = sha256_file(path)
    source = NativeSource(path, digest, size, "coverage", None, "input")
    (tmp_path / "lifecycle_worker.py").write_text(
        "import json, pathlib, sys\n"
        "request = pathlib.Path(sys.argv[2])\n"
        f"staged = request.parent / {WORKER_NATIVE_INPUT!r}\n"
        "staged.chmod(0o600)\n"
        f"staged.write_bytes({contents!r})\n"
        "response = json.loads(request.read_text())\n"
        "response['kind'] = 'success'\n"
        "pathlib.Path(sys.argv[4]).write_text(json.dumps(response))\n"
    )
    harness = IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    if contents == b"original":
        assert harness.run_typed_sync(worker_definition(), 1, native_input=source) == 1
    else:
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(worker_definition(), 1, native_input=source)
        assert failure.value.code is ErrorCode.DECODE_FAILURE
    assert path.read_bytes() == b"original"
    assert not list((tmp_path / "artifact-workers").iterdir())
