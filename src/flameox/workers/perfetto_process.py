"""Keep the POSIX Trace Processor inside the broker's process group."""

from __future__ import annotations

import os
import select
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO

import psutil

from flameox.runtime_errors import DomainError, ErrorCode

_LOOPBACK = "127.0.0.1"
_STDERR_LIMIT = 2_000


def _listening_port(process: psutil.Process) -> int | None:
    ports = set()
    # The installed entry point may be a wrapper that starts the native binary.
    for member in (process, *process.children(recursive=True)):
        with suppress(psutil.NoSuchProcess):
            for connection in member.net_connections(kind="tcp4"):
                if connection.status == psutil.CONN_LISTEN and connection.laddr:
                    host, port = connection.laddr
                    if host == _LOOPBACK:
                        ports.add(port)
    if len(ports) > 1:
        raise DomainError(
            ErrorCode.DECODE_FAILURE, "Trace Processor opened multiple loopback listeners."
        )
    return next(iter(ports), None)


def _bounded_extend(buffer: bytearray, chunk: bytes) -> None:
    buffer.extend(chunk)
    if len(buffer) > _STDERR_LIMIT:
        del buffer[:-_STDERR_LIMIT]


def _drain_stderr(stream: IO[bytes] | None, buffer: bytearray) -> None:
    if stream is None:
        return
    while True:
        ready, _, _ = select.select([stream], [], [], 0)
        if not ready:
            return
        chunk = stream.read(4096)
        if not chunk:
            return
        _bounded_extend(buffer, chunk)


def _startup_failure(
    message: str, stderr: bytearray, cause: BaseException | None = None
) -> DomainError:
    error = DomainError(ErrorCode.DECODE_FAILURE, message)
    log = stderr.decode(errors="replace")
    if log:
        captured = RuntimeError(log)
        captured.__cause__ = cause
        error.__cause__ = captured
    elif cause is not None:
        error.__cause__ = cause
    return error


def _await_endpoint(processor: subprocess.Popen[bytes], stderr: bytearray) -> str:
    deadline = time.monotonic() + 30
    try:
        process = psutil.Process(processor.pid)
        while processor.poll() is None and time.monotonic() < deadline:
            _drain_stderr(processor.stderr, stderr)
            port = _listening_port(process)
            if port is not None and processor.poll() is None:
                return f"{_LOOPBACK}:{port}"
            time.sleep(0.05)
    except psutil.NoSuchProcess:
        pass
    except psutil.AccessDenied as error:
        _drain_stderr(processor.stderr, stderr)
        raise _startup_failure(
            "Trace Processor's loopback endpoint could not be verified.", stderr, error
        ) from None
    _drain_stderr(processor.stderr, stderr)
    raise _startup_failure("Trace Processor did not open its loopback endpoint.", stderr)


@contextmanager
def trace_processor_endpoint(executable: Path) -> Iterator[str]:
    # Let the OS allocate the port. A bind-and-release reservation could connect
    # us to an unrelated process that won the race to claim the released port.
    stderr = bytearray()
    with subprocess.Popen(
        (
            str(executable),
            "-D",
            "--http-ip-address",
            _LOOPBACK,
            "--http-port",
            "0",
            "--no-ftrace-raw",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as processor:
        if processor.stderr is not None:
            os.set_blocking(processor.stderr.fileno(), False)
        try:
            yield _await_endpoint(processor, stderr)
        finally:
            if processor.poll() is None:
                processor.kill()
