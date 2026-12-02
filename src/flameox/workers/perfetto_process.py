"""Keep the POSIX Trace Processor inside the broker's process group."""

from __future__ import annotations

import subprocess
import threading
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


class _BoundedStderr:
    """Keep a bounded tail of decoder stderr without blocking the child."""

    def __init__(self, stream: IO[bytes] | None, limit: int = _STDERR_LIMIT) -> None:
        self._limit = limit
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        if stream is not None:
            self._thread = threading.Thread(
                target=self._consume,
                args=(stream,),
                name="trace-processor-stderr",
                daemon=True,
            )
            self._thread.start()

    def _consume(self, stream: IO[bytes]) -> None:
        try:
            while chunk := stream.read(4096):
                with self._lock:
                    self._buffer.extend(chunk)
                    if len(self._buffer) > self._limit:
                        del self._buffer[: -self._limit]
        except OSError:
            return

    def snapshot(self) -> bytearray:
        with self._lock:
            return bytearray(self._buffer)

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=1)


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


def _await_endpoint(processor: subprocess.Popen[bytes], stderr: _BoundedStderr) -> str:
    deadline = time.monotonic() + 30
    try:
        process = psutil.Process(processor.pid)
        while processor.poll() is None and time.monotonic() < deadline:
            port = _listening_port(process)
            if port is not None and processor.poll() is None:
                return f"{_LOOPBACK}:{port}"
            time.sleep(0.05)
    except psutil.NoSuchProcess:
        pass
    except psutil.AccessDenied as error:
        raise _startup_failure(
            "Trace Processor's loopback endpoint could not be verified.",
            stderr.snapshot(),
            error,
        ) from None
    raise _startup_failure("Trace Processor did not open its loopback endpoint.", stderr.snapshot())


def _terminate_process_tree(processor: subprocess.Popen[bytes]) -> None:
    try:
        process = psutil.Process(processor.pid)
    except psutil.NoSuchProcess:
        return
    members = [process]
    with suppress(psutil.Error):
        members.extend(process.children(recursive=True))
    for member in reversed(members):
        with suppress(psutil.Error):
            member.kill()
    if processor.poll() is None:
        with suppress(ProcessLookupError):
            processor.kill()


@contextmanager
def trace_processor_endpoint(executable: Path) -> Iterator[str]:
    # Let the OS allocate the port. A bind-and-release reservation could connect
    # us to an unrelated process that won the race to claim the released port.
    try:
        processor = subprocess.Popen(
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
        )
    except OSError as error:
        raise DomainError(
            ErrorCode.EXECUTION_FAILURE, "The operating system could not start Trace Processor."
        ) from error
    with processor:
        stderr = _BoundedStderr(processor.stderr)
        try:
            yield _await_endpoint(processor, stderr)
        finally:
            _terminate_process_tree(processor)
            with suppress(subprocess.TimeoutExpired):
                processor.wait(timeout=2)
            stderr.close()
