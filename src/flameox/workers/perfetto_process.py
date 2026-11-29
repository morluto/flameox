"""Keep the POSIX Trace Processor inside the broker's process group."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil

from flameox.runtime_errors import DomainError, ErrorCode

_LOOPBACK = "127.0.0.1"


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


def _await_endpoint(processor: subprocess.Popen[bytes]) -> str:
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
        raise DomainError(
            ErrorCode.DECODE_FAILURE, "Trace Processor's loopback endpoint could not be verified."
        ) from error
    raise DomainError(
        ErrorCode.DECODE_FAILURE, "Trace Processor did not open its loopback endpoint."
    )


@contextmanager
def trace_processor_endpoint(executable: Path) -> Iterator[str]:
    # Let the OS allocate the port. A bind-and-release reservation could connect
    # us to an unrelated process that won the race to claim the released port.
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
        stderr=subprocess.DEVNULL,
    ) as processor:
        try:
            yield _await_endpoint(processor)
        finally:
            if processor.poll() is None:
                processor.kill()
