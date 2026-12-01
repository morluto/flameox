"""Collect subprocess console output under a shared byte budget or per-stream diagnostic limit."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Literal

import anyio

_SINK_PREVIEW_BYTES = 64 * 1024
type StreamName = Literal["stdout", "stderr"]


@dataclass(frozen=True, slots=True)
class DiagnosticOutput:
    """Bounded in-memory console diagnostic accounting, without output content."""

    stdout_observed_bytes: int
    stderr_observed_bytes: int
    stdout_retained_bytes: int
    stderr_retained_bytes: int
    stdout_omitted_bytes: int
    stderr_omitted_bytes: int
    stdout_complete: bool
    stderr_complete: bool

    def as_details(self) -> dict[str, object]:
        return {
            "stdout_observed_bytes": self.stdout_observed_bytes,
            "stderr_observed_bytes": self.stderr_observed_bytes,
            "stdout_retained_bytes": self.stdout_retained_bytes,
            "stderr_retained_bytes": self.stderr_retained_bytes,
            "stdout_omitted_bytes": self.stdout_omitted_bytes,
            "stderr_omitted_bytes": self.stderr_omitted_bytes,
            "stdout_complete": self.stdout_complete,
            "stderr_complete": self.stderr_complete,
        }


@dataclass(frozen=True, slots=True)
class OutputSink:
    """Exact stream prefixes on disk plus the smaller in-memory response previews."""

    directory: Path
    stdout_path: Path
    stderr_path: Path
    stdout_bytes: int
    stderr_bytes: int
    stdout_preview_bytes: int
    stderr_preview_bytes: int
    io_error: bool
    stdout_complete: bool
    stderr_complete: bool

    @property
    def complete(self) -> bool:
        return self.stdout_complete and self.stderr_complete

    def as_details(self) -> dict[str, object]:
        return {
            "stdout_bytes": self.stdout_bytes,
            "stderr_bytes": self.stderr_bytes,
            "stdout_preview_bytes": self.stdout_preview_bytes,
            "stderr_preview_bytes": self.stderr_preview_bytes,
            "stdout_complete": self.stdout_complete,
            "stderr_complete": self.stderr_complete,
            "complete": self.complete,
            "io_error": self.io_error,
        }


class OutputLimitExceeded(Exception):
    pass


class OutputSinkFailure(Exception):
    pass


@dataclass(slots=True)
class OutputBudget:
    limit: int
    observed_bytes: int = field(default=0, init=False)

    def take(self, requested: int) -> int:
        retained = min(requested, max(0, self.limit - self.observed_bytes))
        self.observed_bytes += requested
        return retained


class DiagnosticStreams:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.observed = {"stdout": 0, "stderr": 0}
        self.complete = {"stdout": False, "stderr": False}

    def record(self, stream: StreamName, size: int) -> int:
        previous = self.observed[stream]
        self.observed[stream] += size
        return min(size, max(0, self.limit - previous))

    def finish(self, stream: StreamName, complete: bool) -> None:
        self.complete[stream] = self.complete[stream] or complete

    def mark_incomplete(self) -> None:
        for stream in self.complete:
            self.complete[stream] = False

    def snapshot(self) -> DiagnosticOutput:
        stdout, stderr = self.observed["stdout"], self.observed["stderr"]
        retained_stdout, retained_stderr = min(self.limit, stdout), min(self.limit, stderr)
        return DiagnosticOutput(
            stdout_observed_bytes=stdout,
            stderr_observed_bytes=stderr,
            stdout_retained_bytes=retained_stdout,
            stderr_retained_bytes=retained_stderr,
            stdout_omitted_bytes=stdout - retained_stdout,
            stderr_omitted_bytes=stderr - retained_stderr,
            stdout_complete=self.complete["stdout"],
            stderr_complete=self.complete["stderr"],
        )


class AsyncOutputSink:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink():
            raise OSError("output sink directory cannot be a symlink")
        self.stdout_path = directory / "stdout"
        self.stderr_path = directory / "stderr"
        self._streams: dict[str, IO[bytes]] = {}
        destinations = (("stdout", self.stdout_path), ("stderr", self.stderr_path))
        published: dict[Path, os.stat_result] = {}
        flags = (
            os.O_WRONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            with TemporaryDirectory(prefix=".console-", dir=directory) as temporary:
                stage = Path(temporary)
                identities: dict[Path, os.stat_result] = {}
                for name, path in destinations:
                    descriptor = os.open(stage / name, flags | os.O_CREAT | os.O_EXCL, 0o600)
                    try:
                        identities[path] = os.fstat(descriptor)
                    finally:
                        os.close(descriptor)

                for name, path in destinations:
                    if os.name == "nt":
                        (stage / name).rename(path)
                    else:
                        os.link(stage / name, path)
                    published[path] = identities[path]

                for name, path in destinations:
                    descriptor = os.open(path, flags)
                    try:
                        if not os.path.samestat(os.fstat(descriptor), published[path]):
                            raise OSError(f"Console stream {name} changed during acquisition")
                        self._streams[name] = os.fdopen(descriptor, "wb", buffering=0)
                    except BaseException:
                        with suppress(OSError):
                            os.close(descriptor)
                        raise
            if any(
                not os.path.samestat(path.lstat(), identity) for path, identity in published.items()
            ):
                raise OSError("A console stream changed during acquisition")
        except BaseException:
            for stream in self._streams.values():
                with suppress(OSError):
                    stream.close()
            for path, identity in reversed(published.items()):
                with suppress(OSError):
                    if os.path.samestat(path.lstat(), identity):
                        path.unlink()
            raise
        self._bytes = {"stdout": 0, "stderr": 0}
        self._preview_bytes = {"stdout": 0, "stderr": 0}
        self._complete = {"stdout": False, "stderr": False}
        self._io_error = False

    def write(self, stream: StreamName, content: bytes) -> None:
        remaining = memoryview(content)
        while remaining:
            written = self._streams[stream].write(remaining)
            if written is None or written <= 0:
                raise OSError("Output sink write made no progress")
            self._bytes[stream] += written
            remaining = remaining[written:]

    @staticmethod
    async def _run_owned_io[T](operation: Callable[[], T]) -> T:
        # A raw asyncio cancellation must join the thread, not merely abandon
        # its future. The child task's AnyIO thread wait is joined by the group.
        result: Future[T] = Future()

        async def execute() -> None:
            try:
                result.set_result(await anyio.to_thread.run_sync(operation))
            except BaseException as error:
                result.set_exception(error)

        async with anyio.create_task_group() as group:
            group.start_soon(execute)
        return result.result()

    async def write_async(self, stream: StreamName, content: bytes) -> None:
        try:
            await self._run_owned_io(lambda: self.write(stream, content))
        except OSError as exc:
            self._io_error = True
            raise OutputSinkFailure from exc

    def finish(self, stream: StreamName, complete: bool, preview_bytes: int) -> None:
        self._complete[stream] = complete
        self._preview_bytes[stream] = preview_bytes

    def mark_incomplete(self) -> None:
        for stream in self._complete:
            self._complete[stream] = False

    def _close(self) -> OutputSink:
        for stream in self._streams.values():
            try:
                stream.close()
            except OSError:
                self._io_error = True
        return OutputSink(
            directory=self.directory,
            stdout_path=self.stdout_path,
            stderr_path=self.stderr_path,
            stdout_bytes=self._bytes["stdout"],
            stderr_bytes=self._bytes["stderr"],
            stdout_preview_bytes=self._preview_bytes["stdout"],
            stderr_preview_bytes=self._preview_bytes["stderr"],
            io_error=self._io_error,
            stdout_complete=self._complete["stdout"] and not self._io_error,
            stderr_complete=self._complete["stderr"] and not self._io_error,
        )

    async def close(self) -> OutputSink:
        with anyio.CancelScope(shield=True):
            result = await self._run_owned_io(self._close)
        return result


type ConsoleRetention = AsyncOutputSink | DiagnosticStreams | None
type ConsoleReceipt = OutputSink | DiagnosticOutput | None


async def finish_console(retention: ConsoleRetention) -> ConsoleReceipt:
    if isinstance(retention, AsyncOutputSink):
        return await retention.close()
    if isinstance(retention, DiagnosticStreams):
        return retention.snapshot()
    return None


async def read_bounded(
    reader: asyncio.StreamReader,
    budget: OutputBudget,
    *,
    output: bytearray,
    stream_name: StreamName,
    retention: ConsoleRetention,
) -> bytes:
    complete = False
    try:
        while chunk := await reader.read(64 * 1024):
            if isinstance(retention, DiagnosticStreams):
                retained = retention.record(stream_name, len(chunk))
                output.extend(chunk[:retained])
                continue
            retained = budget.take(len(chunk))
            preview = retained
            if isinstance(retention, AsyncOutputSink):
                await retention.write_async(stream_name, chunk[:retained])
                preview = min(retained, max(0, _SINK_PREVIEW_BYTES - len(output)))
            output.extend(chunk[:preview])
            if retained < len(chunk):
                raise OutputLimitExceeded
        complete = True
    finally:
        if isinstance(retention, DiagnosticStreams):
            retention.finish(stream_name, complete)
        elif isinstance(retention, AsyncOutputSink):
            retention.finish(stream_name, complete, len(output))
    return bytes(output)
