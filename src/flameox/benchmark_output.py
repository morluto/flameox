from __future__ import annotations

import errno
import os
import stat
import sys
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from flameox.atomic import PublicationDirectory, atomic_write_json
from flameox.benchmark_samples import (
    BENCHMARK_SAMPLES_FILENAME,
    BenchmarkSamplesV1,
    BenchmarkSeries,
)

_BENCHMARK_FORK_GUARD = threading.Lock()
_BENCHMARK_DESCRIPTORS: set[int] = set()
_MANAGED_LOCK_NAME = f".{BENCHMARK_SAMPLES_FILENAME}.lock"


def _close_inherited_descriptors() -> None:
    try:
        # A child's copy of a flock descriptor can outlive the parent's lock.
        for descriptor in _BENCHMARK_DESCRIPTORS:
            with suppress(OSError):
                os.close(descriptor)
        _BENCHMARK_DESCRIPTORS.clear()
    finally:
        _BENCHMARK_FORK_GUARD.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_BENCHMARK_FORK_GUARD.acquire,
        after_in_parent=_BENCHMARK_FORK_GUARD.release,
        after_in_child=_close_inherited_descriptors,
    )


@contextmanager
def _benchmark_descriptor(
    path: str | Path, flags: int, *, directory_fd: int | None = None
) -> Iterator[int]:
    owner = os.getpid()
    with _BENCHMARK_FORK_GUARD:
        descriptor = os.open(path, flags, 0o600, dir_fd=directory_fd)
        _BENCHMARK_DESCRIPTORS.add(descriptor)
    try:
        yield descriptor
    finally:
        # The child hook has already closed this descriptor in a forked child.
        if os.getpid() == owner:
            with _BENCHMARK_FORK_GUARD:
                try:
                    os.close(descriptor)
                finally:
                    _BENCHMARK_DESCRIPTORS.remove(descriptor)


def _benchmark_fingerprint(
    metadata: os.stat_result | None,
) -> tuple[int, int, int, int, int] | None:
    if metadata is None:
        return None
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


@dataclass(frozen=True, slots=True)
class _BenchmarkLockFile:
    name: str | Path
    identity: os.stat_result


@dataclass(frozen=True, slots=True)
class _BenchmarkOutput:
    directory: PublicationDirectory
    name: str | Path
    process_id: int
    lock_file: _BenchmarkLockFile | None

    def require_current(self) -> None:
        if os.getpid() != self.process_id:
            raise OSError(errno.EBADF, "Benchmark publication cannot use an inherited lock")
        self.directory.require_current()
        if self.lock_file is not None:
            lock = os.stat(
                self.lock_file.name, dir_fd=self.directory.descriptor, follow_symlinks=False
            )
            if not os.path.samestat(lock, self.lock_file.identity):
                raise OSError(errno.EBUSY, "The benchmark publication lock changed")

    def existing_file(self) -> os.stat_result | None:
        try:
            return os.stat(self.name, dir_fd=self.directory.descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def require_unchanged(self, expected: os.stat_result | None) -> None:
        self.require_current()
        if _benchmark_fingerprint(self.existing_file()) != _benchmark_fingerprint(expected):
            raise OSError(errno.EBUSY, "The benchmark output changed during append")

    def read_document(self, metadata: os.stat_result) -> BenchmarkSamplesV1:
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(errno.EINVAL, "Benchmark append requires a regular output file")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        expected = _benchmark_fingerprint(metadata)
        with (
            _benchmark_descriptor(self.name, flags, directory_fd=self.directory.descriptor) as fd,
            os.fdopen(fd, "r", encoding="utf-8", closefd=False) as stream,
        ):
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or _benchmark_fingerprint(opened) != expected:
                raise OSError(errno.EBUSY, "The benchmark output changed before reading")
            document = BenchmarkSamplesV1.decode(stream.read())
            if _benchmark_fingerprint(os.fstat(fd)) != expected:
                raise OSError(errno.EBUSY, "The benchmark output changed while reading")
            return document


@contextmanager
def _benchmark_output_lock(output: Path) -> Iterator[_BenchmarkOutput]:
    # The directory persists when a benchmark file is first created or atomically replaced.
    if os.name == "nt" and output.name.rstrip(" .").casefold() == _MANAGED_LOCK_NAME:
        raise OSError(errno.EINVAL, "Benchmark output cannot use its directory lock path")
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    name: str | Path
    lock_file = None
    with ExitStack() as stack:
        if os.name == "nt":
            directory = PublicationDirectory(parent, parent.stat(), follow_symlinks=True)
            name = output
        else:
            import fcntl

            parent_fd = stack.enter_context(
                _benchmark_descriptor(parent, os.O_RDONLY | os.O_DIRECTORY)
            )
            directory = PublicationDirectory(
                parent, os.fstat(parent_fd), parent_fd, follow_symlinks=True
            )
            name = output.name
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
        directory.require_current()

        # Keep the existing lock for the runtime's managed output so earlier SDKs can
        # continue appending to the same capture during an upgrade.
        if os.name == "nt" or output.name.casefold() == BENCHMARK_SAMPLES_FILENAME:
            lock_name = parent / _MANAGED_LOCK_NAME if os.name == "nt" else _MANAGED_LOCK_NAME
            flags = (
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            )
            descriptor = stack.enter_context(
                _benchmark_descriptor(lock_name, flags, directory_fd=directory.descriptor)
            )
            identity = os.fstat(descriptor)
            if not stat.S_ISREG(identity.st_mode):
                raise OSError(errno.EINVAL, "Benchmark publication requires a regular lock file")
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
            lock_file = _BenchmarkLockFile(lock_name, identity)

        binding = _BenchmarkOutput(directory, name, os.getpid(), lock_file)
        binding.require_current()
        yield binding


def append_torch_benchmark_document(
    output: Path,
    *,
    producer_version: str,
    benchmarks: tuple[BenchmarkSeries, ...],
) -> None:
    with _benchmark_output_lock(output) as binding:
        try:
            metadata = binding.existing_file()
            existing = binding.read_document(metadata) if metadata is not None else None
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "Flameox benchmark output is not a valid benchmark document"
            ) from exc
        if existing is not None:
            if (
                existing.producer != "torch.utils.benchmark"
                or existing.producer_version != producer_version
            ):
                raise RuntimeError("Flameox benchmark output belongs to another producer")
            benchmarks = (*existing.benchmarks, *benchmarks)
        document = BenchmarkSamplesV1(
            schema_version="flameox.benchmark-samples.v1",
            producer="torch.utils.benchmark",
            producer_version=producer_version,
            benchmarks=benchmarks,
        )
        atomic_write_json(
            output,
            document.model_dump(mode="json"),
            replace_existing=metadata is not None,
            before_publish=partial(binding.require_unchanged, metadata),
            publication=binding.directory,
        )
