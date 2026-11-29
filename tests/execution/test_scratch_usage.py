from __future__ import annotations

import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.scratch_usage import TreeScanFailure, bounded_tree_size


@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX directory replacement")
@pytest.mark.parametrize("swap_root", [False, True], ids=["queued-child", "opened-root"])
@settings(max_examples=5, deadline=None)
@given(stable_bytes=st.integers(1, 32), external_bytes=st.integers(128, 1024))
def test_writable_sample_ignores_symlinks_installed_after_enumeration(
    swap_root: bool, stable_bytes: int, external_bytes: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        base = Path(directory).resolve()
        root = base / "request"
        queued = root / "member"
        queued.mkdir(parents=True)
        outside = base / "outside"
        outside.mkdir()
        (root / "retained.bin").write_bytes(b"a" * stable_bytes)
        (outside / "fixture.bin").write_bytes(b"b" * external_bytes)
        (outside / "retained.bin").write_bytes(b"c" * external_bytes)
        replacement = root if swap_root else queued
        identity = root.stat()
        operation = os.scandir
        replaced = False

        class Scan:
            def __init__(self, path: Any = ".") -> None:
                self.path = path
                self.entries = operation(path)

            def __enter__(self) -> Scan:
                return self

            def __exit__(self, *details: object) -> None:
                self.close()

            def __iter__(self) -> Scan:
                return self

            def __next__(self) -> os.DirEntry[str]:
                try:
                    return next(self.entries)
                except StopIteration:
                    self._swap()
                    raise

            def close(self) -> None:
                self.entries.close()

            def _swap(self) -> None:
                nonlocal replaced
                if not replaced and (
                    os.path.samestat(os.fstat(self.path), identity)
                    if isinstance(self.path, int)
                    else Path(self.path) == root
                ):
                    replacement.rename(base / "previous")
                    replacement.symlink_to(outside, target_is_directory=True)
                    replaced = True

        patch.setattr(os, "scandir", Scan)
        measured = bounded_tree_size(root, max_files=4)
        assert replaced
        assert measured == stable_bytes


@pytest.mark.skipif(os.name != "posix", reason="Exercises directory descriptors")
@pytest.mark.parametrize("deny_stat", [False, True], ids=["file-limit", "read-error"])
@settings(max_examples=5, deadline=None)
@given(limit=st.integers(1, 8))
def test_early_writable_scan_exit_closes_descriptors(deny_stat: bool, limit: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        for index in range(limit + 2):
            (root / str(index)).touch()
        identity = root.stat()
        opened: set[int] = set()
        original_stat = os.stat
        original_open = os.open

        def open_entry(
            path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
        ) -> int:
            descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
            if path == root:
                opened.add(descriptor)
            return descriptor

        def stat_entry(
            path: Any, *, dir_fd: int | None = None, follow_symlinks: bool = True
        ) -> os.stat_result:
            if dir_fd is not None and os.path.samestat(os.fstat(dir_fd), identity):
                opened.add(dir_fd)
                if deny_stat:
                    raise PermissionError("test file metadata unavailable")
            return original_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

        patch.setattr(os, "open", open_entry)
        patch.setattr(os, "stat", stat_entry)
        expected = TreeScanFailure.UNAVAILABLE if deny_stat else TreeScanFailure.FILE_LIMIT
        assert bounded_tree_size(root, max_files=limit) is expected
        assert opened
        for descriptor in opened:
            with pytest.raises(OSError) as invalid:
                os.fstat(descriptor)
            assert invalid.value.errno == errno.EBADF


@pytest.mark.parametrize("regular_file_instead", [False, True], ids=["missing", "regular-file"])
@settings(max_examples=5, deadline=None)
@given(data=st.binary(max_size=128))
def test_only_a_missing_writable_root_counts_as_empty(
    regular_file_instead: bool, data: bytes
) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory).resolve() / "not-a-directory"
        if regular_file_instead:
            path.write_bytes(data)
            assert bounded_tree_size(path, max_files=1) is TreeScanFailure.UNAVAILABLE
        else:
            assert bounded_tree_size(path, max_files=1) == 0
