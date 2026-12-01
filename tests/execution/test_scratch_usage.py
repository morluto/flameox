from __future__ import annotations

import errno
import os
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.scratch_usage import (
    ScratchCommitment,
    ScratchReservation,
    TreeScanFailure,
    bounded_tree_size,
    scratch_commitment,
)


@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX directory replacement")
@pytest.mark.parametrize("swap_root", [False, True], ids=["queued-child", "opened-root"])
@pytest.mark.parametrize("replacement_is_link", [False, True], ids=["directory", "symlink"])
@settings(max_examples=5, deadline=None)
@given(stable_bytes=st.integers(1, 32), external_bytes=st.integers(128, 1024))
def test_writable_sample_stays_bound_to_admitted_directories(
    swap_root: bool, replacement_is_link: bool, stable_bytes: int, external_bytes: int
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
                if swap_root:
                    self._swap()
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
                    if replacement_is_link:
                        replacement.symlink_to(outside, target_is_directory=True)
                    else:
                        outside.rename(replacement)
                    replaced = True

        patch.setattr(os, "scandir", Scan)
        measured = bounded_tree_size(root, max_files=4)
        assert replaced
        assert measured == stable_bytes


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Exercises the POSIX descriptor ceiling")
@settings(max_examples=4, deadline=None)
@given(depth=st.integers(72, 108), size=st.integers(0, 32))
def test_writable_scan_handles_deep_directories_under_descriptor_limit(
    depth: int, size: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        nested = root
        for _ in range(depth):
            (nested / "sibling").mkdir()
            nested /= "d"
            nested.mkdir()
        (nested / "leaf").write_bytes(b"x" * size)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os
import resource
import sys
from pathlib import Path
from flameox.scratch_usage import bounded_tree_size

_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
opened = 0
original_open = os.open

def count_open(*args, **kwargs):
    global opened
    opened += 1
    return original_open(*args, **kwargs)

os.open = count_open
print(bounded_tree_size(Path(sys.argv[1]), max_files=1))
print(opened)
""",
                str(root),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        measured, opened = result.stdout.splitlines()
        assert measured == str(size)
        assert int(opened) <= 4 * depth + 1


@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX directory replacement")
@settings(max_examples=5, deadline=None)
@given(retained_bytes=st.integers(1, 32), moved_bytes=st.integers(0, 32))
def test_writable_scan_resumes_queued_sibling_after_live_directory_moves(
    retained_bytes: int, moved_bytes: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        base = Path(directory).resolve()
        root = base / "root"
        parent = root / "nested"
        sibling = parent / "a"
        moving = parent / "b"
        sibling.mkdir(parents=True)
        moving.mkdir()
        (sibling / "data").write_bytes(b"a" * retained_bytes)
        (moving / "data").write_bytes(b"b" * moved_bytes)
        parent_identity, moving_identity = parent.stat(), moving.stat()
        scandir = os.scandir
        moved = False

        @contextmanager
        def scan(path: Any = ".") -> Iterator[Iterator[os.DirEntry[str]]]:
            nonlocal moved
            with scandir(path) as entries:
                if isinstance(path, int):
                    identity = os.fstat(path)
                    if os.path.samestat(identity, parent_identity):
                        yield iter(sorted(entries, key=lambda entry: entry.name))
                        return
                    if not moved and os.path.samestat(identity, moving_identity):
                        moving.rename(base / "moved")
                        moved = True
                yield entries

        patch.setattr(os, "scandir", scan)
        assert bounded_tree_size(root, max_files=2) == retained_bytes + moved_bytes
        assert moved


@pytest.mark.skipif(os.name != "posix", reason="Exercises POSIX search and read permissions")
@pytest.mark.parametrize("through_symlink", [False, True], ids=["unknown-type", "symlink"])
@settings(max_examples=4, deadline=None)
@given(size=st.integers(1, 32))
def test_only_permission_errors_in_admitted_directories_affect_the_sample(
    through_symlink: bool, size: int
) -> None:
    if os.geteuid() == 0:
        pytest.skip("A privileged user can read and search restricted directories")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        base = Path(directory).resolve()
        root = base / "root"
        root.mkdir()
        (root / "retained.bin").write_bytes(b"a" * size)
        restricted = base / "outside" if through_symlink else root / "child"
        restricted.mkdir()
        (restricted / "child.bin").write_bytes(b"x")
        if through_symlink:
            (root / "child").symlink_to(restricted, target_is_directory=True)
        identity = restricted.stat()
        scandir = os.scandir

        class EntryWithoutType:
            def __init__(self, entry: os.DirEntry[str]) -> None:
                self.entry = entry
                self.name = entry.name

            def is_dir(self) -> bool:
                return stat.S_ISDIR(self.entry.stat().st_mode)

            def is_symlink(self) -> bool:
                return stat.S_ISLNK(self.entry.stat(follow_symlinks=False).st_mode)

        class ScanWithoutType:
            def __init__(self, path: int) -> None:
                self.entries = scandir(path)

            def __enter__(self) -> ScanWithoutType:
                return self

            def __exit__(self, *details: object) -> None:
                self.close()

            def __iter__(self) -> ScanWithoutType:
                return self

            def __next__(self) -> EntryWithoutType:
                return EntryWithoutType(next(self.entries))

            def close(self) -> None:
                self.entries.close()

        def scan(path: Any = ".") -> Any:
            if isinstance(path, int) and os.path.samestat(os.fstat(path), identity):
                return ScanWithoutType(path)
            return scandir(path)

        if not through_symlink:
            patch.setattr(os, "scandir", scan)
        restricted.chmod(0o111 if through_symlink else 0o444)
        try:
            expected = size if through_symlink else TreeScanFailure.UNAVAILABLE
            assert bounded_tree_size(root, max_files=4) == expected
        finally:
            restricted.chmod(0o700)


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


@settings(max_examples=30, deadline=None)
@given(
    sizes=st.lists(st.lists(st.integers(0, 128), max_size=6), min_size=5, max_size=5),
    budgets=st.lists(st.tuples(st.integers(0, 512), st.integers(0, 9)), min_size=2, max_size=2),
    consumer=st.one_of(st.none(), st.integers(0, 4)),
)
def test_scratch_commitment_charges_actual_and_outstanding_bytes_and_files(
    sizes: list[list[int]], budgets: list[tuple[int, int]], consumer: int | None
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        regions = [
            root / "first" / "writable",
            root / "first" / "other",
            root / "second",
            root / "settled",
            root / "unreserved",
        ]
        for region, files in zip(regions, sizes, strict=True):
            region.mkdir(parents=True)
            for index, size in enumerate(files):
                (region / str(index)).write_bytes(bytes(size))
        reservations = {
            root / "first": ScratchReservation(*budgets[0]),
            root / "second": ScratchReservation(*budgets[1]),
        }
        used_bytes = sum(map(sum, sizes))
        used_files = sum(map(len, sizes))
        for region_ids, (byte_budget, file_budget) in zip(((0, 1), (2,)), budgets, strict=True):
            if consumer in region_ids:
                continue
            materialized = [size for region_id in region_ids for size in sizes[region_id]]
            used_bytes += max(0, byte_budget - sum(materialized))
            used_files += max(0, file_budget - len(materialized))

        assert scratch_commitment(
            root, reservations, consuming_root=regions[consumer] if consumer is not None else None
        ) == ScratchCommitment(
            used_bytes, used_files, len(sizes[consumer]) if consumer is not None else 0
        )


@pytest.mark.skipif(not hasattr(os, "link"), reason="Requires hard links")
@settings(max_examples=10, deadline=None)
@given(
    sizes=st.lists(st.integers(0, 4096), min_size=1, max_size=4),
    extra_links=st.integers(1, 3),
)
def test_tree_size_charges_a_hard_linked_publication_once(
    sizes: list[int], extra_links: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        stage = root / ".stage"
        stage.mkdir()
        for index, size in enumerate(sizes):
            (stage / f"table-{index}").write_bytes(b"x" * size)
        # Publication links the staged table into place before removing the stage name.
        for link in range(extra_links):
            os.link(stage / "table-0", root / f"published-{link}.parquet")
        assert bounded_tree_size(root, max_files=len(sizes)) == sum(sizes)
        assert bounded_tree_size(root, max_files=len(sizes) - 1) is TreeScanFailure.FILE_LIMIT
        # Independent files with equal sizes are still charged separately.
        (root / "copy").write_bytes(b"x" * sizes[0])
        assert bounded_tree_size(root, max_files=len(sizes) + 1) == sum(sizes) + sizes[0]
