from __future__ import annotations

import errno
import os
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.atomic import (
    PublicationBusy,
    atomic_write_bytes,
    lock_publication_directory,
    open_windows_publication_lock,
    publication_lock_path,
    windows_publication_lock_unavailable,
)


@settings(max_examples=8, deadline=None)
@given(previous=st.binary(max_size=32), revision=st.binary(max_size=32))
def test_atomic_publication_releases_staged_descriptor_when_stream_creation_fails(
    previous: bytes, revision: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        destination = root / "config"
        destination.write_bytes(previous)
        descriptors: list[int] = []

        def reject_stream(descriptor: int, *_args: object, **_kwargs: object) -> None:
            descriptors.append(descriptor)
            raise OSError(errno.EIO, "Cannot wrap the staged configuration")

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "fdopen", reject_stream)
                with pytest.raises(OSError, match="Cannot wrap the staged configuration"):
                    atomic_write_bytes(destination, revision)
            (descriptor,) = descriptors
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF
            assert list(root.iterdir()) == [destination]
            assert destination.read_bytes() == previous
            atomic_write_bytes(destination, revision)
            assert destination.read_bytes() == revision
        finally:
            for descriptor in descriptors:
                with suppress(OSError):
                    os.close(descriptor)


def test_windows_publication_lock_path_stays_inside_the_directory(tmp_path: Path) -> None:
    lock = publication_lock_path(tmp_path)
    assert lock == tmp_path / ".flameox-publication.lock"
    assert lock.parent == tmp_path
    assert lock.is_relative_to(tmp_path)


def test_windows_sharing_violation_is_a_busy_publication_lock() -> None:
    assert windows_publication_lock_unavailable(32)
    assert not windows_publication_lock_unavailable(5)
    assert not windows_publication_lock_unavailable(0)


def test_windows_publication_lock_opens_the_directory_file_exclusively(tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def create_file(
        path: str,
        access: int,
        share: int,
        security: object,
        disposition: int,
        flags: int,
        template: object,
    ) -> int:
        calls["args"] = {
            "path": path,
            "access": access,
            "share": share,
            "security": security,
            "disposition": disposition,
            "flags": flags,
            "template": template,
        }
        return 42

    handle = open_windows_publication_lock(
        tmp_path,
        create_file=create_file,
        get_last_error=lambda: 0,
        invalid_handle=-1,
    )
    assert handle == 42
    assert calls["args"] == {
        "path": str(publication_lock_path(tmp_path)),
        "access": 0xC0000000,
        "share": 0,
        "security": None,
        "disposition": 4,
        "flags": 0x80,
        "template": None,
    }


def test_windows_publication_lock_maps_sharing_violations_to_busy(tmp_path: Path) -> None:
    with pytest.raises(PublicationBusy):
        open_windows_publication_lock(
            tmp_path,
            create_file=lambda *_args: -1,
            get_last_error=lambda: 32,
            invalid_handle=-1,
        )


def test_windows_publication_lock_propagates_other_open_errors(tmp_path: Path) -> None:
    with pytest.raises(OSError) as failure:
        open_windows_publication_lock(
            tmp_path,
            create_file=lambda *_args: -1,
            get_last_error=lambda: 5,
            invalid_handle=-1,
        )
    assert failure.value.errno == 5


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory locks do not create a lock file")
def test_posix_publication_lock_does_not_create_a_lock_file(tmp_path: Path) -> None:
    with lock_publication_directory(tmp_path):
        assert not publication_lock_path(tmp_path).exists()
        assert list(tmp_path.iterdir()) == []
