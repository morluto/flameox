from __future__ import annotations

import errno
import os
import stat
from contextlib import nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.atomic import (
    PublicationBusy,
    PublicationDirectoryChanged,
    PublicationStagingChanged,
    atomic_write_bytes,
    atomic_write_stream,
    lock_publication_directory,
    open_windows_publication_lock,
    publication_lock_path,
    windows_publication_lock_unavailable,
)


@pytest.mark.skipif(not hasattr(os, "pathconf"), reason="Requires a native filename limit")
@given(slack=st.integers(min_value=0, max_value=7), replace_existing=st.booleans())
def test_atomic_publication_accepts_an_admitted_destination_name(
    slack: int, replace_existing: bool
) -> None:
    with TemporaryDirectory() as folder:
        parent = Path(folder)
        name_limit = os.pathconf(parent, "PC_NAME_MAX")
        if name_limit < 16:
            pytest.skip("Requires a finite native filename limit")
        destination = parent / ("n" * (name_limit - slack))
        destination.write_bytes(b"old bytes")
        if not replace_existing:
            destination.unlink()

        atomic_write_bytes(destination, b"new bytes", replace_existing=replace_existing)

        assert destination.read_bytes() == b"new bytes"
        assert list(parent.iterdir()) == [destination]


@settings(max_examples=8, deadline=None)
@given(token=st.binary(min_size=4, max_size=4), uppercase=st.booleans())
def test_atomic_stage_allocation_avoids_the_output_and_occupied_names(
    token: bytes, uppercase: bool
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        parent = Path(folder)
        destination_name = f".{token.hex()}.tmp"
        destination = parent / (destination_name.upper() if uppercase else destination_name)
        other_tokens = [bytes([token[0] ^ mask, *token[1:]]).hex() for mask in (1, 2)]
        occupied = parent / f".{other_tokens[0]}.tmp"
        occupied.mkdir()
        unrelated = occupied / "payload"
        unrelated.write_bytes(b"independent stage")
        candidates = iter([token.hex(), *other_tokens])
        patch.setattr("flameox.atomic.secrets.token_hex", lambda _size: next(candidates))

        with atomic_write_stream(destination, replace_existing=False) as staged:
            assert not destination.exists()
            staged.write(b"published")

        assert destination.read_bytes() == b"published"
        assert unrelated.read_bytes() == b"independent stage"
        assert set(parent.iterdir()) == {destination, occupied}


@settings(max_examples=8, deadline=None)
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("fault", ["identity", "stream"])
@given(previous=st.binary(max_size=32), revision=st.binary(max_size=32))
def test_atomic_publication_cleans_failed_staging_acquisition(
    locked: bool, fault: str, previous: bytes, revision: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        destination = root / "config"
        destination.write_bytes(previous)
        descriptors: list[int] = []
        fstat = os.fstat

        def reject(descriptor: int, *_args: object, **_kwargs: object) -> None:
            descriptors.append(descriptor)
            raise OSError(errno.EIO, "Cannot admit the staged configuration")

        def fail_identity(descriptor: int) -> os.stat_result:
            metadata = fstat(descriptor)
            if stat.S_ISREG(metadata.st_mode):
                reject(descriptor)
            return metadata

        try:
            with (
                lock_publication_directory(root) if locked else nullcontext(None) as publication,
                pytest.MonkeyPatch.context() as patch,
            ):
                if fault == "identity":
                    patch.setattr(os, "fstat", fail_identity)
                else:
                    patch.setattr(os, "fdopen", reject)
                with pytest.raises(OSError, match="Cannot admit the staged configuration"):
                    atomic_write_bytes(destination, revision, publication=publication)
            (descriptor,) = descriptors
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF
            assert [entry for entry in root.iterdir() if entry != publication_lock_path(root)] == [
                destination
            ]
            assert destination.read_bytes() == previous
            with lock_publication_directory(root) if locked else nullcontext(None) as publication:
                atomic_write_bytes(destination, revision, publication=publication)
            assert destination.read_bytes() == revision
        finally:
            for descriptor in descriptors:
                with suppress(OSError):
                    os.close(descriptor)


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("change", ["replace-entry", "rewrite-bytes"])
@settings(max_examples=5, deadline=None)
@given(payload=st.binary(max_size=32), replaces_existing=st.booleans())
def test_publication_rejects_changed_staged_payload(
    locked: bool, change: str, payload: bytes, replaces_existing: bool
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        destination = root / "settings"
        previous, intended = b"previous:" + payload, b"intended:" + payload
        changed = b"changed!:" + payload
        if replaces_existing:
            destination.write_bytes(previous)
        detached = root / "detached"
        replacement: Path | None = None
        interrupted = False
        coarse_metadata: os.stat_result | None = None
        native_stat = os.stat

        def reported_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            current = native_stat(path, *args, **kwargs)
            if coarse_metadata is not None and os.path.samestat(current, coarse_metadata):
                return coarse_metadata
            return current

        def interfere_after_write() -> None:
            nonlocal interrupted, replacement, coarse_metadata
            (stage,) = (
                entry
                for entry in root.rglob("*")
                if entry != publication_lock_path(root)
                and entry.is_file()
                and entry.read_bytes() == intended
            )
            if change == "replace-entry":
                stage.rename(detached)
                replacement = stage
            else:
                # This file can keep the same metadata on a filesystem with coarse timestamps.
                coarse_metadata = stage.stat()
            stage.write_bytes(changed)
            interrupted = True

        patch.setattr(os, "stat", reported_stat)
        lock = lock_publication_directory(root) if locked else nullcontext(None)
        with lock as publication, pytest.raises(PublicationStagingChanged):
            atomic_write_bytes(
                destination,
                intended,
                replace_existing=replaces_existing,
                before_publish=interfere_after_write,
                publication=publication,
            )
        assert interrupted
        coarse_metadata = None
        if replaces_existing:
            assert destination.read_bytes() == previous
        else:
            assert not destination.exists()
        if change == "replace-entry":
            assert detached.read_bytes() == intended
            assert replacement is not None and replacement.read_bytes() == changed
        with lock_publication_directory(root) if locked else nullcontext(None) as publication:
            atomic_write_bytes(destination, intended, publication=publication)
        assert destination.read_bytes() == intended


@pytest.mark.skipif(os.name != "posix", reason="Uses native directory aliases and rename")
@pytest.mark.parametrize("change", ["retarget", "replace-directory"])
@settings(max_examples=5, deadline=None)
@given(payload=st.binary(max_size=32), replaces_existing=st.booleans())
def test_unlocked_publication_keeps_the_admitted_destination_directory(
    change: str, payload: bytes, replaces_existing: bool
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        selected, prior, alternative = (
            root / name for name in ("selected", "prior", "alternative")
        )
        if change == "retarget":
            prior.mkdir()
            alternative.mkdir()
            selected.symlink_to(prior, target_is_directory=True)
        else:
            selected.mkdir()
        destination = selected / "settings"
        previous = b"prior:" + payload
        unrelated = b"unrelated:" + payload
        if replaces_existing:
            destination.write_bytes(previous)

        def change_parent() -> None:
            if change == "retarget":
                selected.unlink()
                selected.symlink_to(alternative, target_is_directory=True)
            else:
                selected.rename(prior)
                selected.mkdir()
            if replaces_existing:
                destination.write_bytes(unrelated)

        with pytest.raises(PublicationDirectoryChanged):
            atomic_write_bytes(
                destination,
                payload,
                replace_existing=replaces_existing,
                before_publish=change_parent,
            )
        original = prior / destination.name
        if replaces_existing:
            assert original.read_bytes() == previous
            assert destination.read_bytes() == unrelated
        else:
            assert not original.exists() and not destination.exists()
        assert not list(prior.glob(".*.tmp")) and not list(selected.glob(".*.tmp"))
        atomic_write_bytes(destination, payload, replace_existing=replaces_existing)
        assert destination.read_bytes() == payload
        if replaces_existing:
            assert original.read_bytes() == previous
        else:
            assert not original.exists()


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


@pytest.mark.skipif(os.name != "posix", reason="Uses native directory symlinks")
@pytest.mark.parametrize("locked", [False, True])
@settings(max_examples=5, deadline=None)
@given(previous=st.binary(max_size=32), revision=st.binary(max_size=32))
def test_staging_permission_repair_never_follows_a_swapped_symlink(
    locked: bool, previous: bytes, revision: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        publication_root = root / "publication"
        publication_root.mkdir()
        outside = root / "outside"
        outside.mkdir()
        outside.chmod(0o755)
        destination = publication_root / "config"
        destination.write_bytes(previous)
        real_stat = os.stat
        swapped: list[str] = []

        def swap_after_identity(path: object, *args: object, **kwargs: Any) -> os.stat_result:
            metadata = real_stat(path, *args, **kwargs)  # type: ignore[arg-type]
            name = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
            if not swapped and Path(name).name.endswith(".tmp") and stat.S_ISDIR(metadata.st_mode):
                staged = publication_root / Path(name).name
                staged.rename(root / "moved-stage")
                staged.symlink_to(outside, target_is_directory=True)
                swapped.append(name)
                # Report a permissive identity so the staging mode repair runs.
                values = list(metadata)
                values[stat.ST_MODE] = stat.S_IFDIR | 0o755
                return os.stat_result(values)
            return metadata

        with (
            lock_publication_directory(publication_root) if locked else nullcontext(None) as lock,
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(os, "stat", swap_after_identity)
            with pytest.raises(OSError):
                atomic_write_bytes(destination, revision, publication=lock)
        assert swapped
        assert stat.S_IMODE(outside.stat().st_mode) == 0o755
        assert destination.read_bytes() == previous
