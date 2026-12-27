from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox import filesystem
from flameox.runtime_errors import DomainError, ErrorCode


@pytest.mark.parametrize(
    "backend", ["native", "windows-policy"] if sys.platform == "linux" else ["native"]
)
@pytest.mark.parametrize("link", ["hard", "symbolic"])
@settings(max_examples=8, deadline=None)
@given(payload=st.binary(max_size=1024), depth=st.integers(1, 4))
def test_bounded_read_rejects_links_even_within_the_root(
    backend: str, link: str, payload: bytes, depth: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        reader = filesystem.BoundedFileSystem((root,))
        if backend == "windows-policy":
            # Use real Linux descriptor paths in place of GetFinalPathNameByHandleW.
            patch.setattr(reader, "_open_beneath", filesystem._open_windows_beneath)
            patch.setattr(
                filesystem,
                "_windows_final_path",
                lambda fd: Path(f"/proc/self/fd/{fd}").resolve(strict=True),
            )

        source = root.joinpath(*(["folder"] * depth), "input")
        source.parent.mkdir(parents=True)
        source.write_bytes(payload)

        def read(path: Path) -> bytes:
            return reader.read_bytes(path, max_bytes=len(payload), require_single_link=True)

        assert read(source) == payload
        alias = root / "alias"
        try:
            if link == "hard":
                alias.hardlink_to(source)
            else:
                alias.symlink_to(source.parent, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            pytest.skip(f"Cannot create a {link} link on this host: {error}")
        if link == "hard":
            with pytest.raises(DomainError) as linked:
                read(source)
            assert linked.value.code == ErrorCode.EXECUTION_FAILURE
        else:
            with pytest.raises(filesystem.UnavailablePath):
                read(alias / source.name)
        alias.unlink()
        assert read(source) == payload
