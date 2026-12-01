from __future__ import annotations

import errno
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.console_output import AsyncOutputSink

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Staged console publication uses POSIX hard links"
)

_STAGES = [
    "replaced-before-open",
    "replaced-after-open",
    "identity-read-before-open",
    "identity-read-after-first-open",
]


@pytest.mark.parametrize("stage", _STAGES)
@settings(max_examples=4, deadline=None)
@given(foreign=st.binary(min_size=1, max_size=32))
@example(foreign=b"foreign")
def test_published_console_changes_are_rejected_without_losing_foreign_files(
    tmp_path_factory: pytest.TempPathFactory, stage: str, foreign: bytes
) -> None:
    output = tmp_path_factory.mktemp("console")
    stdout, stderr = output / "stdout", output / "stderr"
    real_open, real_link, real_fstat, real_fdopen = os.open, os.link, os.fstat, os.fdopen
    opened: list[int] = []
    published: list[Path] = []
    published_reads = 0

    def track_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        descriptor = real_open(path, flags, *args, **kwargs)
        if isinstance(path, (str, Path)) and Path(path).is_relative_to(output):
            opened.append(descriptor)
        return descriptor

    def replace_stdout() -> None:
        stdout.rename(output / "retired-stdout")
        stdout.write_bytes(foreign)

    def link(source: Any, destination: Any, *args: Any, **kwargs: Any) -> None:
        real_link(source, destination, *args, **kwargs)
        published.append(Path(destination))
        if stage == "replaced-before-open" and Path(destination) == stderr:
            replace_stdout()

    def fstat(descriptor: int) -> os.stat_result:
        nonlocal published_reads
        if len(published) == 2 and stage.startswith("identity-read"):
            published_reads += 1
            failing = 1 if stage == "identity-read-before-open" else 2
            if published_reads == failing:
                raise OSError(errno.EIO, "published console identity is unreadable")
        return real_fstat(descriptor)

    def fdopen(descriptor: int, *args: Any, **kwargs: Any) -> Any:
        stream = real_fdopen(descriptor, *args, **kwargs)
        if stage == "replaced-after-open" and os.path.samestat(
            real_fstat(descriptor), stderr.lstat()
        ):
            replace_stdout()
        return stream

    patched: dict[str, Callable[..., Any]] = {
        "open": track_open,
        "link": link,
        "fstat": fstat,
        "fdopen": fdopen,
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, replacement in patched.items():
            patch.setattr(os, name, replacement)
        with pytest.raises(OSError) as failure:
            AsyncOutputSink(output)

    if stage.startswith("identity-read"):
        assert failure.value.errno == errno.EIO
        expected: dict[str, bytes] = {}
    else:
        message = {
            "replaced-before-open": "Console stream stdout changed during acquisition",
            "replaced-after-open": "A console stream changed during acquisition",
        }[stage]
        assert str(failure.value) == message
        expected = {"stdout": foreign, "retired-stdout": b""}
    assert published == [stdout, stderr]
    assert opened
    for descriptor in opened:
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    # Owned streams are removed, replaced names stay with their new owner, and staging is gone.
    assert {path.name: path.read_bytes() for path in output.iterdir()} == expected

    for name in expected:
        (output / name).unlink()
    sink = AsyncOutputSink(output)
    anyio.run(sink.write_async, "stdout", b"retry\n")
    anyio.run(sink.close)
    assert stdout.read_bytes() == b"retry\n"
    assert stderr.read_bytes() == b""
    assert sorted(path.name for path in output.iterdir()) == ["stderr", "stdout"]
