from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


@pytest.mark.process
@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("sha256sum") is None,
    reason="Release checksum validation requires Bash and sha256sum",
)
@pytest.mark.parametrize("corrupt", [False, True])
@settings(max_examples=12, deadline=None)
@given(
    name=st.from_regex(r"[a-z][a-z0-9_]{0,15}", fullmatch=True),
    wheel=st.binary(max_size=128),
    source=st.binary(max_size=128),
    npm=st.binary(max_size=128),
)
def test_release_checksums_match_flat_downloaded_assets(
    corrupt: bool, name: str, wheel: bytes, source: bytes, npm: bytes
) -> None:
    script = Path(__file__).parents[1] / "tools/write_release_checksums.sh"
    archive = f"{name}-1.2.3.tgz"
    assets = {
        f"python/{name}-1.2.3-py3-none-any.whl": wheel,
        f"python/{name}-1.2.3.tar.gz": source,
        f"npm/{archive}": npm,
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        dist = root / "release with spaces"
        scratch = root / "scratch"
        scratch.mkdir()
        for relative, contents in assets.items():
            artifact = dist / relative
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(contents)

        env = dict(os.environ, TMPDIR=str(scratch))
        if corrupt:
            real_cp = shutil.which("cp")
            assert real_cp is not None
            shim = root / "cp"
            shim.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                '"$FLAMEOX_TEST_COPY" "$@"\n'
                "destination=${@: -1}\n"
                'printf changed >> "$destination/$FLAMEOX_TEST_ARCHIVE"\n'
            )
            shim.chmod(0o755)
            env.update(
                PATH=str(root) + os.pathsep + env["PATH"],
                FLAMEOX_TEST_COPY=real_cp,
                FLAMEOX_TEST_ARCHIVE=archive,
            )

        result = subprocess.run(
            ["bash", script, dist], env=env, capture_output=True, text=True, timeout=10
        )
        assert not list(scratch.iterdir())
        checksums = dist / "SHA256SUMS"
        if corrupt:
            assert result.returncode != 0, result
            assert archive in result.stdout + result.stderr, result
            assert not checksums.exists()
        else:
            assert result.returncode == 0, result
            expected = {
                f"{hashlib.sha256(contents).hexdigest()}  {Path(relative).name}"
                for relative, contents in assets.items()
            }
            lines = checksums.read_text().splitlines()
            assert len(lines) == len(expected)
            assert set(lines) == expected
