from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.process
@pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None or shutil.which("git") is None,
    reason="Requires the release workflow's Bash and Git commands",
)
@pytest.mark.parametrize("existed", [False, True])
@pytest.mark.parametrize("advanced", [False, True])
def test_release_branch_publish_compares_against_the_observed_remote_head(
    tmp_path: Path, existed: bool, advanced: bool
) -> None:
    script = Path(__file__).parents[1] / "tools/release_branch_lease.sh"
    remote, checkout = tmp_path / "remote.git", tmp_path / "checkout"
    branch = "automation/release"
    ref = f"refs/heads/{branch}"

    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=10
        ).stdout.strip()

    git(tmp_path, "init", "--bare", str(remote))
    git(tmp_path, "init", "-b", "main", str(checkout))
    git(checkout, "config", "user.name", "Release Fixture")
    git(checkout, "config", "user.email", "fixture@example.invalid")
    git(checkout, "remote", "add", "origin", str(remote))
    git(checkout, "commit", "--allow-empty", "-m", "Base")
    base = git(checkout, "rev-parse", "HEAD")
    if existed:
        git(checkout, "push", "origin", f"HEAD:{ref}")

    lease = subprocess.run(
        ["bash", script, "observe", branch],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    assert lease == (base if existed else "")
    git(checkout, "switch", "-c", branch)
    git(checkout, "commit", "--allow-empty", "-m", "Release plan")
    proposed = git(checkout, "rev-parse", "HEAD")

    if advanced:
        git(checkout, "switch", "main")
        git(checkout, "commit", "--allow-empty", "-m", "Another update")
        competing = git(checkout, "rev-parse", "HEAD")
        git(checkout, "push", "origin", f"HEAD:{ref}")
        git(checkout, "switch", branch)

    result = subprocess.run(
        ["bash", script, "publish", branch, lease],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=10,
    )
    remote_head = git(remote, "rev-parse", ref)
    if advanced:
        assert result.returncode != 0, result
        assert remote_head == competing
    else:
        assert result.returncode == 0, result
        assert remote_head == proposed
