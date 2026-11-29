from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from importlib.metadata import requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from flameox import __version__

pytestmark = pytest.mark.integration


def test_npm_bootstrap_matches_python_release_version() -> None:
    root = Path(__file__).parents[1]
    package = json.loads((root / "npm" / "package.json").read_text())
    package_lock = json.loads((root / "npm" / "package-lock.json").read_text())
    uv_lock = tomllib.loads((root / "uv.lock").read_text())
    locked_python = next(package for package in uv_lock["package"] if package["name"] == "flameox")

    assert package["version"] == __version__
    assert package_lock["version"] == __version__
    assert package_lock["packages"][""]["version"] == __version__
    assert locked_python["version"] == __version__


def test_mcp_registry_metadata_launches_the_python_distribution() -> None:
    root = Path(__file__).parents[1]
    server = json.loads((root / "server.json").read_text())
    readme = (root / "README.md").read_text()

    assert server["name"] == "io.github.morluto/flameox"
    assert server["version"] == __version__
    assert server["repository"] == {
        "url": "https://github.com/morluto/flameox",
        "source": "github",
    }
    assert server["packages"] == [
        {
            "registryType": "pypi",
            "registryBaseUrl": "https://pypi.org",
            "identifier": "flameox",
            "version": __version__,
            "runtimeHint": "uvx",
            "transport": {"type": "stdio"},
            "packageArguments": [
                {"type": "positional", "value": "mcp"},
                {"type": "positional", "value": "serve"},
            ],
        }
    ]
    assert "<!-- mcp-name: io.github.morluto/flameox -->" in readme


def test_python_release_installs_eager_and_ephemeral_runtime_dependencies() -> None:
    requirements = [Requirement(value) for value in requires("flameox") or []]
    required = {requirement.name for requirement in requirements if requirement.marker is None}

    assert {"pyperf", "duckdb", "pytz"} <= required


@pytest.mark.process
@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("git") is None, reason="Needs bash and git"
)
@pytest.mark.parametrize("existing", ["absent", "matching", "lightweight", "other-commit"])
def test_release_tag_retry_preserves_the_annotated_release_commit(
    tmp_path: Path, existing: str
) -> None:
    script = Path(__file__).parents[1] / "tools" / "push_release_tag.sh"
    remote = tmp_path / "remote.git"
    checkout = tmp_path / "checkout"
    tag = "v1.2.3"
    ref = f"refs/tags/{tag}"

    def git(directory: Path, *args: str) -> str:
        return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()

    git(tmp_path, "init", "--bare", "--initial-branch=main", str(remote))
    git(tmp_path, "init", "--initial-branch=main", str(checkout))
    git(checkout, "config", "user.name", "Release fixture")
    git(checkout, "config", "user.email", "release@example.invalid")
    git(checkout, "commit", "--allow-empty", "-m", "before release")
    previous = git(checkout, "rev-parse", "HEAD")
    git(checkout, "commit", "--allow-empty", "-m", "release")
    release = git(checkout, "rev-parse", "HEAD")
    git(checkout, "remote", "add", "origin", str(remote))
    git(checkout, "push", "origin", "main")

    if existing == "lightweight":
        git(checkout, "tag", tag, release)
    elif existing != "absent":
        git(
            checkout,
            "tag",
            "-a",
            "-m",
            tag,
            tag,
            previous if existing == "other-commit" else release,
        )
    seeded = git(checkout, "rev-parse", ref) if existing != "absent" else None
    if seeded is not None:
        git(checkout, "push", "origin", ref)

    # A fresh checkout represents a new workflow attempt with the remote tags available.
    retry = tmp_path / "retry"
    git(tmp_path, "clone", str(remote), str(retry))
    git(retry, "config", "user.name", "Release retry fixture")
    git(retry, "config", "user.email", "retry@example.invalid")

    def publish() -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", str(script), tag], cwd=retry, capture_output=True, text=True)

    result = publish()
    if existing in {"lightweight", "other-commit"}:
        assert result.returncode != 0
        assert "Refusing to reuse release tag" in result.stderr
        assert git(remote, "rev-parse", ref) == seeded
    else:
        assert result.returncode == 0, result.stderr
        annotation = git(remote, "rev-parse", ref)
        if seeded is not None:
            assert annotation == seeded
        assert git(remote, "cat-file", "-t", ref) == "tag"
        assert git(remote, "rev-parse", f"{ref}^{{commit}}") == release
        repeated = publish()
        assert repeated.returncode == 0, repeated.stderr
        assert git(remote, "rev-parse", ref) == annotation
