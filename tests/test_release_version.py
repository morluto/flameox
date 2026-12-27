from __future__ import annotations

import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest


@pytest.mark.process
@pytest.mark.skipif(
    os.name != "posix" or not all(shutil.which(tool) for tool in ("bash", "uv", "npm", "jq")),
    reason="Requires the release toolchain",
)
@pytest.mark.parametrize(
    "event,bump,existing,expected",
    [
        ("push", "patch", "", "1.2.4"),
        ("schedule", "patch", "1.3.0", "1.3.0"),
        ("workflow_dispatch", "patch", "2.0.0", "1.2.4"),
        ("workflow_dispatch", "minor", "1.2.4", "1.3.0"),
        ("workflow_dispatch", "major", "1.3.0", "2.0.0"),
    ],
)
def test_release_plan_synchronizes_all_versions(
    tmp_path: Path, event: str, bump: str, existing: str, expected: str
) -> None:
    script = Path(__file__).parents[1] / "tools/prepare_release_version.sh"
    project = tmp_path / "pyproject.toml"
    project.write_text(
        '[project]\nname = "fixture"\nversion = "1.2.3"\nrequires-python = ">=3.12"\n'
    )
    npm = tmp_path / "npm"
    npm.mkdir()
    package = {"name": "fixture", "version": "1.2.3"}
    (npm / "package.json").write_text(json.dumps(package))
    (npm / "package-lock.json").write_text(
        json.dumps({**package, "lockfileVersion": 3, "packages": {"": package}})
    )
    registry = tmp_path / "server.json"
    registry.write_text(json.dumps({**package, "packages": [package]}))
    env = tmp_path / "env"
    subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env={
            **os.environ,
            "EXISTING_VERSION": existing,
            "RELEASE_BUMP": bump,
            "RELEASE_EVENT": event,
            "GITHUB_ENV": str(env),
            "UV_OFFLINE": "1",
            "npm_config_offline": "true",
        },
        check=True,
        timeout=30,
    )
    release = json.loads(registry.read_text())
    lock = json.loads((npm / "package-lock.json").read_text())
    assert {
        tomllib.loads(project.read_text())["project"]["version"],
        tomllib.loads((tmp_path / "uv.lock").read_text())["package"][0]["version"],
        json.loads((npm / "package.json").read_text())["version"],
        lock["version"],
        lock["packages"][""]["version"],
        release["version"],
        release["packages"][0]["version"],
    } == {expected}
    assert env.read_text().splitlines() == [
        f"RELEASE_VERSION={expected}",
        f"RELEASE_TAG=v{expected}",
    ]
