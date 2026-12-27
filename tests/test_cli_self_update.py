from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from click import unstyle
from hypothesis import example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from flameox.cli import app
from flameox.cli_update import (
    CliInstallation,
    CliUpdateResult,
    detect_cli_installation,
    install_environment,
    run_cli_update,
    update_install_command,
)
from flameox.providers.environment import SetupFailure
from flameox.setup import SetupClient, apply_client_setup, plan_client_setup


class FakeCliUpdateHost:
    def __init__(
        self,
        installation: CliInstallation | None,
        *,
        install_error: str | None = None,
        verified: str = "1.2.3",
        verify_error: str | None = None,
    ) -> None:
        self._installation = installation
        self.install_error = install_error
        self.verified = verified
        self.verify_error = verify_error
        self.installed_versions: list[str] = []
        self.output: str | None = None

    def installation(self) -> CliInstallation | None:
        return self._installation

    def install_version(self, installation: CliInstallation, version: str, output: str) -> None:
        self.installed_versions.append(version)
        self.output = output
        if self.install_error is not None:
            raise SetupFailure(self.install_error)
        self.verified_installation = installation

    def installed_version(self, installation: CliInstallation) -> str:
        if self.verify_error is not None:
            raise SetupFailure(self.verify_error)
        self.verified_installation = installation
        return self.verified


def _toml_requirement(item: str) -> str:
    if "==" not in item:
        return f'{{ name = "{item}" }}'
    name, specifier = item.split("==", 1)
    return f'{{ name = "{name}", specifier = "=={specifier}" }}'


def _uv_prefix(
    tmp_path: Path,
    *,
    extras: list[str] | None = None,
    with_requirements: list[str] | None = None,
    python: str = "3.12",
    url: str | None = None,
) -> Path:
    prefix = tmp_path / "uv" / "tools" / "flameox"
    bindir = prefix / "bin"
    bindir.mkdir(parents=True)
    (bindir / "flameox").write_text("#!/bin/sh\n")
    (bindir / "flameox").chmod(0o755)
    public = tmp_path / "public-bin"
    public.mkdir(parents=True, exist_ok=True)
    launcher = public / "flameox"
    if launcher.exists() or launcher.is_symlink():
        launcher.unlink()
    launcher.symlink_to(bindir / "flameox")
    extra = f", extras = [{', '.join(repr(item) for item in extras)}]" if extras else ""
    if url:
        main = f'{{ name = "flameox", url = "{url}" }}'
    else:
        main = f'{{ name = "flameox", specifier = "==0.2.9"{extra} }}'
    extras_reqs = ",\n    ".join(
        [
            main,
            *[_toml_requirement(item) for item in (with_requirements or [])],
        ]
    )
    (prefix / "uv-receipt.toml").write_text(
        f"""[tool]
requirements = [
    {extras_reqs},
]
python = "{python}"
entrypoints = [
    {{ name = "flameox", install-path = "{launcher}", from = "flameox" }},
]
"""
    )
    return prefix


def _pipx_prefix(tmp_path: Path, *, package_or_url: str = "flameox[cpu,memory]") -> Path:
    prefix = tmp_path / "pipx" / "venvs" / "flameox"
    bindir = prefix / "bin"
    bindir.mkdir(parents=True)
    executable = bindir / "flameox"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    public = tmp_path / "public-bin"
    public.mkdir(parents=True, exist_ok=True)
    launcher = public / "flameox"
    if launcher.exists() or launcher.is_symlink():
        launcher.unlink()
    launcher.symlink_to(executable)
    (prefix / "pipx_metadata.json").write_text(
        json.dumps(
            {
                "main_package": {
                    "package": "flameox",
                    "package_or_url": package_or_url,
                    "app_paths": [str(launcher)],
                },
                "python_executable": "/usr/bin/python3.12",
            }
        )
    )
    return prefix


@settings(max_examples=10, deadline=None)
@given(
    selected=st.sets(st.sampled_from(("cpu", "memory", "trace", "inference"))),
    version=st.integers(0, 99),
)
@example(selected={"cpu", "memory"}, version=17)
def test_detects_uv_tool_install_and_preserves_extras_python_and_with_requirements(
    selected: set[str], version: int
) -> None:
    extras = sorted(selected)
    dependency = f"six==1.{version}.0"
    suffix = f"[{','.join(extras)}]" if extras else ""
    with TemporaryDirectory() as directory:
        prefix = _uv_prefix(
            Path(directory), extras=extras, with_requirements=[dependency], python="3.12"
        )
        receipt = prefix / "uv-receipt.toml"
        content = receipt.read_text()
        legacy = f'["{dependency}", "FlameOx{suffix}==0.2.1"]'
        header, rest = content.split("requirements = ", 1)
        _, tail = rest.split("\npython = ", 1)
        for text in (content, f"{header}requirements = {legacy}\npython = {tail}"):
            receipt.write_text(text)
            installation = detect_cli_installation(prefix=prefix, editable=False)
            assert installation is not None
            assert installation.manager == "uv-tool"
            assert installation.extras == tuple(extras)
            assert installation.with_requirements == (dependency,)
            assert installation.python == "3.12"
            assert update_install_command(installation, "1.2.3") == (
                "uv",
                "tool",
                "install",
                "--force",
                "--python",
                "3.12",
                "--with",
                dependency,
                f"flameox{suffix}==1.2.3",
            )


def test_missing_direct_url_is_distinct_from_an_unreadable_entry(tmp_path: Path) -> None:
    prefix = _uv_prefix(tmp_path)
    metadata = tmp_path / "flameox-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: flameox\nVersion: 1.0\n")
    (metadata / "RECORD").write_text(f"{metadata.name}/METADATA,,\n")
    dist = importlib.metadata.Distribution.at(metadata)
    with patch("flameox.cli_update.importlib.metadata.distribution", return_value=dist):
        assert detect_cli_installation(prefix=prefix) is not None
        # Like PermissionError, IsADirectoryError is suppressed by read_text.
        (metadata / "direct_url.json").mkdir()
        assert dist.read_text("direct_url.json") is None
        assert detect_cli_installation(prefix=prefix) is None


@settings(max_examples=8, deadline=None)
@example(value=None)
@given(value=st.one_of(st.none(), st.booleans(), st.integers(), st.lists(st.integers()), st.text()))
def test_non_object_direct_url_cannot_authorize_an_update(value: object) -> None:
    with (
        TemporaryDirectory() as directory,
        patch("flameox.cli_update.importlib.metadata.distribution") as distribution,
    ):
        prefix = _uv_prefix(Path(directory))
        distribution.return_value.read_text.return_value = json.dumps(value)
        assert detect_cli_installation(prefix=prefix) is None


@pytest.mark.parametrize(
    "entry",
    [
        '"flameox @ https://example.invalid/tool.whl"',
        "\"flameox; python_version > '3.0'\"",
        '"flameox", "FlameOx==1"',
        '{name="flameox",extras=["cpu",1]}',
        '{name="flameox",path="./src"}',
    ],
)
def test_unsupported_uv_receipts_stay_unmanaged(tmp_path: Path, entry: str) -> None:
    prefix = _uv_prefix(tmp_path)
    (prefix / "uv-receipt.toml").write_text(f"[tool]\nrequirements = [{entry}]\n")
    assert detect_cli_installation(prefix=prefix, editable=False) is None


def test_detects_pipx_install_and_preserves_extras(tmp_path: Path) -> None:
    prefix = _pipx_prefix(tmp_path)
    installation = detect_cli_installation(prefix=prefix, editable=False)
    assert installation is not None
    assert installation.manager == "pipx"
    assert installation.extras == ("cpu", "memory")
    assert update_install_command(installation, "1.2.3") == (
        "pipx",
        "install",
        "--force",
        "--python",
        "/usr/bin/python3.12",
        "flameox[cpu,memory]==1.2.3",
    )


def test_detects_pip_user_install(tmp_path: Path) -> None:
    user_base = tmp_path / "user"
    site_packages = (
        user_base
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    package = site_packages / "flameox" / "__init__.py"
    package.parent.mkdir(parents=True)
    package.write_text("")
    script = user_base / "bin" / "flameox"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    prefix = tmp_path / "system-prefix"
    prefix.mkdir()
    (prefix / "bin").mkdir()
    installation = detect_cli_installation(
        prefix=prefix,
        base_prefix=prefix,
        package_file=package,
        environment={"PYTHONUSERBASE": str(user_base)},
        editable=False,
    )
    assert installation is not None
    assert installation.manager == "pip-user"
    assert installation.executable == script.resolve()
    command = update_install_command(installation, "1.2.3")
    assert command[1:] == ("-m", "pip", "install", "--user", "flameox==1.2.3")


def test_skips_editable_and_unmanaged_prefixes(tmp_path: Path) -> None:
    prefix = _uv_prefix(tmp_path)
    assert detect_cli_installation(prefix=prefix, editable=True) is None
    assert detect_cli_installation(prefix=tmp_path / "venv", editable=False) is None
    assert (
        detect_cli_installation(
            prefix=_uv_prefix(tmp_path / "src", url="https://example.invalid/flameox.git"),
            editable=False,
        )
        is None
    )
    assert (
        detect_cli_installation(
            prefix=_pipx_prefix(
                tmp_path / "git", package_or_url="https://example.invalid/flameox.git"
            ),
            editable=False,
        )
        is None
    )


def test_run_cli_update_installs_and_verifies_without_downgrading() -> None:
    installation = CliInstallation(
        manager="uv-tool",
        root=Path("/tmp/flameox-tool"),
        executable=Path("/tmp/bin/flameox"),
        extras=("cpu",),
    )
    host = FakeCliUpdateHost(installation)
    result = run_cli_update("0.2.9", "1.2.3", host, output="structured")
    assert result.status == "updated"
    assert result.installed_version == "1.2.3"
    assert result.command[0:4] == ("uv", "tool", "install", "--force")
    assert host.installed_versions == ["1.2.3"]
    assert host.output == "structured"

    current = FakeCliUpdateHost(installation)
    already = run_cli_update("1.2.3", "1.2.3", current)
    assert already.status == "current"
    assert current.installed_versions == []

    newer = FakeCliUpdateHost(installation)
    preserved = run_cli_update("9.8.7", "1.2.3", newer, allow_downgrade=False)
    assert preserved.status == "current"
    assert newer.installed_versions == []

    rollback = FakeCliUpdateHost(installation, verified="0.1.0")
    rolled = run_cli_update("0.2.9", "0.1.0", rollback, allow_downgrade=True)
    assert rolled.status == "updated"
    assert rollback.installed_versions == ["0.1.0"]


def test_run_cli_update_preview_and_failure_modes() -> None:
    installation = CliInstallation(
        manager="pipx",
        root=Path("/tmp/pipx/flameox"),
        executable=Path("/tmp/bin/flameox"),
    )
    preview_host = FakeCliUpdateHost(installation)
    preview = run_cli_update("0.2.9", "1.2.3", preview_host, preview=True)
    assert preview.status == "update_available"
    assert preview.command == ("pipx", "install", "--force", "flameox==1.2.3")
    assert preview_host.installed_versions == []
    assert "1.2.3" in (preview.human_line() or "")

    unmanaged = run_cli_update("0.2.9", "1.2.3", FakeCliUpdateHost(None))
    assert unmanaged.status == "unmanaged"
    assert unmanaged.human_line() is None

    failed_install = run_cli_update(
        "0.2.9", "1.2.3", FakeCliUpdateHost(installation, install_error="permission denied")
    )
    assert failed_install.failed()
    assert "permission denied" in failed_install.remediation
    assert "rerun flameox update" in failed_install.remediation

    failed_verify = run_cli_update(
        "0.2.9", "1.2.3", FakeCliUpdateHost(installation, verified="0.2.9")
    )
    assert failed_verify.failed()
    assert failed_verify.installed_version == "0.2.9"
    assert "the executable reported 0.2.9" in failed_verify.remediation


def _offer_cli_update(monkeypatch: pytest.MonkeyPatch, host: FakeCliUpdateHost) -> None:
    monkeypatch.setattr("flameox.cli.system_cli_update_host", lambda **_kwargs: host)
    monkeypatch.setattr("flameox.cli.latest_release_version", lambda: "1.2.3")
    monkeypatch.setattr("flameox.cli.__version__", "0.2.9")


def test_update_cli_only_works_without_mcp_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    installation = CliInstallation(
        manager="uv-tool",
        root=tmp_path / "tool",
        executable=tmp_path / "bin" / "flameox",
    )
    host = FakeCliUpdateHost(installation)
    _offer_cli_update(monkeypatch, host)
    result = CliRunner().invoke(app, ["update", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["clients"] == []
    assert payload["installation"]["status"] == "updated"
    assert payload["installation"]["install_method"] == "uv-tool"
    assert host.installed_versions == ["1.2.3"]


def test_update_check_reports_cli_and_mcp_without_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    apply_client_setup(plan_client_setup([SetupClient.CURSOR], [], home=tmp_path))
    installation = CliInstallation(
        manager="pipx",
        root=tmp_path / "pipx",
        executable=tmp_path / "bin" / "flameox",
    )
    host = FakeCliUpdateHost(installation)
    _offer_cli_update(monkeypatch, host)
    monkeypatch.setattr(
        "flameox.cli.prepare_updated_releases",
        lambda *_args: pytest.fail("preview prepared release"),
    )
    result = CliRunner().invoke(app, ["update", "--check", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["update_available"] is True
    assert payload["installation"]["status"] == "update_available"
    assert payload["clients"][0]["status"] == "update_available"
    assert host.installed_versions == []


def test_unmanaged_install_still_requires_mcp_clients_when_none_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    host = FakeCliUpdateHost(None)
    monkeypatch.setattr("flameox.cli.system_cli_update_host", lambda **_kwargs: host)
    result = CliRunner().invoke(app, ["update", "--json"])
    assert result.exit_code == 2, result.output
    assert "No configured Flameox MCP clients found" in unstyle(result.output)
    assert host.installed_versions == []


def test_cli_update_failure_leaves_mcp_pins_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (config,) = apply_client_setup(plan_client_setup([SetupClient.CURSOR], [], home=tmp_path))
    original = config.path.read_text()
    installation = CliInstallation(
        manager="uv-tool",
        root=tmp_path / "tool",
        executable=tmp_path / "bin" / "flameox",
    )
    host = FakeCliUpdateHost(installation, install_error="registry unavailable")
    _offer_cli_update(monkeypatch, host)
    monkeypatch.setattr(
        "flameox.cli.prepare_updated_releases",
        lambda *_args: pytest.fail("failed CLI update reached pin preparation"),
    )
    result = CliRunner().invoke(app, ["update", "--json"])
    assert result.exit_code == 2, result.output
    assert "unavailable" in unstyle(result.output)
    assert host.installed_versions == ["1.2.3"]
    assert config.path.read_text() == original


def test_update_result_json_omits_empty_optional_fields() -> None:
    result = CliUpdateResult(
        status="unmanaged",
        install_method="unknown",
        current_version="0.2.9",
        target_version="1.2.3",
    )
    assert result.as_json() == {
        "status": "unmanaged",
        "install_method": "unknown",
        "current_version": "0.2.9",
        "target_version": "1.2.3",
    }


def test_pipx_ignores_python_version_display_strings(tmp_path: Path) -> None:
    prefix = _pipx_prefix(tmp_path)
    (prefix / "bin" / "python").write_text("#!/bin/sh\n")
    (prefix / "bin" / "python").chmod(0o755)
    metadata = json.loads((prefix / "pipx_metadata.json").read_text())
    metadata.pop("python_executable", None)
    metadata["python_version"] = "Python 3.11.2"
    (prefix / "pipx_metadata.json").write_text(json.dumps(metadata))
    installation = detect_cli_installation(prefix=prefix, editable=False)
    assert installation is not None
    assert installation.python == str((prefix / "bin" / "python").resolve())
    assert "Python 3.11.2" not in update_install_command(installation, "1.2.3")


def test_install_environment_pins_uv_and_pipx_destinations(tmp_path: Path) -> None:
    uv = detect_cli_installation(prefix=_uv_prefix(tmp_path / "uv"), editable=False)
    assert uv is not None
    env = install_environment(uv, {"PATH": "/bin"})
    public_uv = tmp_path / "uv" / "public-bin"
    assert uv.bin_dir == public_uv
    assert uv.executable == public_uv / "flameox"
    assert uv.executable.is_symlink()
    assert env["UV_TOOL_DIR"] == str(uv.root.parent)
    assert env["UV_TOOL_BIN_DIR"] == str(public_uv)
    assert env["UV_TOOL_BIN_DIR"] != str(uv.root / "bin")

    pipx = detect_cli_installation(prefix=_pipx_prefix(tmp_path / "px"), editable=False)
    assert pipx is not None
    env = install_environment(pipx, {"PATH": "/bin"})
    public_pipx = tmp_path / "px" / "public-bin"
    assert pipx.bin_dir == public_pipx
    assert pipx.executable == public_pipx / "flameox"
    assert pipx.executable.is_symlink()
    assert env["PIPX_HOME"] == str(pipx.root.parent.parent)
    assert env["PIPX_BIN_DIR"] == str(public_pipx)
    assert env["PIPX_BIN_DIR"] != str(pipx.root / "bin")


def test_detects_windows_pip_user_install(tmp_path: Path) -> None:
    user_base = tmp_path / "user"
    tag = f"Python{sys.version_info.major}{sys.version_info.minor}"
    site_packages = user_base / tag / "site-packages"
    package = site_packages / "flameox" / "__init__.py"
    package.parent.mkdir(parents=True)
    package.write_text("")
    script = user_base / tag / "Scripts" / "flameox.exe"
    script.parent.mkdir(parents=True)
    script.write_text("")
    prefix = tmp_path / "system-prefix"
    prefix.mkdir()
    (prefix / "Scripts").mkdir()
    installation = detect_cli_installation(
        prefix=prefix,
        base_prefix=prefix,
        package_file=package,
        environment={"PYTHONUSERBASE": str(user_base)},
        platform="win32",
        editable=False,
    )
    assert installation is not None
    assert installation.manager == "pip-user"
    assert installation.executable == script.resolve()
