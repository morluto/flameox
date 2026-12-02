"""Upgrade a persistent Flameox CLI installed with uv tool, pipx, or pip --user."""

from __future__ import annotations

import importlib.metadata
import json
import os
import site
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import tomlkit
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from tomlkit.exceptions import TOMLKitError

from flameox.canonical import unique_json_object
from flameox.providers.environment import SetupFailure

PACKAGE_NAME = "flameox"
VERSION_PROBE_TIMEOUT_SECONDS = 10
InstallManager = Literal["uv-tool", "pipx", "pip-user"]
InstallMethod = Literal["uv-tool", "pipx", "pip-user", "unknown"]
CliUpdateStatus = Literal["current", "updated", "update_available", "unmanaged", "failed"]
UpdateOutput = Literal["human", "structured"]

_MANAGER_LABELS: dict[InstallMethod, str] = {
    "uv-tool": "uv tool",
    "pipx": "pipx",
    "pip-user": "pip --user",
    "unknown": "unknown",
}


@dataclass(frozen=True)
class CliInstallation:
    """The persistent CLI install that owns the running Flameox package."""

    manager: InstallManager
    root: Path
    executable: Path
    extras: tuple[str, ...] = ()
    with_requirements: tuple[str, ...] = ()
    python: str | None = None


@dataclass(frozen=True)
class CliUpdateResult:
    """Outcome of identifying and optionally upgrading the owning CLI install."""

    status: CliUpdateStatus
    install_method: InstallMethod
    current_version: str
    target_version: str
    installed_version: str | None = None
    command: tuple[str, ...] = ()
    remediation: str = ""

    def failed(self) -> bool:
        return self.status == "failed"

    def as_json(self) -> dict[str, object]:
        value: dict[str, object] = {
            "status": self.status,
            "install_method": self.install_method,
            "current_version": self.current_version,
            "target_version": self.target_version,
        }
        if self.installed_version is not None:
            value["installed_version"] = self.installed_version
        if self.command:
            value["command"] = list(self.command)
        if self.remediation:
            value["remediation"] = self.remediation
        return value

    def human_line(self) -> str | None:
        if self.status == "unmanaged":
            return None
        label = _MANAGER_LABELS[self.install_method]
        if self.status == "current":
            return f"CLI ({label}): already current ({self.current_version})"
        if self.status == "update_available":
            line = (
                f"CLI ({label}): update available ({self.current_version} → {self.target_version})"
            )
            return f"{line}\n  {' '.join(self.command)}" if self.command else line
        if self.status == "updated":
            return f"CLI ({label}): updated ({self.current_version} → {self.target_version})"
        return None


class CliUpdateHost(Protocol):
    def installation(self) -> CliInstallation | None: ...

    def install_version(
        self, installation: CliInstallation, version: str, output: UpdateOutput
    ) -> None: ...

    def installed_version(self, installation: CliInstallation) -> str: ...


def install_requirement(extras: tuple[str, ...], version: str) -> str:
    extra = f"[{','.join(extras)}]" if extras else ""
    return f"{PACKAGE_NAME}{extra}=={version}"


def update_install_command(installation: CliInstallation, version: str) -> tuple[str, ...]:
    requirement = install_requirement(installation.extras, version)
    if installation.manager == "uv-tool":
        command = ["uv", "tool", "install", "--force"]
        if installation.python:
            command.extend(["--python", installation.python])
        for extra in installation.with_requirements:
            command.extend(["--with", extra])
        command.append(requirement)
        return tuple(command)
    if installation.manager == "pipx":
        command = ["pipx", "install", "--force"]
        if installation.python:
            command.extend(["--python", installation.python])
        command.append(requirement)
        return tuple(command)
    return (sys.executable, "-m", "pip", "install", "--user", requirement)


def detect_cli_installation(
    *,
    prefix: Path | None = None,
    package_file: Path | None = None,
    environment: Mapping[str, str] | None = None,
    platform: str | None = None,
    base_prefix: Path | None = None,
    editable: bool | None = None,
) -> CliInstallation | None:
    """Identify a uv tool, pipx, or pip --user install of the running package."""

    env = environment if environment is not None else os.environ
    resolved_prefix = (prefix if prefix is not None else Path(sys.prefix)).resolve()
    if editable if editable is not None else _distribution_is_editable():
        return None
    receipt = resolved_prefix / "uv-receipt.toml"
    if receipt.is_file():
        return _installation_from_uv_receipt(resolved_prefix, receipt)
    metadata_path = resolved_prefix / "pipx_metadata.json"
    if metadata_path.is_file():
        return _installation_from_pipx_metadata(resolved_prefix, metadata_path)
    if _is_pip_user_install(
        package_file=package_file,
        prefix=resolved_prefix,
        base_prefix=base_prefix if base_prefix is not None else Path(sys.base_prefix),
        environment=env,
        platform=platform if platform is not None else sys.platform,
    ):
        executable = _console_script(
            resolved_prefix, user_site=True, environment=env, platform=platform or sys.platform
        )
        if executable is None:
            return None
        return CliInstallation(manager="pip-user", root=resolved_prefix, executable=executable)
    return None


def run_cli_update(
    current_version: str,
    target_version: str,
    host: CliUpdateHost,
    *,
    preview: bool = False,
    allow_downgrade: bool = False,
    output: UpdateOutput = "human",
) -> CliUpdateResult:
    """Identify, optionally install, and verify the owning CLI install."""

    try:
        current = Version(current_version)
        target = Version(target_version)
    except InvalidVersion:
        return CliUpdateResult(
            status="failed",
            install_method="unknown",
            current_version=current_version,
            target_version=target_version,
            remediation=(
                "Flameox received invalid version metadata. Check the installed version "
                "and PyPI, then rerun flameox update."
            ),
        )
    installation = host.installation()
    method: InstallMethod = installation.manager if installation is not None else "unknown"
    command = update_install_command(installation, target_version) if installation else ()
    if installation is None or (current >= target and not allow_downgrade) or current == target:
        if installation is None:
            return CliUpdateResult(
                status="unmanaged",
                install_method="unknown",
                current_version=current_version,
                target_version=target_version,
            )
        return CliUpdateResult(
            status="current",
            install_method=method,
            current_version=current_version,
            target_version=target_version,
            command=command,
        )
    if preview:
        return CliUpdateResult(
            status="update_available",
            install_method=method,
            current_version=current_version,
            target_version=target_version,
            command=command,
        )
    try:
        host.install_version(installation, target_version, output)
    except SetupFailure as error:
        location = installation.root
        return CliUpdateResult(
            status="failed",
            install_method=method,
            current_version=current_version,
            target_version=target_version,
            command=command,
            remediation=(
                f"Flameox could not install {target_version} with {_MANAGER_LABELS[method]} "
                f"in {location}: {error}. Repair this {_MANAGER_LABELS[method]} installation, "
                "then rerun flameox update."
            ),
        )
    try:
        installed = host.installed_version(installation)
        matches = Version(installed) == target
    except (SetupFailure, InvalidVersion) as error:
        return CliUpdateResult(
            status="failed",
            install_method=method,
            current_version=current_version,
            target_version=target_version,
            command=command,
            remediation=(
                f"{_MANAGER_LABELS[method]} completed, but Flameox could not verify "
                f"{target_version} at {installation.executable}: {error}. "
                "The installation may have changed; repair it before retrying."
            ),
        )
    if not matches:
        return CliUpdateResult(
            status="failed",
            install_method=method,
            current_version=current_version,
            target_version=target_version,
            installed_version=installed,
            command=command,
            remediation=(
                f"{_MANAGER_LABELS[method]} completed, but Flameox could not verify "
                f"{target_version} at {installation.executable}: the executable reported "
                f"{installed}. The installation may have changed; repair it before retrying."
            ),
        )
    return CliUpdateResult(
        status="updated",
        install_method=method,
        current_version=current_version,
        target_version=target_version,
        installed_version=installed,
        command=command,
        remediation=(
            "Flameox is updated. Restart agents only if their MCP registrations also changed."
        ),
    )


def system_cli_update_host(
    *,
    timeout_seconds: float,
    environment: Mapping[str, str] | None = None,
) -> CliUpdateHost:
    env = dict(os.environ if environment is None else environment)
    return _SystemCliUpdateHost(timeout_seconds=timeout_seconds, environment=env)


class _SystemCliUpdateHost:
    def __init__(self, *, timeout_seconds: float, environment: dict[str, str]) -> None:
        self._timeout_seconds = timeout_seconds
        self._environment = environment

    def installation(self) -> CliInstallation | None:
        return detect_cli_installation(environment=self._environment)

    def install_version(
        self, installation: CliInstallation, version: str, output: UpdateOutput
    ) -> None:
        _run_host_command(
            update_install_command(installation, version),
            timeout_seconds=self._timeout_seconds,
            output=output,
            environment=self._environment,
            capture=False,
        )

    def installed_version(self, installation: CliInstallation) -> str:
        return _run_host_command(
            (str(installation.executable), "--version"),
            timeout_seconds=VERSION_PROBE_TIMEOUT_SECONDS,
            output="structured",
            environment=self._environment,
            capture=True,
        )


def _run_host_command(
    command: Sequence[str],
    *,
    timeout_seconds: float,
    output: UpdateOutput,
    environment: Mapping[str, str],
    capture: bool,
) -> str:
    if not command:
        raise SetupFailure("No executable supplied.")
    try:
        if capture or output == "structured":
            completed = subprocess.run(
                list(command),
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=dict(environment),
            )
            stdout = completed.stdout
            stderr = completed.stderr
        else:
            completed = subprocess.run(
                list(command),
                check=False,
                stdout=None,
                stderr=None,
                text=True,
                timeout=timeout_seconds,
                env=dict(environment),
            )
            stdout = ""
            stderr = ""
    except FileNotFoundError as error:
        raise SetupFailure(
            f"The {command[0]} command is not available on PATH: {error}."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise SetupFailure(
            f"{' '.join(command)} timed out after {timeout_seconds:g} seconds."
        ) from error
    except OSError as error:
        raise SetupFailure(f"Could not run {' '.join(command)}: {error}.") from error
    if completed.returncode != 0:
        detail = (stderr or stdout or f"Process exited with code {completed.returncode}.").strip()
        raise SetupFailure(detail)
    return (stdout or "").strip()


def _distribution_is_editable() -> bool:
    try:
        raw = importlib.metadata.distribution(PACKAGE_NAME).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return False
    if not raw:
        return False
    try:
        data = json.loads(raw, object_pairs_hook=unique_json_object)
    except (ValueError, TypeError, RecursionError):
        return False
    dir_info = data.get("dir_info")
    return isinstance(dir_info, dict) and dir_info.get("editable") is True


def _installation_from_uv_receipt(prefix: Path, receipt_path: Path) -> CliInstallation | None:
    try:
        document = tomlkit.parse(receipt_path.read_text())
    except (OSError, ValueError, TOMLKitError):
        return None
    tool = document.get("tool")
    if not isinstance(tool, dict):
        return None
    items = tool.get("requirements")
    if not isinstance(items, list):
        return None
    main: dict[str, object] | None = None
    extras: tuple[str, ...] = ()
    with_requirements: list[str] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return None
        if item.get("url") or item.get("path"):
            return None
        name = str(item["name"])
        if canonicalize_name(name) == PACKAGE_NAME and main is None:
            main = dict(item)
            extras = _string_tuple(item.get("extras"))
            continue
        requirement = _pep508(item)
        if requirement is None:
            return None
        with_requirements.append(requirement)
    if main is None:
        return None
    python = tool.get("python")
    python_value = python if isinstance(python, str) and python else None
    executable = _entrypoint_executable(tool.get("entrypoints")) or _console_script(prefix)
    if executable is None:
        return None
    return CliInstallation(
        manager="uv-tool",
        root=prefix,
        executable=executable,
        extras=extras,
        with_requirements=tuple(with_requirements),
        python=python_value,
    )


def _installation_from_pipx_metadata(prefix: Path, metadata_path: Path) -> CliInstallation | None:
    try:
        payload = json.loads(metadata_path.read_text(), object_pairs_hook=unique_json_object)
    except (OSError, ValueError, TypeError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    main = payload.get("main_package")
    if not isinstance(main, dict):
        return None
    source = main.get("package_or_url") or main.get("package")
    if not isinstance(source, str):
        return None
    try:
        requirement = Requirement(source)
    except ValueError:
        return None
    if requirement.url is not None or canonicalize_name(requirement.name) != PACKAGE_NAME:
        return None
    python = payload.get("python_executable") or payload.get("python_version")
    python_value = python if isinstance(python, str) and python else None
    executable = _pipx_executable(main) or _console_script(prefix)
    if executable is None:
        return None
    return CliInstallation(
        manager="pipx",
        root=prefix,
        executable=executable,
        extras=tuple(sorted(requirement.extras)),
        python=python_value,
    )


def _is_pip_user_install(
    *,
    package_file: Path | None,
    prefix: Path,
    base_prefix: Path,
    environment: Mapping[str, str],
    platform: str,
) -> bool:
    if prefix.resolve() != base_prefix.resolve():
        return False
    user_site = _user_site_packages(environment, platform)
    if user_site is None:
        return False
    origin = package_file if package_file is not None else _package_file()
    if origin is None:
        return False
    try:
        origin.relative_to(user_site)
    except ValueError:
        return False
    return True


def _user_site_packages(environment: Mapping[str, str], platform: str) -> Path | None:
    configured = environment.get("PYTHONUSERBASE")
    if configured:
        base = Path(configured)
        if platform == "win32":
            return (base / "Lib" / "site-packages").resolve()
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        return (base / "lib" / version / "site-packages").resolve()
    try:
        if not site.ENABLE_USER_SITE:
            return None
        path = site.getusersitepackages()
    except (AttributeError, TypeError, OSError):
        return None
    if not path:
        return None
    return Path(path).resolve()


def _package_file() -> Path | None:
    try:
        import flameox
    except ImportError:
        return None
    path = getattr(flameox, "__file__", None)
    return Path(path).resolve() if isinstance(path, str) else None


def _console_script(
    prefix: Path,
    *,
    user_site: bool = False,
    environment: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Path | None:
    names = (f"{PACKAGE_NAME}.exe", PACKAGE_NAME) if os.name == "nt" else (PACKAGE_NAME,)
    directories = [prefix / ("Scripts" if os.name == "nt" else "bin")]
    if user_site:
        directories.append(Path(sys.executable).resolve().parent)
        user_base = None
        if environment is not None and environment.get("PYTHONUSERBASE"):
            user_base = environment["PYTHONUSERBASE"]
        else:
            try:
                user_base = site.getuserbase()
            except (AttributeError, TypeError, OSError):
                user_base = None
        if user_base:
            script_dir = (
                "Scripts" if (platform or sys.platform) == "win32" or os.name == "nt" else "bin"
            )
            directories.append(Path(user_base) / script_dir)
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    return None


def _entrypoint_executable(entrypoints: object) -> Path | None:
    if not isinstance(entrypoints, list):
        return None
    for item in entrypoints:
        if not isinstance(item, dict) or item.get("name") != PACKAGE_NAME:
            continue
        location = item.get("install-path")
        if isinstance(location, str) and location:
            path = Path(location)
            return path.resolve() if path.is_file() else path
    return None


def _pipx_executable(main: Mapping[str, object]) -> Path | None:
    paths = main.get("app_paths")
    if isinstance(paths, list):
        for location in paths:
            if isinstance(location, str) and Path(location).name.startswith(PACKAGE_NAME):
                path = Path(location)
                return path.resolve() if path.is_file() else path
    if isinstance(paths, dict):
        location = paths.get(PACKAGE_NAME)
        if isinstance(location, str):
            path = Path(location)
            return path.resolve() if path.is_file() else path
        if isinstance(location, dict) and isinstance(location.get("app_path"), str):
            path = Path(str(location["app_path"]))
            return path.resolve() if path.is_file() else path
    return None


def _string_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    extras = [item for item in value if isinstance(item, str) and item]
    return tuple(extras)


def _pep508(item: Mapping[str, object]) -> str | None:
    name = item.get("name")
    if not isinstance(name, str) or not name:
        return None
    extras = _string_tuple(item.get("extras"))
    extra = f"[{','.join(extras)}]" if extras else ""
    specifier = item.get("specifier")
    if specifier is None:
        return f"{name}{extra}"
    if not isinstance(specifier, str):
        return None
    return f"{name}{extra}{specifier}"
