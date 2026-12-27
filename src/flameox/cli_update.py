"""Upgrade a persistent Flameox CLI installed with uv tool, pipx, or pip --user."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import site
import sys
import tempfile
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
from flameox.command_binding import ExecutableResolver
from flameox.environment_policy import is_dangerous_environment_name
from flameox.execution import (
    INSTALLER_ENVIRONMENT_ALLOWLIST,
    ExecutionRequest,
    ProcessExecutionError,
    SubprocessBroker,
)
from flameox.providers.environment import SetupFailure
from flameox.runtime_errors import DomainError

PACKAGE_NAME = "flameox"
VERSION_PROBE_TIMEOUT_SECONDS = 10
UPDATE_OUTPUT_BYTES = 4 * 1024 * 1024
UPDATE_ENVIRONMENT_ALLOWLIST = (
    *INSTALLER_ENVIRONMENT_ALLOWLIST,
    "HOME",
    "USERPROFILE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "UV_TOOL_DIR",
    "UV_TOOL_BIN_DIR",
    "PIPX_HOME",
    "PIPX_BIN_DIR",
    "PYTHONUSERBASE",
)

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
    bin_dir: Path | None = None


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


def install_environment(
    installation: CliInstallation, environment: Mapping[str, str]
) -> dict[str, str]:
    """Pin package-manager destination variables to the detected install."""

    env = dict(environment)
    if installation.manager == "uv-tool":
        env["UV_TOOL_DIR"] = str(installation.root.parent)
        if installation.bin_dir is not None:
            env["UV_TOOL_BIN_DIR"] = str(installation.bin_dir)
        return env
    if installation.manager == "pipx":
        venvs = installation.root.parent
        if venvs.name != "venvs":
            raise SetupFailure(
                f"The pipx environment at {installation.root} is not under a venvs directory, "
                "so flameox update cannot safely target it."
            )
        env["PIPX_HOME"] = str(venvs.parent)
        if installation.bin_dir is not None:
            env["PIPX_BIN_DIR"] = str(installation.bin_dir)
    return env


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
    if editable is None:
        editable = _distribution_is_editable()
    if editable is not False:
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
            environment=install_environment(installation, self._environment),
        )

    def installed_version(self, installation: CliInstallation) -> str:
        return _run_host_command(
            (str(installation.executable), "--version"),
            timeout_seconds=VERSION_PROBE_TIMEOUT_SECONDS,
            output="structured",
            environment=install_environment(installation, self._environment),
        )


def _run_host_command(
    command: Sequence[str],
    *,
    timeout_seconds: float,
    output: UpdateOutput,
    environment: Mapping[str, str],
) -> str:
    if not command:
        raise SetupFailure("No executable supplied.")
    try:
        with tempfile.TemporaryDirectory(prefix="flameox-update-") as directory:
            scratch = Path(directory).resolve()
            allowlist, overrides = _command_environment(environment)
            binding = ExecutableResolver().require_host_tool(
                command[0],
                cwd=scratch,
                environment={**os.environ, **overrides},
            )
            argv0 = command[0]
            if argv0 not in {
                binding.requested_token,
                str(binding.invocation_path),
                str(binding.canonical_target),
            }:
                argv0 = str(binding.invocation_path)
            result = SubprocessBroker().run_sync(
                ExecutionRequest(
                    argv=(argv0, *command[1:]),
                    executable_binding=binding,
                    cwd=scratch,
                    allowed_working_roots=(scratch,),
                    environment_allowlist=allowlist,
                    environment_overrides=overrides,
                    timeout_seconds=timeout_seconds,
                    max_output_bytes=UPDATE_OUTPUT_BYTES,
                )
            )
    except ProcessExecutionError as error:
        diagnostic = (error.stderr or b"").decode(errors="replace")
        detail = f"{' '.join(command)} failed: {error}"
        if diagnostic.strip():
            detail = f"{detail}\n{diagnostic.strip()}"
        raise SetupFailure(detail) from error
    except DomainError as error:
        raise SetupFailure(str(error)) from error
    except (OSError, ValueError) as error:
        raise SetupFailure(f"Could not run {' '.join(command)}: {error}.") from error
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode(errors="replace")
    if output == "human" and (stderr or stdout):
        text = stderr or stdout
        sys.stderr.write(text if text.endswith("\n") else f"{text}\n")
    exit_code = getattr(result.process.termination, "exit_code", None)
    if exit_code != 0:
        detail = (stderr or stdout or f"Process exited with code {exit_code}.").strip()
        raise SetupFailure(detail)
    return stdout.strip()


def _command_environment(
    environment: Mapping[str, str],
) -> tuple[tuple[str, ...], dict[str, str]]:
    names = set(UPDATE_ENVIRONMENT_ALLOWLIST) | {
        name for name in environment if name.startswith(("UV_", "PIP_", "PIPX_"))
    }
    unsafe = sorted(
        name
        for name in names
        if name.startswith("UV_") and is_dangerous_environment_name(name) and name in environment
    )
    if unsafe:
        raise SetupFailure(
            "CLI update cannot forward uv credential environment variables "
            f"({', '.join(unsafe)}). Update this install manually using its authenticated "
            "package environment."
        )
    overrides = {name: environment[name] for name in names if name in environment}
    return tuple(sorted(names)), overrides


def _distribution_is_editable() -> bool | None:
    """Treat unreadable or malformed metadata as unknown, never a managed install."""
    try:
        dist = importlib.metadata.distribution(PACKAGE_NAME)
        raw = dist.read_text("direct_url.json")
        if raw is None:
            # read_text also suppresses PermissionError and IsADirectoryError.
            # Only a confirmed missing entry beside this wheel's METADATA is safe.
            metadata = [
                entry.locate()
                for entry in dist.files or ()
                if entry.name == "METADATA" and entry.parent.name.endswith(".dist-info")
            ]
            if len(metadata) != 1 or not isinstance(metadata[0], Path) or not metadata[0].is_file():
                return None
            try:
                metadata[0].with_name("direct_url.json").lstat()
            except FileNotFoundError:
                return False
            return None
        data = json.loads(raw, object_pairs_hook=unique_json_object)
    except importlib.metadata.PackageNotFoundError:
        return False
    except (OSError, ValueError, TypeError, RecursionError, csv.Error):
        return None
    if not isinstance(data, dict):
        return None
    info = data.get("dir_info", {})
    if not isinstance(info, dict):
        return None
    editable = info.get("editable", False)
    return editable if isinstance(editable, bool) else None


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
    extras: tuple[str, ...] | None = None
    with_requirements: list[str] = []
    for item in items:
        requirement = _uv_requirement(item)
        if requirement is None:
            return None
        if canonicalize_name(requirement.name) == PACKAGE_NAME:
            if extras is not None:
                return None
            extras = tuple(sorted(requirement.extras))
        else:
            with_requirements.append(str(requirement))
    if extras is None:
        return None
    python = tool.get("python")
    python_value = python if isinstance(python, str) and python else None
    launcher = _entrypoint_executable(tool.get("entrypoints"))
    executable = launcher or _console_script(prefix)
    if executable is None:
        return None
    return CliInstallation(
        manager="uv-tool",
        root=prefix,
        executable=executable,
        extras=extras,
        with_requirements=tuple(with_requirements),
        python=python_value,
        bin_dir=None if launcher is None else launcher.parent,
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
    python_value = _pipx_python(prefix, payload)
    launcher = _pipx_executable(main)
    executable = launcher or _console_script(prefix)
    if executable is None:
        return None
    return CliInstallation(
        manager="pipx",
        root=prefix,
        executable=executable,
        extras=tuple(sorted(requirement.extras)),
        python=python_value,
        bin_dir=None if launcher is None else launcher.parent,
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


def _user_python_tag() -> str:
    return f"Python{sys.version_info.major}{sys.version_info.minor}"


def _user_site_from_base(user_base: Path, platform: str) -> Path:
    if platform == "win32":
        return user_base / _user_python_tag() / "site-packages"
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return user_base / "lib" / version / "site-packages"


def _user_script_directory(user_base: Path, platform: str) -> Path:
    if platform == "win32":
        return user_base / _user_python_tag() / "Scripts"
    return user_base / "bin"


def _pipx_python(prefix: Path, payload: Mapping[str, object]) -> str | None:
    executable = payload.get("python_executable")
    if isinstance(executable, str) and executable:
        path = Path(executable)
        if path.is_absolute() or len(path.parts) > 1:
            return executable
    for directory in (prefix / "bin", prefix / "Scripts"):
        for name in ("python", "python3", "python.exe"):
            candidate = directory / name
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def _user_site_packages(environment: Mapping[str, str], platform: str) -> Path | None:
    configured = environment.get("PYTHONUSERBASE")
    if configured:
        return _user_site_from_base(Path(configured), platform).resolve()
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
    windows = (platform or sys.platform) == "win32"
    names = (f"{PACKAGE_NAME}.exe", PACKAGE_NAME) if windows else (PACKAGE_NAME,)
    directories = [prefix / ("Scripts" if windows else "bin")]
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
            directories.append(_user_script_directory(Path(user_base), platform or sys.platform))
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _recorded_path(location: str) -> Path:
    """Keep the public launcher path; do not resolve a symlink into the environment."""

    return Path(location)


def _entrypoint_executable(entrypoints: object) -> Path | None:
    if not isinstance(entrypoints, list):
        return None
    for item in entrypoints:
        if not isinstance(item, dict) or item.get("name") != PACKAGE_NAME:
            continue
        location = item.get("install-path")
        if isinstance(location, str) and location:
            return _recorded_path(location)
    return None


def _pipx_executable(main: Mapping[str, object]) -> Path | None:
    paths = main.get("app_paths")
    if isinstance(paths, list):
        for location in paths:
            if isinstance(location, str) and Path(location).name.startswith(PACKAGE_NAME):
                return _recorded_path(location)
    if isinstance(paths, dict):
        location = paths.get(PACKAGE_NAME)
        if isinstance(location, str):
            return _recorded_path(location)
        if isinstance(location, dict) and isinstance(location.get("app_path"), str):
            return _recorded_path(str(location["app_path"]))
    return None


def _uv_requirement(item: object) -> Requirement | None:
    """Read legacy strings and structured index requirements without losing source data."""
    if isinstance(item, str):
        text = item
    elif isinstance(item, dict) and item.keys() <= {"name", "extras", "specifier"}:
        name = item.get("name")
        extras = item.get("extras", [])
        specifier = item.get("specifier", "")
        if not isinstance(name, str) or not isinstance(specifier, str):
            return None
        if not isinstance(extras, list) or not all(isinstance(e, str) and e for e in extras):
            return None
        suffix = f"[{','.join(extras)}]" if extras else ""
        text = f"{name}{suffix}{specifier}"
    else:
        return None
    try:
        requirement = Requirement(text)
    except ValueError:
        return None
    if requirement.url is not None or requirement.marker is not None:
        return None
    if isinstance(item, dict) and (
        requirement.name != item["name"] or requirement.extras != set(item.get("extras", []))
    ):
        return None
    return requirement
