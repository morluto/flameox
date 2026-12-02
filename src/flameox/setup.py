from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import MutableMapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any, Literal, Never

import json5
import tomlkit
from packaging.requirements import Requirement
from packaging.version import Version
from tomlkit.exceptions import TOMLKitError
from tomlkit.items import InlineTable

from flameox import __version__
from flameox.atomic import (
    PublicationBusy,
    PublicationDirectoryChanged,
    PublicationStagingChanged,
    atomic_write_text,
    lock_publication_directory,
)
from flameox.canonical import unique_json_object
from flameox.client_json import update_mcp_entry
from flameox.command_binding import ExecutableResolver
from flameox.environment_policy import is_valid_environment_entry
from flameox.execution import ExecutionRequest, SubprocessBroker
from flameox.filesystem import BoundedFileSystem
from flameox.installation import verify_releases
from flameox.paths import (
    absolute_environment_directory,
    resolve_allowing_missing,
    resolve_parent_traversal,
)
from flameox.providers.availability import MANAGED_PROVIDER_EXTRAS
from flameox.providers.environment import (
    DEFAULT_PREPARATION_TIMEOUT_SECONDS,
    MAX_PREPARATION_TIMEOUT_SECONDS,
    UVX_RELEASE_PREFIX,
    ProviderActivation,
    ProviderPreparation,
    ReleaseMatch,
    SetupFailure,
    active_provider_status,
    external_provider_requirements,
    mcp_launcher,
)
from flameox.runtime_contracts import RequestLimits
from flameox.runtime_errors import DomainError

PATH_CLI_PROBE_TIMEOUT_SECONDS = 5


class SetupClient(StrEnum):
    CLAUDE = "claude"
    CURSOR = "cursor"
    OPENCODE = "opencode"
    CODEX = "codex"
    GEMINI = "gemini"
    ANTIGRAVITY = "antigravity"
    CLAUDE_DESKTOP = "claude_desktop"
    COPILOT_CLI = "copilot_cli"
    VSCODE = "vscode"
    WINDSURF = "windsurf"
    DEVIN = "devin"
    QWEN_CODE = "qwen_code"
    KIMI = "kimi"
    DROID = "droid"
    QODER = "qoder"
    TRAE = "trae"
    CODEBUDDY = "codebuddy"
    WORKBUDDY = "workbuddy"
    COMMANDCODE = "commandcode"
    GROK_BUILD = "grok_build"

    @property
    def is_toml(self) -> bool:
        return self in (SetupClient.CODEX, SetupClient.GROK_BUILD)

    @property
    def is_jsonc(self) -> bool:
        """Whether the client's own loader accepts comments and trailing commas."""
        return self in (SetupClient.OPENCODE, SetupClient.VSCODE, SetupClient.COMMANDCODE)

    def decode_configuration(self, source: str) -> Any:
        if self.is_toml:
            return tomlkit.parse(source)
        if self.is_jsonc:
            return json5.loads(source, allow_duplicate_keys=False)
        return json.loads(
            source, object_pairs_hook=unique_json_object, parse_constant=_reject_json_constant
        )

    @property
    def server_section(self) -> str:
        if self.is_toml:
            return "mcp_servers"
        if self is SetupClient.VSCODE:
            return "servers"
        return "mcp" if self is SetupClient.OPENCODE else "mcpServers"

    @property
    def display_name(self) -> str:
        return {
            SetupClient.CLAUDE: "Claude Code",
            SetupClient.CURSOR: "Cursor",
            SetupClient.OPENCODE: "OpenCode",
            SetupClient.CODEX: "Codex",
            SetupClient.GEMINI: "Gemini CLI",
            SetupClient.ANTIGRAVITY: "Google Antigravity",
            SetupClient.CLAUDE_DESKTOP: "Claude Desktop",
            SetupClient.COPILOT_CLI: "GitHub Copilot",
            SetupClient.VSCODE: "VS Code (Local harness)",
            SetupClient.WINDSURF: "Windsurf",
            SetupClient.DEVIN: "Devin",
            SetupClient.QWEN_CODE: "Qwen Code",
            SetupClient.KIMI: "Kimi Code",
            SetupClient.DROID: "Factory Droid",
            SetupClient.QODER: "Qoder",
            SetupClient.TRAE: "Trae",
            SetupClient.CODEBUDDY: "CodeBuddy",
            SetupClient.WORKBUDDY: "WorkBuddy",
            SetupClient.COMMANDCODE: "Command Code",
            SetupClient.GROK_BUILD: "Grok Build",
        }[self]

    @property
    def launcher_fields(self) -> dict[str, object]:
        """Native transport fields that always accompany the launcher command."""
        if self in (SetupClient.COPILOT_CLI, SetupClient.VSCODE):
            return {"type": "stdio"}
        if self is SetupClient.COMMANDCODE:
            return {"transport": "stdio"}
        return {}

    @property
    def creation_defaults(self) -> dict[str, object]:
        """Fields written only to a new registration, so later edits by the user survive."""
        if self is SetupClient.COPILOT_CLI:
            return {"tools": ["*"]}
        if self is SetupClient.COMMANDCODE:
            return {"enabled": True}
        return {}

    def config_path(self, home: Path) -> Path:
        claude_home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or home)
        codex_home = Path(os.environ.get("CODEX_HOME") or home / ".codex")
        gemini_home = Path(os.environ.get("GEMINI_CLI_HOME") or home)
        opencode_home = Path(
            os.environ.get("OPENCODE_CONFIG_DIR")
            or absolute_environment_directory("XDG_CONFIG_HOME", home / ".config") / "opencode"
        )
        return {
            SetupClient.CLAUDE: lambda: claude_home / ".claude.json",
            SetupClient.CURSOR: lambda: home / ".cursor" / "mcp.json",
            SetupClient.OPENCODE: lambda: opencode_home / "opencode.jsonc",
            SetupClient.CODEX: lambda: codex_home / "config.toml",
            SetupClient.GEMINI: lambda: gemini_home / ".gemini" / "settings.json",
            SetupClient.ANTIGRAVITY: lambda: home / ".gemini" / "config" / "mcp_config.json",
            SetupClient.CLAUDE_DESKTOP: lambda: (
                _claude_desktop_directory(home) / "claude_desktop_config.json"
            ),
            SetupClient.COPILOT_CLI: lambda: _copilot_directory(home) / "mcp-config.json",
            SetupClient.VSCODE: lambda: _vscode_user_directory(home) / "mcp.json",
            SetupClient.WINDSURF: lambda: _devin_directory(home) / "mcp_config.json",
            SetupClient.DEVIN: lambda: _devin_directory(home) / "mcp_config.json",
            SetupClient.QWEN_CODE: lambda: _qwen_directory(home) / "settings.json",
            SetupClient.KIMI: lambda: _kimi_directory(home) / "mcp.json",
            SetupClient.DROID: lambda: _factory_directory(home) / "mcp.json",
            SetupClient.QODER: lambda: _qoder_directory(home) / "settings.json",
            SetupClient.TRAE: lambda: _trae_user_directory(home) / "mcp.json",
            SetupClient.CODEBUDDY: lambda: home / ".codebuddy" / "mcp.json",
            SetupClient.WORKBUDDY: lambda: home / ".workbuddy" / "mcp.json",
            SetupClient.COMMANDCODE: lambda: home / ".commandcode" / "mcp.json",
            SetupClient.GROK_BUILD: lambda: _grok_directory(home) / "config.toml",
        }[self]()

    def detection_markers(self, home: Path) -> tuple[Path, ...]:
        """Directories or files whose presence shows the client is installed."""
        path = self.active_config_path(home)
        match self:
            case SetupClient.ANTIGRAVITY:
                return (home / ".agent", home / ".gemini" / "antigravity", path)
            case SetupClient.CLAUDE:
                return (Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / ".claude"), path)
            case SetupClient.CURSOR:
                return (home / ".cursor", path)
            case SetupClient.COPILOT_CLI:
                return (_copilot_directory(home), _vscode_user_directory(home), path)
            case SetupClient.WINDSURF:
                codeium = home / ".codeium"
                return (codeium / "windsurf", codeium / "windsurf-next", path)
            case _:
                return (path.parent, path)

    def is_detected(self, home: Path) -> bool:
        try:
            return any(marker.exists() for marker in self.detection_markers(home))
        except SetupFailure:
            # An MSIX-packaged Claude Desktop is installed even though its file is unreachable.
            if self is SetupClient.CLAUDE_DESKTOP:
                return True
            raise
        except OSError as error:
            raise SetupFailure(
                f"Could not inspect {self.display_name} configuration: {error.filename or home}"
            ) from error

    def active_config_path(self, home: Path) -> Path:
        if self is SetupClient.CLAUDE_DESKTOP:
            _require_unpackaged_claude_desktop(home)
        try:
            if (
                self is SetupClient.OPENCODE
                and not os.environ.get("OPENCODE_CONFIG_DIR")
                and os.environ.get("OPENCODE_CONFIG")
            ):
                return resolve_parent_traversal(Path(os.environ["OPENCODE_CONFIG"]).absolute())
            path = resolve_parent_traversal(self.config_path(home).absolute())
            if self is not SetupClient.OPENCODE:
                return path
            names: tuple[str, ...] = ("opencode.jsonc", "opencode.json")
            if not os.environ.get("OPENCODE_CONFIG_DIR"):
                names += ("config.json",)
            for name in names:
                candidate = path.with_name(name)
                try:
                    candidate.lstat()
                except FileNotFoundError:
                    continue
                return candidate
            return path
        except (OSError, ValueError, RuntimeError) as error:
            path = getattr(error, "filename", None) or home
            raise SetupFailure(
                f"Could not inspect {self.display_name} configuration: {path}"
            ) from error


SETUP_CLIENTS = tuple(SetupClient)

# Client names that other agent installers use for the same harness.
_SETUP_CLIENT_ALIASES = {
    "claude_code": SetupClient.CLAUDE,
    "gemini_cli": SetupClient.GEMINI,
    "github-copilot": SetupClient.COPILOT_CLI,
    "vscode_local": SetupClient.VSCODE,
}

# Fields that mark a registration as a remote server, and the transport members that must
# name a local launcher when present, for clients that share the stdio launcher shape.
_REMOTE_ENTRY_FIELDS: dict[SetupClient, tuple[tuple[str, ...], tuple[str, ...]]] = {
    SetupClient.CLAUDE_DESKTOP: ((), ("type",)),
    SetupClient.COPILOT_CLI: (("url",), ("type",)),
    SetupClient.VSCODE: (("url",), ("type", "transport")),
    SetupClient.WINDSURF: (("serverUrl", "url"), ("type", "transport")),
    SetupClient.DEVIN: (("serverUrl", "url"), ("type", "transport")),
    SetupClient.QWEN_CODE: (("httpUrl", "url"), ("type",)),
    SetupClient.KIMI: (("url",), ("type", "transport")),
    SetupClient.DROID: (("url",), ("type",)),
    SetupClient.QODER: (("url", "qoder_url", "tcp"), ("type",)),
    SetupClient.TRAE: (("url",), ("type",)),
    SetupClient.CODEBUDDY: (("url", "serverUrl", "httpUrl"), ("type",)),
    SetupClient.WORKBUDDY: (("url", "serverUrl", "httpUrl"), ("type",)),
    SetupClient.COMMANDCODE: (("url",), ("type", "transport")),
    SetupClient.GROK_BUILD: (("url",), ()),
}
_LOCAL_TRANSPORTS = frozenset({"stdio", "local"})


def _roaming_app_data(home: Path) -> Path:
    return absolute_environment_directory("APPDATA", home / "AppData" / "Roaming")


def _xdg_config_home(home: Path) -> Path:
    return absolute_environment_directory("XDG_CONFIG_HOME", home / ".config")


def _editor_user_directory(home: Path, product: str) -> Path:
    """Return a VS Code-style product's per-user data directory."""
    if sys.platform == "win32":
        return _roaming_app_data(home) / product / "User"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / product / "User"
    return _xdg_config_home(home) / product / "User"


def _vscode_user_directory(home: Path) -> Path:
    portable = Path(os.environ.get("VSCODE_PORTABLE", ""))
    if portable.is_absolute():
        return portable / "user-data" / "User"
    appdata = Path(os.environ.get("VSCODE_APPDATA", ""))
    if appdata.is_absolute():
        return appdata / "Code" / "User"
    return _editor_user_directory(home, "Code")


def _trae_user_directory(home: Path) -> Path:
    return _editor_user_directory(home, "Trae")


def _claude_desktop_directory(home: Path) -> Path:
    if sys.platform == "win32":
        return _roaming_app_data(home) / "Claude"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Claude"
    return _xdg_config_home(home) / "Claude"


def _claude_desktop_is_packaged(home: Path) -> bool:
    if sys.platform != "win32":
        return False
    packages = (
        absolute_environment_directory("LOCALAPPDATA", home / "AppData" / "Local") / "Packages"
    )
    try:
        names = [entry.name for entry in packages.iterdir()]
    except FileNotFoundError:
        return False
    except OSError as error:
        raise SetupFailure(
            f"Could not inspect Claude Desktop packages: {error.filename or packages}"
        ) from error
    return any(name.startswith(("Claude_", "AnthropicPBC.Claude_")) for name in names)


def _require_unpackaged_claude_desktop(home: Path) -> None:
    """Refuse Windows MSIX installs, which read a package-private copy of the file."""
    if _claude_desktop_is_packaged(home):
        raise SetupFailure(
            "Claude Desktop is installed as an MSIX package, which reads a package-private "
            "copy of claude_desktop_config.json that Flameox setup does not locate. "
            "Add the server there by hand with Claude Desktop closed."
        )


def _copilot_directory(home: Path) -> Path:
    return Path(os.environ.get("COPILOT_HOME") or home / ".copilot")


def _devin_directory(home: Path) -> Path:
    # Windsurf Cascade reads the same user MCP file as Devin.
    if sys.platform == "win32":
        return _roaming_app_data(home) / "devin"
    return _xdg_config_home(home) / "devin"


def _qwen_directory(home: Path) -> Path:
    override = os.environ.get("QWEN_HOME")
    if not override:
        return home / ".qwen"
    if override == "~":
        return home
    if override.startswith(("~/", "~\\")):
        return home / override[2:]
    return Path(override).absolute()


def _kimi_directory(home: Path) -> Path:
    return Path(os.environ.get("KIMI_CODE_HOME") or home / ".kimi-code")


def _factory_directory(home: Path) -> Path:
    return Path(os.environ.get("FACTORY_HOME_OVERRIDE") or home) / ".factory"


def _qoder_directory(home: Path) -> Path:
    return Path(os.environ.get("QODER_CONFIG_DIR") or home / ".qoder")


def _grok_directory(home: Path) -> Path:
    return Path(os.environ.get("GROK_HOME") or home / ".grok")


@dataclass(frozen=True, slots=True)
class _ClientConfigurationLocation:
    home: Path
    path: Path
    destination: Path

    @classmethod
    def select(cls, client: SetupClient, home: Path) -> _ClientConfigurationLocation:
        try:
            home = home.absolute()
            path = client.active_config_path(home)
            destination = resolve_allowing_missing(path.parent) / path.name
        except SetupFailure:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise SetupFailure(
                f"Could not inspect {client.display_name} configuration directory: {home}"
            ) from error
        return cls(home, path, destination)

    def require_current(self, client: SetupClient) -> None:
        if self.select(client, self.home) != self:
            raise SetupFailure(
                f"{client.display_name} configuration location changed during setup: {self.path}"
            )


@dataclass(frozen=True, slots=True)
class ClientSetupPlan:
    client: SetupClient
    location: _ClientConfigurationLocation
    action: Literal["create", "update", "already_current"]
    detected: bool
    original: str | None
    content: str

    @property
    def path(self) -> Path:
        return self.location.path

    @property
    def release_environment(self) -> tuple[Requirement, dict[str, str]]:
        document = _parse_client_configuration(self.client, self.path, self.content)
        _, section = _registration_section(self.client, document, self.path)
        entry = section.get("flameox")
        if not isinstance(entry, MutableMapping):
            raise SetupFailure(f"Missing Flameox registration in {self.path}")
        command = _entry_command(self.client, entry)
        return _installed_launcher_requirement(command, self.path), _client_environment(
            self.client, self.path, entry
        )


@dataclass(frozen=True, slots=True)
class ClientSetupResult:
    client: SetupClient
    path: Path
    action: Literal["created", "updated", "already_current"]


@dataclass(frozen=True, slots=True)
class ClientUpdatePlan:
    setup: ClientSetupPlan
    previous_version: str
    requirement: str
    environment: dict[str, str]


@dataclass(frozen=True, slots=True)
class ClientInstallation:
    client: SetupClient
    location: _ClientConfigurationLocation
    original: str
    document: MutableMapping[str, Any]
    command_line: list[str]
    requirement: Requirement
    environment: dict[str, str]

    @property
    def path(self) -> Path:
        return self.location.path

    @property
    def version(self) -> str:
        return str(Version(next(iter(self.requirement.specifier)).version))

    def plan_update(self, version: str) -> ClientUpdatePlan:
        extras = f"[{','.join(sorted(self.requirement.extras))}]" if self.requirement.extras else ""
        target = Version(version)
        pin_index = len(UVX_RELEASE_PREFIX)
        requirement = (
            self.command_line[pin_index]
            if Version(self.version) == target
            else f"flameox{extras}=={target}"
        )
        updated = [*self.command_line]
        updated[pin_index] = requirement
        action: Literal["update", "already_current"] = (
            "already_current" if updated == self.command_line else "update"
        )
        if action == "already_current":
            content = self.original
        elif self.client.is_toml:
            document = deepcopy(self.document)
            args = document[self.client.server_section]["flameox"]["args"]
            args[pin_index - 1] = requirement
            content = tomlkit.dumps(document)
        else:
            fields: dict[str, object] = (
                {"command": updated}
                if self.client is SetupClient.OPENCODE
                else {"args": updated[1:]}
            )
            section_path, _ = _registration_section(self.client, self.document, self.path)
            content = update_mcp_entry(
                self.original, section_path, fields, self.client.decode_configuration
            )
        return ClientUpdatePlan(
            ClientSetupPlan(self.client, self.location, action, True, self.original, content),
            self.version,
            requirement,
            self.environment,
        )


@dataclass(frozen=True, slots=True)
class CliVersionAdvisory:
    executable: str
    cli_version: str
    mcp_version: str

    @property
    def message(self) -> str:
        return (
            f"Direct CLI commands use Flameox {self.cli_version} at {self.executable}, while the "
            f"configured MCP launcher uses {self.mcp_version}. Manage that CLI separately if "
            "you want the versions aligned."
        )


def path_cli_version_advisory() -> CliVersionAdvisory | None:
    """Return a non-fatal advisory when the PATH CLI differs from this release."""

    try:
        binding = ExecutableResolver().require_host_tool(
            "flameox", cwd=Path.cwd(), environment=dict(os.environ)
        )
        with tempfile.TemporaryDirectory(prefix="flameox-version-") as directory:
            scratch = Path(directory).resolve()
            result = SubprocessBroker().run_sync(
                ExecutionRequest(
                    argv=(str(binding.invocation_path), "--version"),
                    executable_binding=binding,
                    cwd=scratch,
                    allowed_working_roots=(scratch,),
                    timeout_seconds=PATH_CLI_PROBE_TIMEOUT_SECONDS,
                    max_output_bytes=4096,
                )
            )
    except (OSError, DomainError):
        return None
    if getattr(result.process.termination, "exit_code", None) != 0:
        return None
    version = result.stdout.decode(errors="replace").strip()
    if ReleaseMatch.for_running_release(version) is not ReleaseMatch.DIFFERENT:
        return None
    return CliVersionAdvisory(str(binding.invocation_path), version, __version__)


def default_setup_clients(home: Path | None = None) -> list[SetupClient]:
    """Return the clients that `--all` and an unfiltered update can address.

    A Windows MSIX Claude Desktop keeps its file in package-private storage that setup cannot
    locate. Naming it explicitly reports that; the defaults leave it out so it cannot block
    the clients that setup can manage.
    """

    root = home or Path.home()
    return [
        client
        for client in SETUP_CLIENTS
        if not (client is SetupClient.CLAUDE_DESKTOP and _claude_desktop_is_packaged(root))
    ]


def parse_setup_clients(values: list[str]) -> list[SetupClient]:
    clients: list[SetupClient] = []
    for value in values:
        try:
            client = _SETUP_CLIENT_ALIASES.get(value) or SetupClient(value)
        except ValueError as error:
            supported = ", ".join(item.value for item in SETUP_CLIENTS)
            raise SetupFailure(f"Unknown client {value!r}; choose one of: {supported}") from error
        if client not in clients:
            clients.append(client)
    return clients


def detect_setup_clients(home: Path | None = None) -> list[SetupClient]:
    root = home or Path.home()
    return [client for client in SETUP_CLIENTS if client.is_detected(root)]


def _registration_section(
    client: SetupClient, document: MutableMapping[str, Any], path: Path
) -> tuple[tuple[str, ...], MutableMapping[str, Any]]:
    name = client.server_section
    section = document.get(name, {})
    if not isinstance(section, MutableMapping):
        raise SetupFailure(
            f"{client.display_name} configuration {name!r} must be an object: {path}"
        )
    section_path: tuple[str, ...] = (name,)
    if client is SetupClient.OPENCODE and "servers" in section:
        servers = section["servers"]
        if not isinstance(servers, MutableMapping):
            raise SetupFailure(f"OpenCode configuration 'mcp.servers' must be an object: {path}")
        # In v1 a server could itself be named "servers".
        legacy_entry = servers.get("type") in ("local", "remote") or isinstance(
            servers.get("enabled"), bool
        )
        if not legacy_entry:
            if "flameox" in section and "flameox" in servers:
                raise SetupFailure(f"Flameox is registered in both OpenCode MCP sections: {path}")
            if "flameox" not in section:
                section_path, section = (name, "servers"), servers
    entry = section.get("flameox")
    if isinstance(entry, MutableMapping) and _uses_remote_transport(client, entry):
        raise SetupFailure(
            f"The {client.display_name} Flameox registration contains HTTP transport settings "
            f"in {path}. "
            "Move or remove that registration before configuring the local stdio launcher."
        )
    return section_path, section


def _read_configuration(path: Path) -> str:
    with (
        BoundedFileSystem((path.parent,)).open_regular(path) as descriptor,
        os.fdopen(descriptor, "r", encoding="utf-8", newline="", closefd=False) as stream,
    ):
        return stream.read()


def _read_client_configuration(
    client: SetupClient, path: Path
) -> tuple[str | None, MutableMapping[str, Any]]:
    try:
        if path.is_symlink():
            raise SetupFailure(f"Refusing to replace symbolic-link client configuration: {path}")
        if not path.exists():
            return None, tomlkit.document() if client.is_toml else {}
        source = _read_configuration(path)
    except (OSError, UnicodeError, DomainError) as error:
        raise SetupFailure(f"Could not read {client.display_name} configuration: {path}") from error
    return source, _parse_client_configuration(client, path, source)


def _reject_json_constant(token: str) -> Never:
    raise ValueError(f"{token} is not a JSON number")


def _parse_client_configuration(
    client: SetupClient, path: Path, source: str
) -> MutableMapping[str, Any]:
    try:
        document = client.decode_configuration(source)
    except (ValueError, RecursionError, TOMLKitError) as error:
        raise SetupFailure(f"Could not read {client.display_name} configuration: {path}") from error
    if not isinstance(document, MutableMapping):
        raise SetupFailure(
            f"{client.display_name} configuration must contain a JSON object: {path}"
        )
    return document


def _uses_remote_transport(client: SetupClient, entry: MutableMapping[str, Any]) -> bool:
    if client is SetupClient.CODEX:
        return not {
            "url",
            "http_headers",
            "env_http_headers",
            "bearer_token",
            "bearer_token_env_var",
            "oauth_resource",
        }.isdisjoint(entry)
    if client is SetupClient.OPENCODE:
        return entry.get("type") == "remote" or "url" in entry
    if client is SetupClient.CURSOR:
        return "url" in entry
    if client is SetupClient.ANTIGRAVITY:
        return "url" in entry or "serverUrl" in entry
    if client is SetupClient.GEMINI and ("url" in entry or "httpUrl" in entry):
        return True
    if client in _REMOTE_ENTRY_FIELDS:
        fields, transports = _REMOTE_ENTRY_FIELDS[client]
        return any(field in entry for field in fields) or any(
            field in entry
            and not (isinstance(entry[field], str) and entry[field].lower() in _LOCAL_TRANSPORTS)
            for field in transports
        )
    return entry.get("type") in ("http", "sse")


def _environment_text(value: str) -> str:
    # JSON5 can return an escaped supplementary character as two UTF-16 code units.
    return value.encode("utf-16-le", errors="surrogatepass").decode("utf-16-le")


def _client_environment(client: SetupClient, path: Path, entry: Any) -> dict[str, str]:
    environment_key = "environment" if client is SetupClient.OPENCODE else "env"
    environment = entry.get(environment_key, {})
    message = f"Invalid Flameox environment in {path}; repair it before preparation."
    if not isinstance(environment, MutableMapping):
        raise SetupFailure(message)
    normalized: dict[str, str] = {}
    for key, value in environment.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise SetupFailure(message)
        try:
            key, value = _environment_text(key), _environment_text(value)
        except UnicodeError:
            raise SetupFailure(message) from None
        if key in normalized or not is_valid_environment_entry(key, value):
            raise SetupFailure(message)
        normalized[key] = value
    return normalized


def _json_plan(
    client: SetupClient,
    path: Path,
    command: str,
    args: list[str],
) -> tuple[str | None, str, Literal["create", "update", "already_current"]]:
    source, document = _read_client_configuration(client, path)
    section_path, section = _registration_section(client, document, path)
    existing = section.get("flameox")
    entry: dict[str, object]
    if client is SetupClient.OPENCODE:
        entry = {"type": "local", "command": [command, *args]}
        if len(section_path) == 1:
            entry["enabled"] = True
        elif isinstance(existing, dict) and "disabled" in existing:
            entry["disabled"] = False
    else:
        entry = {**client.launcher_fields, "command": command, "args": args}
    if isinstance(existing, dict):
        _client_environment(client, path, existing)
        if all(
            type(existing.get(key)) is type(value) and existing[key] == value
            for key, value in entry.items()
        ):
            return source, source or "", "already_current"
    if existing is None:
        entry = {**entry, **client.creation_defaults}
    action: Literal["create", "update"] = "update" if existing is not None else "create"
    if source is None:
        content = (
            json.dumps({client.server_section: {"flameox": entry}}, indent=2, sort_keys=True) + "\n"
        )
    else:
        content = update_mcp_entry(source, section_path, entry, client.decode_configuration)
    return source, content, action


def _toml_plan(
    client: SetupClient,
    path: Path,
    command: str,
    args: list[str],
) -> tuple[str | None, str, Literal["create", "update", "already_current"]]:
    source, document = _read_client_configuration(client, path)
    _, servers = _registration_section(client, document, path)
    if "mcp_servers" not in document:
        servers = tomlkit.table()
        document["mcp_servers"] = servers
    entry = servers.get("flameox")
    expected = {"command": command, "args": args}
    if entry is not None:
        if isinstance(entry, MutableMapping):
            _client_environment(client, path, entry)
            if all(entry.get(key) == value for key, value in expected.items()):
                return source, source or "", "already_current"
        action: Literal["create", "update", "already_current"] = "update"
    else:
        action = "create"
    if not isinstance(entry, MutableMapping):
        entry = tomlkit.inline_table() if isinstance(servers, InlineTable) else tomlkit.table()
        servers["flameox"] = entry
    if entry.get("command") != command:
        entry["command"] = command
    existing_args = entry.get("args")
    if isinstance(existing_args, list) and len(existing_args) == len(args):
        for index, value in enumerate(args):
            if existing_args[index] != value:
                existing_args[index] = value
    else:
        entry["args"] = args
    return source, tomlkit.dumps(document), action


type _WriteDestination = str | tuple[int, int] | tuple[int, int, str]
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _client_write_destination(path: Path) -> _WriteDestination:
    destination = resolve_allowing_missing(path)
    try:
        info = destination.stat()
    except FileNotFoundError:
        pass
    else:
        # One directory entry may have multiple spellings on this filesystem.
        # Different hard links, however, are replaced independently.
        if info.st_nlink == 1:
            return info.st_dev, info.st_ino
    if sys.platform == "darwin":
        parent = next(directory for directory in destination.parents if directory.exists())
        # Darwin sys/unistd.h defines _PC_CASE_SENSITIVE; Python omits its name.
        try:
            case_sensitive = os.pathconf(parent, 11)
        except OSError:
            case_sensitive = -1
        suffix = destination.relative_to(parent).as_posix()
        if case_sensitive == 0:
            info = parent.stat()
            return info.st_dev, info.st_ino, suffix.translate(_ASCII_LOWER)
    return str(destination)


def client_configuration_writes(plans: list[ClientSetupPlan]) -> list[ClientSetupPlan]:
    """Group client registrations by their atomic replacement destination."""
    writes: dict[_WriteDestination, ClientSetupPlan] = {}
    required_directories: dict[_WriteDestination, Path] = {}
    for plan in plans:
        if plan.action == "already_current":
            continue
        try:
            key = _client_write_destination(plan.location.destination)
            for parent in plan.path.parents:
                if parent.is_dir():
                    break
                if parent.exists() or parent.is_symlink():
                    raise SetupFailure(
                        f"Client configuration {plan.path} needs a directory at {parent}."
                    )
                required_directories[_client_write_destination(parent)] = plan.path
        except SetupFailure:
            raise
        except NotADirectoryError as error:
            directory = error.filename or plan.path.parent
            raise SetupFailure(
                f"Client configuration {plan.path} needs a directory at {directory}."
            ) from error
        except (OSError, RuntimeError) as error:
            raise SetupFailure(f"Could not resolve client configuration: {plan.path}") from error
        previous = writes.setdefault(key, plan)
        if previous.content != plan.content:
            raise SetupFailure(
                f"{previous.client.display_name} and {plan.client.display_name} require "
                f"different changes to {plan.path}. Select one client at a time "
                "or use distinct configuration files."
            )
    for key, child in required_directories.items():
        if key in writes:
            raise SetupFailure(
                f"Client configuration {writes[key].path} is a required directory for {child}. "
                "Select configuration files in separate paths."
            )
    return list(writes.values())


def plan_client_setup(
    clients: list[SetupClient],
    providers: list[str],
    *,
    home: Path | None = None,
) -> list[ClientSetupPlan]:
    root = home or Path.home()
    command, launcher_args = mcp_launcher(providers)
    args = [*launcher_args, "mcp", "serve"]
    plans: list[ClientSetupPlan] = []
    for client in clients:
        location = _ClientConfigurationLocation.select(client, root)
        path = location.path
        if client.is_toml:
            original, content, action = _toml_plan(client, path, command, args)
        else:
            original, content, action = _json_plan(client, path, command, args)
        location.require_current(client)
        plans.append(
            ClientSetupPlan(client, location, action, client.is_detected(root), original, content)
        )
    client_configuration_writes(plans)
    return plans


def read_client_installations(
    clients: list[SetupClient], *, home: Path | None = None
) -> list[ClientInstallation]:
    """Read recognized launchers once; publication later checks the same snapshots."""
    root = home or Path.home()
    installations: list[ClientInstallation] = []
    for client in clients:
        location = _ClientConfigurationLocation.select(client, root)
        path = location.path
        original, document = _read_client_configuration(client, path)
        location.require_current(client)
        _, section = _registration_section(client, document, path)
        if "flameox" not in section:
            continue
        entry = section["flameox"]
        if not isinstance(entry, MutableMapping):
            raise SetupFailure(f"Unrecognized Flameox launcher in {path}; rerun setup.")
        command_line = _entry_command(client, entry)
        requirement = _installed_launcher_requirement(command_line, path)
        environment = _client_environment(client, path, entry)
        assert isinstance(command_line, list) and original is not None
        installations.append(
            ClientInstallation(
                client,
                location,
                original,
                document,
                command_line,
                requirement,
                environment,
            )
        )
    return installations


def _entry_command(client: SetupClient, entry: MutableMapping[str, Any]) -> object:
    if client is SetupClient.OPENCODE:
        return entry.get("command")
    args = entry.get("args")
    return [entry.get("command"), *args] if isinstance(args, list) else None


def _installed_launcher_requirement(command_line: object, path: Path) -> Requirement:
    message = f"Unrecognized Flameox launcher in {path}; update it manually or rerun setup."
    if not isinstance(command_line, list) or not all(isinstance(arg, str) for arg in command_line):
        raise SetupFailure(message)
    pin_index = len(UVX_RELEASE_PREFIX)
    if tuple(command_line[:pin_index]) != UVX_RELEASE_PREFIX:
        raise SetupFailure(message)
    match command_line[pin_index:]:
        case [pin, "flameox", "mcp", "serve", *options]:
            pass
        case _:
            raise SetupFailure(message)
    match options:
        case []:
            limits_json = None
        case ["--limits", value]:
            limits_json = value
        case [option] if option.startswith("--limits="):
            limits_json = option.removeprefix("--limits=")
        case _:
            raise SetupFailure(message)
    if limits_json is not None:
        try:
            RequestLimits.model_validate(
                json.loads(limits_json, object_pairs_hook=unique_json_object), strict=True
            )
        except (ValueError, RecursionError) as error:
            raise SetupFailure(f"Invalid --limits in the Flameox launcher in {path}.") from error
    try:
        requirement = Requirement(pin)
        pins = list(requirement.specifier)
        if (
            requirement.name != "flameox"
            or requirement.url
            or requirement.marker
            or len(pins) != 1
            or pins[0].operator != "=="
        ):
            raise SetupFailure(message)
        Version(pins[0].version)
    except ValueError as error:
        raise SetupFailure(message) from error
    return requirement


def _verify_client_original(plan: ClientSetupPlan) -> None:
    plan.location.require_current(plan.client)
    destination = plan.location.destination
    try:
        if destination.is_symlink():
            raise SetupFailure(
                f"Refusing to replace symbolic-link client configuration: {plan.path}"
            )
        current = _read_configuration(destination) if destination.exists() else None
    except (OSError, UnicodeError, DomainError) as error:
        raise SetupFailure(
            f"Could not read {plan.client.display_name} configuration: {plan.path}"
        ) from error
    if current != plan.original:
        raise SetupFailure(
            f"{plan.client.display_name} configuration changed during setup: {plan.path}"
        )


def _publish_client_configuration(plan: ClientSetupPlan) -> None:
    destination = plan.location.destination
    try:
        with lock_publication_directory(destination.parent) as publication:
            atomic_write_text(
                destination,
                plan.content,
                replace_existing=plan.original is not None,
                before_publish=partial(_verify_client_original, plan),
                publication=publication,
            )
    except PublicationBusy as error:
        raise SetupFailure(
            f"Another Flameox command is publishing in the configuration directory for "
            f"{plan.path}. Retry after it finishes."
        ) from error
    except PublicationDirectoryChanged as error:
        raise SetupFailure(
            f"{plan.client.display_name} configuration location changed during setup: {plan.path}"
        ) from error
    except PublicationStagingChanged as error:
        raise SetupFailure(
            f"Staged {plan.client.display_name} configuration changed during setup: {plan.path}"
        ) from error
    except FileExistsError as error:
        raise SetupFailure(
            f"{plan.client.display_name} configuration changed during setup: {plan.path}"
        ) from error


def apply_client_setup(plans: list[ClientSetupPlan]) -> list[ClientSetupResult]:
    writes = client_configuration_writes(plans)
    # Detect edits made during preparation before publishing the first client.
    for plan in plans:
        _verify_client_original(plan)
    for index, plan in enumerate(writes):
        try:
            _publish_client_configuration(plan)
        except SetupFailure as error:
            if index:
                raise SetupFailure(
                    f"{error}. Earlier selected clients may already have been updated; "
                    "restart or reconnect changed clients and retry the remaining update."
                ) from error
            raise
        except (OSError, UnicodeError, DomainError) as error:
            raise SetupFailure(
                f"Could not update {plan.client.display_name} configuration: {plan.path}. "
                "Selected clients may already have been configured; restart or reconnect "
                "changed clients and retry the remaining update."
            ) from error
    actions: dict[str, Literal["created", "updated", "already_current"]] = {
        "create": "created",
        "update": "updated",
        "already_current": "already_current",
    }
    return [ClientSetupResult(plan.client, plan.path, actions[plan.action]) for plan in plans]


def prepare_providers(
    plans: list[ClientSetupPlan],
    providers: list[str],
    timeout_seconds: int = DEFAULT_PREPARATION_TIMEOUT_SECONDS,
) -> ProviderPreparation:
    if not 1 <= timeout_seconds <= MAX_PREPARATION_TIMEOUT_SECONDS:
        raise SetupFailure(
            f"timeout_seconds must be between 1 and {MAX_PREPARATION_TIMEOUT_SECONDS}"
        )
    requested = list(dict.fromkeys(providers))
    external = external_provider_requirements(requested)
    managed = [item for item in requested if item in MANAGED_PROVIDER_EXTRAS]
    launcher_command, launcher_args = mcp_launcher(managed)
    server_args = [*launcher_args, "mcp", "serve"]
    preparation_command = [launcher_command, *launcher_args, "mcp", "inspect"]
    requirement = Requirement(launcher_args[launcher_args.index("--from") + 1])
    environments = []
    for plan in plans:
        planned_requirement, environment = plan.release_environment
        if planned_requirement != requirement:
            raise SetupFailure(
                f"Provider selection does not match the launcher planned for {plan.path}"
            )
        environments.append((str(planned_requirement), environment))
    verify_releases(environments, timeout_seconds=timeout_seconds)

    return ProviderPreparation(
        requested,
        managed,
        external,
        preparation_command,
        launcher_command,
        server_args,
        active_provider_status(managed) if managed else ProviderActivation.NOT_APPLICABLE,
    )
