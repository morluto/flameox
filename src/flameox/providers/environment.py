"""Provider environment contracts shared by CLI setup and live preparation."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from flameox import __version__
from flameox.providers.availability import (
    MANAGED_PROVIDER_EXTRAS,
    SYSTEM_PROVIDER_GUIDANCE,
    WORKLOAD_PROVIDER_GUIDANCE,
)

UVX_RELEASE_PREFIX = ("uvx", "--no-config", "--no-sources", "--python", "3.12", "--from")

DEFAULT_PREPARATION_TIMEOUT_SECONDS = 1_800
MAX_PREPARATION_TIMEOUT_SECONDS = 3_600


class SetupFailure(RuntimeError):
    pass


class ProviderSelectionFailure(SetupFailure):
    pass


@dataclass(frozen=True, slots=True)
class ExternalRequirement:
    provider_id: str
    guidance: str


class ReleaseMatch(StrEnum):
    SAME = "same"
    DIFFERENT = "different"
    UNKNOWN = "unknown"

    @classmethod
    def for_running_release(cls, version: str | None) -> ReleaseMatch:
        try:
            return cls.SAME if Version(version or "") == Version(__version__) else cls.DIFFERENT
        except ValueError:
            return cls.UNKNOWN


class ProviderActivation(StrEnum):
    READY = "ready"
    RESTART_REQUIRED = "restart_required"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"

    @property
    def reconnect_necessity(self) -> Literal["required", "conditional"] | None:
        if self is ProviderActivation.RESTART_REQUIRED:
            return "required"
        if self is ProviderActivation.UNKNOWN:
            return "conditional"
        return None


@dataclass(frozen=True, slots=True)
class ProviderPreparation:
    requested_providers: list[str]
    prepared_managed_providers: list[str]
    external_requirements: list[ExternalRequirement]
    preparation_command: list[str]
    launcher_command: str
    launcher_args: list[str]
    activation_status: ProviderActivation

    @property
    def preparation_status(self) -> Literal["prepared", "not_applicable"]:
        return "prepared" if self.prepared_managed_providers else "not_applicable"

    @property
    def restart_required(self) -> bool | None:
        necessity = self.activation_status.reconnect_necessity
        return None if necessity == "conditional" else necessity == "required"

    @property
    def workload_requirements(self) -> list[ExternalRequirement]:
        return [
            ExternalRequirement(provider, WORKLOAD_PROVIDER_GUIDANCE[provider])
            for provider in self.requested_providers
            if provider in WORKLOAD_PROVIDER_GUIDANCE
        ]


def active_provider_status(providers: list[str]) -> ProviderActivation:
    """Compare the active distribution against the complete requested release contract."""
    try:
        distribution = importlib.metadata.distribution("flameox")
        metadata = distribution.metadata
        if ReleaseMatch.for_running_release(metadata.get("Version")) is not ReleaseMatch.SAME:
            return ProviderActivation.UNKNOWN
        extras = {MANAGED_PROVIDER_EXTRAS[item] for item in providers}
        advertised = {canonicalize_name(name) for name in metadata.get_all("Provides-Extra") or []}
        if not extras.issubset(advertised):
            return ProviderActivation.UNKNOWN
        requirements = [Requirement(item) for item in distribution.requires or []]
        status = ProviderActivation.READY if requirements else ProviderActivation.UNKNOWN
        for requirement in requirements:
            if requirement.marker is not None and not any(
                requirement.marker.evaluate({"extra": extra}) for extra in extras | {""}
            ):
                continue
            try:
                dependency = importlib.metadata.distribution(requirement.name)
                version = Version(dependency.metadata.get("Version") or "")
            except importlib.metadata.PackageNotFoundError:
                return ProviderActivation.RESTART_REQUIRED
            except InvalidVersion:
                status = ProviderActivation.UNKNOWN
                continue
            if not requirement.specifier.contains(version, prereleases=True):
                return ProviderActivation.RESTART_REQUIRED
        return status
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return ProviderActivation.UNKNOWN


def _validate_providers(providers: list[str]) -> None:
    unknown = sorted(
        set(providers).difference(MANAGED_PROVIDER_EXTRAS).difference(SYSTEM_PROVIDER_GUIDANCE)
    )
    if unknown:
        supported = ", ".join(sorted(MANAGED_PROVIDER_EXTRAS | SYSTEM_PROVIDER_GUIDANCE))
        raise ProviderSelectionFailure(
            f"Unknown provider {unknown[0]!r}; choose one of: {supported}"
        )


def mcp_launcher(providers: list[str]) -> tuple[str, list[str]]:
    """Return a version-bound MCP launcher for client configuration."""

    _validate_providers(providers)
    extras = sorted(
        {
            MANAGED_PROVIDER_EXTRAS[provider]
            for provider in providers
            if provider in MANAGED_PROVIDER_EXTRAS
        }
    )
    extras_suffix = f"[{','.join(extras)}]" if extras else ""
    requirement = f"flameox{extras_suffix}=={__version__}"
    executable, *options = UVX_RELEASE_PREFIX
    return executable, [*options, requirement, "flameox"]


def external_provider_requirements(providers: list[str]) -> list[ExternalRequirement]:
    _validate_providers(providers)
    return [
        ExternalRequirement(provider, SYSTEM_PROVIDER_GUIDANCE[provider])
        for provider in dict.fromkeys(providers)
        if provider in SYSTEM_PROVIDER_GUIDANCE
    ]
