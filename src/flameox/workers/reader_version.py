from __future__ import annotations

import importlib.metadata
from typing import Annotated

from packaging.version import Version
from pydantic import AfterValidator, Field, TypeAdapter

from flameox.runtime_errors import DomainError, ErrorCode


def _validate_version(value: str) -> str:
    Version(value)
    return value


type ReaderVersion = Annotated[
    str, Field(min_length=1, max_length=100), AfterValidator(_validate_version)
]

_VERSION_HEADER = TypeAdapter(tuple[ReaderVersion])


def require_reader_version(distribution: str, *, extra: str) -> str:
    """Admit exactly one usable installed version before loading a reader."""
    try:
        fields = importlib.metadata.metadata(distribution).get_all("Version")
        (version,) = _VERSION_HEADER.validate_python(fields)
    except (importlib.metadata.PackageNotFoundError, ValueError) as error:
        raise DomainError(
            ErrorCode.UNAVAILABLE_CAPABILITY,
            f"{distribution} needs valid installed reader metadata. Install or repair "
            f"Flameox's {extra} extra with `uv sync --extra {extra}`.",
        ) from error
    except OSError as error:
        raise DomainError(
            ErrorCode.IO_FAILURE, f"Could not read {distribution} reader metadata."
        ) from error
    return version
