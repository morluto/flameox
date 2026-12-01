from __future__ import annotations

import email
import importlib.metadata
from pathlib import Path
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


_METADATA_FILES = ("METADATA", "PKG-INFO", "")


def _metadata_text(distribution: importlib.metadata.Distribution) -> str | None:
    """Read core metadata without the standard library's PermissionError suppression."""
    root = getattr(distribution, "_path", None)
    if not isinstance(root, Path):
        # Non-filesystem finders keep their own lookup semantics.
        return next(
            (text for name in _METADATA_FILES if (text := distribution.read_text(name))), None
        )
    for name in _METADATA_FILES:
        try:
            return root.joinpath(name).read_text(encoding="utf-8")
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            continue  # Mirror the standard lookup order for absent metadata files.
    return None


def require_reader_version(distribution: str, *, extra: str) -> str:
    """Admit exactly one usable installed version before loading a reader."""
    try:
        text = _metadata_text(importlib.metadata.distribution(distribution))
        fields = None if text is None else email.message_from_string(text).get_all("Version")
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
