from __future__ import annotations

import os
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

_ALLOW_MISSING = getattr(os.path, "ALLOW_MISSING", None)


def absolute_environment_directory(name: str, default: Path) -> Path:
    configured = Path(os.environ.get(name, ""))
    return configured if configured.is_absolute() else default


def default_data_directory() -> Path:
    """Return the user-owned Flameox data directory without creating it."""

    configured = os.environ.get("FLAMEOX_DATA_DIR")
    if configured:
        return Path(configured).expanduser().absolute()
    if os.name == "nt":
        base = absolute_environment_directory("LOCALAPPDATA", Path.home() / "AppData" / "Local")
        return base / "flameox"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "flameox"
    base = absolute_environment_directory("XDG_DATA_HOME", Path.home() / ".local" / "share")
    return base / "flameox"


def resolve_parent_traversal(path: Path) -> Path:
    """Resolve through the last parent step, keeping any trailing components."""
    if ".." not in path.parts:
        return path
    trailing: list[str] = []
    while path.name != "..":
        trailing.append(path.name)
        path = path.parent
    # Check the native prefix before realpath can fold traversal through a file.
    if not path.is_dir():
        raise NotADirectoryError(str(path))
    return path.resolve(strict=True).joinpath(*reversed(trailing))


def resolve_allowing_missing(path: Path) -> Path:
    """Resolve a path while allowing absent components and surfacing lookup failures."""
    if _ALLOW_MISSING is not None:
        return Path(os.path.realpath(path, strict=_ALLOW_MISSING))

    # Older Python 3.12 patch releases lack ALLOW_MISSING. Check both spellings
    # because permissive resolution can fold away a missing component before '..'.
    try:
        return path.resolve(strict=True)
    except FileNotFoundError:
        resolved = path.resolve()
        try:
            return resolved.resolve(strict=True)
        except FileNotFoundError:
            return resolved


def normalized_relative_path(value: str) -> str:
    # POSIX can represent raw filename bytes that the evidence manifest cannot encode.
    value.encode("utf-8")
    path = PurePosixPath(value)
    if (
        PureWindowsPath(value).anchor
        or "\\" in value
        or "\x00" in value
        or ".." in path.parts
        or not path.parts
        or path.as_posix() != value
    ):
        raise ValueError("Expected a normalized relative POSIX path")
    return value
