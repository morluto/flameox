from __future__ import annotations

from flameox.environment_policy import (
    is_valid_environment_entry,
    is_valid_filesystem_environment_entry,
)


def test_utf8_environment_entry_is_valid() -> None:
    assert is_valid_environment_entry("PATH", "/usr/bin")
    assert is_valid_filesystem_environment_entry("PATH", "/usr/bin")


def test_filesystem_encoded_path_is_rejected_as_utf8_but_accepted_as_inherited() -> None:
    value = "/opt/bin\udcff:/usr/bin"
    assert not is_valid_environment_entry("PATH", value)
    assert is_valid_filesystem_environment_entry("PATH", value)
