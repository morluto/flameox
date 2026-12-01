from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from flameox.command_binding import ExecutableResolver
from flameox.environment_policy import (
    is_valid_environment_entry,
    is_valid_filesystem_environment_entry,
)
from flameox.execution import ExecutionRequest, SubprocessBroker
from flameox.runtime_errors import DomainError, ErrorCode


def _request(tmp_path: Path, **overrides: object) -> ExecutionRequest:
    binding = ExecutableResolver().require_host_tool(sys.executable)
    values: dict[str, object] = {
        "argv": (sys.executable, "-c", "pass"),
        "executable_binding": binding,
        "cwd": tmp_path,
        "allowed_working_roots": (tmp_path,),
        "environment_allowlist": (),
        "timeout_seconds": 5,
        "max_output_bytes": 1_000,
    }
    values.update(overrides)
    return ExecutionRequest.model_validate(values)


def test_utf8_environment_entry_is_valid() -> None:
    assert is_valid_environment_entry("PATH", "/usr/bin")
    assert is_valid_filesystem_environment_entry("PATH", "/usr/bin")


def test_filesystem_encoded_path_is_rejected_as_utf8_but_accepted_as_inherited() -> None:
    value = "/opt/bin\udcff:/usr/bin"
    assert not is_valid_environment_entry("PATH", value)
    assert is_valid_filesystem_environment_entry("PATH", value)


def test_broker_preserves_filesystem_encoded_path_overrides(tmp_path: Path) -> None:
    search_path = os.pathsep.join((f"{tmp_path}{os.sep}bin\udcff", "/usr/bin"))
    request = _request(tmp_path, environment_overrides={"PATH": search_path})
    environment = SubprocessBroker()._build_environment(request)
    assert environment["PATH"] == search_path


def test_broker_still_rejects_nul_in_environment_overrides(tmp_path: Path) -> None:
    request = _request(tmp_path, environment_overrides={"PATH": "ok\x00bad"})
    with pytest.raises(DomainError) as error:
        SubprocessBroker()._build_environment(request)
    assert error.value.code == ErrorCode.INVALID_INPUT
