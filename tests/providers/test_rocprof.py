from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from flameox.mcp.request_contracts import capture_arguments
from flameox.providers.capture import build_capture_invocation
from flameox.runtime_contracts import OPERATION_BY_NAME, RocprofCaptureArguments


def test_rocprof_domain_defaults_agree_across_schema_admission_and_argv(tmp_path: Path) -> None:
    fields = (
        "hip_trace",
        "kernel_trace",
        "memory_copy_trace",
        "memory_allocation_trace",
        "scratch_memory_trace",
        "marker_trace",
    )
    model = capture_arguments(OPERATION_BY_NAME["summarize_trace"])
    validator = Draft202012Validator(model.model_json_schema())
    target = {"argv": ["workload"], "cwd": str(tmp_path)}
    for states in product((None, False, True), repeat=len(fields)):
        supplied = {
            field: value for field, value in zip(fields, states, strict=True) if value is not None
        }
        expected = {
            "--" + field.replace("_", "-")
            for field in fields
            if supplied.get(field, field == "kernel_trace")
        }
        request = {"target": target, "provider": {"kind": "rocprofv3", **supplied}}
        assert validator.is_valid(request) is bool(expected), supplied
        if not expected:
            with pytest.raises(ValidationError, match="at least one ROCprof trace domain"):
                model.model_validate(request, strict=True)
            continue
        selected = model.model_validate(request, strict=True)
        assert isinstance(selected.provider, RocprofCaptureArguments)
        invocation = build_capture_invocation(
            "rocprofv3",
            selected.target.argv,
            {},
            selected.provider,
            tmp_path,
            lambda _provider, name: name,
        )
        flags = [
            arg for arg in invocation.argv[: invocation.argv.index("--")] if arg.endswith("-trace")
        ]
        assert sorted(flags) == sorted(expected)
