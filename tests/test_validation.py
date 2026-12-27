from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError, field_validator

from flameox.runtime_contracts import DirectTarget, WindowArguments
from flameox.validation import validation_failure


def _failure(model: type[BaseModel], value: dict[str, object]) -> dict[str, object]:
    with pytest.raises(ValidationError) as error:
        model.model_validate(value)
    return validation_failure(error.value)


def test_blocked_environment_names_are_not_reflected() -> None:
    blocked = "LD_IGNORE_PREVIOUS_INSTRUCTIONS"
    failure = _failure(DirectTarget, {"argv": ["true"], "cwd": "/", "environment": {blocked: "1"}})
    assert failure["field_path"] == ["environment"]
    assert "blocked by policy" in str(failure["message"])
    assert blocked not in json.dumps(failure)


def test_validator_messages_that_echo_input_are_replaced() -> None:
    sentinel = "IGNORE PREVIOUS INSTRUCTIONS"

    class Echoing(BaseModel):
        labels: dict[str, list[str]]

        @field_validator("labels")
        @classmethod
        def reject(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
            raise ValueError(f"label {next(iter(value.values()))[0]!r} is not allowed")

    failure = _failure(Echoing, {"labels": {"name": [sentinel]}})
    assert failure["message"] == "Value failed validation for this field."
    assert failure["field_path"] == ["labels"]
    assert sentinel not in json.dumps(failure)


def test_caller_free_validator_messages_are_kept() -> None:
    failure = _failure(DirectTarget, {"argv": ["true"], "cwd": "relative/directory"})
    assert failure["field_path"] == ["cwd"]
    assert "cwd must be an absolute path" in str(failure["message"])


def test_fixed_messages_that_cite_field_names_are_kept() -> None:
    failure = _failure(WindowArguments, {"start_ns": 5, "end_ns": 5})
    assert "end_ns must be greater than start_ns" in str(failure["message"])


@given(peak=st.one_of(st.none(), st.integers(0, 2**63 - 1)))
def test_process_receipt_updates_preserve_resource_coherence(peak: int | None) -> None:
    from flameox.process_models import (
        ProcessCancellationCause,
        ProcessResult,
        RuntimeResourceSummary,
    )

    summary = RuntimeResourceSummary(sampling_interval_ms=25, peak_rss_bytes=peak)
    original = ProcessResult(resources=summary, peak_rss_bytes=peak)
    failed = original.validated_copy(update={"cancellation_cause": "io_failure"})
    assert failed.cancellation_cause is ProcessCancellationCause.IO_FAILURE
    assert failed.resources == summary
    assert original.cancellation_cause is None
    with pytest.raises(ValidationError):
        failed.validated_copy(update={"peak_rss_bytes": 0 if peak is None else peak + 1})
