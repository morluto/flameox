"""Shared identity and completion rules for pytest event streams."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from flameox.providers.contracts import ProviderFailure


def identity_text(value: object) -> str:
    """Validate identities before aggregation can hide them outside the returned rows."""
    if not isinstance(value, str):
        raise ProviderFailure("DECODE_FAILURE", "Pytest report identity is invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ProviderFailure("DECODE_FAILURE", "Pytest report identity is invalid") from error
    return value


class Running(Enum):
    ACTIVE = auto()


@dataclass(frozen=True, slots=True)
class Finished:
    exit_status: int | None


@dataclass(frozen=True, slots=True)
class Interrupted:
    exit_status: int | None


type SessionState = Running | Finished | Interrupted


def observe(state: SessionState, event: dict[str, Any]) -> SessionState:
    kind = event.get("event")
    if kind not in ("run_finished", "interrupted", "internal_error"):
        return state
    status = None if isinstance(state, Running) else state.exit_status
    if kind != "run_finished":
        return Interrupted(status)
    reported = event.get("exitstatus")
    if type(reported) is int:
        status = reported
    return Interrupted(status) if isinstance(state, Interrupted) else Finished(status)


def completion_metrics(state: SessionState) -> dict[str, Any]:
    if isinstance(state, Running):
        return {"completion": "incomplete"}
    failed = state.exit_status not in (None, 0)
    return {
        "completion": "interrupted"
        if isinstance(state, Interrupted)
        else "failed"
        if failed
        else "complete",
        **({"exit_status": state.exit_status} if failed else {}),
    }
