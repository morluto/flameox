"""The phase history of one pytest fixture invocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

from flameox.providers.contracts import ProviderFailure
from flameox.providers.pytest_session import identity_text


class FixtureIdentity(NamedTuple):
    fixture: str
    scope: str
    worker_id: str
    nodeid: str


@dataclass(frozen=True, slots=True)
class Setup:
    outcome: str
    duration_ns: int | None


@dataclass(frozen=True, slots=True)
class ObservedTeardown:
    setup: Setup | None
    duration_ns: int | None
    outcome: ClassVar[str] = "observed"


@dataclass(frozen=True, slots=True)
class IncompleteTeardown:
    setup: Setup | None
    duration_ns: ClassVar[None] = None
    outcome: ClassVar[str] = "incomplete"


type FixturePhases = Setup | ObservedTeardown | IncompleteTeardown


@dataclass(frozen=True, slots=True)
class FixtureInvocation:
    index: int
    identity: FixtureIdentity
    phases: FixturePhases


def observe_fixture_phase(
    index: int, event: dict[str, Any], invocations: dict[str, FixtureInvocation]
) -> None:
    key = identity_text(event.get("invocation_id"))
    nodeid = event.get("nodeid")
    identity = FixtureIdentity(
        identity_text(event.get("fixture")),
        identity_text(event.get("scope")),
        identity_text(event.get("worker_id")),
        "" if nodeid is None else identity_text(nodeid),
    )
    prior = invocations.get(key)
    if prior and prior.identity != identity:
        raise ProviderFailure("DECODE_FAILURE", "Fixture invocation identity changed")
    phase = event.get("phase")
    outcome = event.get("outcome")
    duration = event.get("duration_ns")
    if duration is not None and (type(duration) is not int or duration < 0):
        raise ProviderFailure("DECODE_FAILURE", "Fixture duration is invalid")
    setup = prior.phases if prior else None
    if setup is not None and (not isinstance(setup, Setup) or phase != "teardown"):
        raise ProviderFailure("DECODE_FAILURE", "Fixture phases are repeated or out of order")
    phases: FixturePhases
    if phase == "setup" and outcome in ("passed", "failed", "skipped", "xfailed"):
        phases = Setup(outcome, duration)
    elif phase == "teardown" and outcome == "observed":
        phases = ObservedTeardown(setup, duration)
    elif phase == "teardown" and outcome == "incomplete" and duration is None:
        phases = IncompleteTeardown(setup)
    else:
        raise ProviderFailure("DECODE_FAILURE", "Fixture phase or outcome is invalid")
    invocations[key] = FixtureInvocation(prior.index if prior else index, identity, phases)
