"""Ordered test attempts for one pytest worker and test identity."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from flameox.providers.contracts import ProviderFailure

_PHASES = ("setup", "call", "teardown")
_FAILURES = {"failed", "rerun"}


@dataclass
class TestAttempts:
    first_index: int
    attempts: list[dict[str, str]] = field(default_factory=list)

    def observe(self, phase: str, outcome: str) -> None:
        if phase not in _PHASES:
            raise ProviderFailure("DECODE_FAILURE", "Test phase is invalid")
        if not self.attempts or _PHASES.index(phase) <= _PHASES.index(
            next(reversed(self.attempts[-1]))
        ):
            self.attempts.append({})
        self.attempts[-1][phase] = outcome

    def outcome_row(self, nodeid: str) -> dict[str, Any]:
        final = self.attempts[-1]
        failing_phase = next(
            (phase for phase in ("setup", "teardown", "call") if final.get(phase) in _FAILURES),
            None,
        )
        if failing_phase is not None:
            classification = "failed" if failing_phase == "call" else "errored"
        elif "skipped" in final.values():
            classification = "skipped"
        elif final.get("call") == "passed":
            failing_phase = next(
                (
                    phase
                    for attempt in self.attempts[:-1]
                    for phase, outcome in attempt.items()
                    if outcome in _FAILURES
                ),
                None,
            )
            classification = "flaky" if failing_phase is not None else "passed"
        else:
            classification = "errored"

        row: dict[str, Any] = {
            "index": self.first_index,
            "nodeid": nodeid,
            "classification": classification,
            "failing_phase": failing_phase,
            "phase_outcomes": final,
        }
        if len(self.attempts) > 1:
            history: dict[str, list[str]] = defaultdict(list)
            for attempt in self.attempts:
                for phase, outcome in attempt.items():
                    history[phase].append(outcome)
            row["phase_attempts"] = dict(history)
        return row
