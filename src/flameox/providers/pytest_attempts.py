"""Ordered test attempts for one pytest worker and test identity."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

_FAILURES = {"failed", "rerun"}


class TestAttempts:
    """A repeated or earlier phase starts a new attempt for this worker and test."""

    phase_order = ("setup", "call", "teardown")

    def __init__(self, first_index: int) -> None:
        self.first_index = first_index
        self._reports: list[tuple[str, str]] = []
        self._attempt_start = 0
        self.retry_count = 0
        self._awaiting_parent_call = False

    def observe(self, phase: str, outcome: str, *, subtest: bool) -> None:
        if self._awaiting_parent_call and phase == "call":
            # Native subreports arrive before the enclosing call report. A failed
            # subtest survives even when pytest reports a passed parent call.
            previous = self._reports[-1][1]
            if outcome == "rerun" or (
                previous != "failed" and (not subtest or outcome == "failed")
            ):
                self._reports[-1] = (phase, outcome)
        else:
            if self._reports and self.phase_order.index(phase) <= self.phase_order.index(
                self._reports[-1][0]
            ):
                self._attempt_start = len(self._reports)
                self.retry_count += 1
            # Successful subreports alone do not establish that the call finished.
            self._reports.append(
                (phase, "incomplete" if subtest and outcome != "failed" else outcome)
            )
        self._awaiting_parent_call = subtest

    def outcome_row(self, nodeid: str) -> dict[str, Any]:
        final = dict(self._reports[self._attempt_start :])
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
                (phase for phase, outcome in self._reports if outcome in _FAILURES),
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
        if self.retry_count:
            history: dict[str, list[str]] = defaultdict(list)
            for phase, outcome in self._reports:
                history[phase].append(outcome)
            row["phase_attempts"] = dict(history)
        return row
