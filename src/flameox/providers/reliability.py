from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from flameox.filesystem import open_binary
from flameox.observations import (
    MAX_OBSERVATION_EVENT_BYTES,
    bounded_observation_value,
    validate_observation_label,
)
from flameox.providers import pytest_session
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.pytest_attempts import TestAttempts

_MAX_LINE_BYTES = 64 * 1024
_FIXTURE_OUTCOMES = {
    "setup": {"passed", "failed", "skipped", "xfailed"},
    "teardown": {"observed", "incomplete"},
}


@dataclass(slots=True)
class _PendingSubtests:
    first_index: int
    failed: bool = False


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("event contains a non-finite number")
    return number


class ReliabilityProvider:
    """Bounded projections for explicit pytest and semantic-observation streams."""

    def analyze(
        self, operation: str, path: Path, format_name: str, *, max_rows: int
    ) -> ProviderAnalysis:
        if format_name == "pytest":
            if operation == "inspect_pytest_fixtures":
                return self._pytest_fixtures(path, max_rows=max_rows)
            return self._pytest(path, max_rows=max_rows)
        if format_name == "observations":
            return self._observations(path, max_rows=max_rows)
        raise ProviderFailure(
            "UNSUPPORTED_FORMAT", f"Unsupported reliability format: {format_name}"
        )

    def _pytest_fixtures(self, path: Path, *, max_rows: int) -> ProviderAnalysis:
        invocations: dict[str, dict[str, Any]] = {}
        state: pytest_session.SessionState = pytest_session.Running.ACTIVE
        teardown_failures: set[tuple[str, str]] = set()
        for index, event in self._pytest_events(path):
            state = pytest_session.observe(state, event)
            event_name = event["event"]
            if (
                event_name == "test_phase"
                and event.get("phase") == "teardown"
                and event.get("outcome") == "failed"
                and event.get("worker_id") is not None
            ):
                teardown_failures.add((event["worker_id"], event["nodeid"]))
                continue
            if event_name != "fixture_phase":
                continue
            required = ("fixture", "scope", "phase", "outcome", "worker_id", "invocation_id")
            if not all(isinstance(event.get(field), str) for field in required):
                raise ProviderFailure("DECODE_FAILURE", "Fixture event fields are invalid")
            duration = event.get("duration_ns")
            if duration is not None and (
                not isinstance(duration, int) or isinstance(duration, bool) or duration < 0
            ):
                raise ProviderFailure("DECODE_FAILURE", "Fixture duration is invalid")
            invocation_id = str(event["invocation_id"])
            invocation = invocations.setdefault(
                invocation_id,
                {
                    "index": index,
                    "fixture": str(event["fixture"]),
                    "scope": str(event["scope"]),
                    "worker_id": str(event["worker_id"]),
                    "nodeid": str(event.get("nodeid") or ""),
                    "setup_duration_ns": None,
                    "teardown_duration_ns": None,
                    "setup_outcome": None,
                    "teardown_outcome": None,
                },
            )
            if any(
                invocation[field] != str(event.get(field) or "")
                for field in ("fixture", "scope", "worker_id", "nodeid")
            ):
                raise ProviderFailure("DECODE_FAILURE", "Fixture invocation identity changed")
            phase = str(event["phase"])
            if event["outcome"] not in _FIXTURE_OUTCOMES.get(phase, set()):
                raise ProviderFailure("DECODE_FAILURE", "Fixture phase or outcome is invalid")
            if (
                invocation["teardown_outcome"] is not None
                or invocation[f"{phase}_outcome"] is not None
            ):
                raise ProviderFailure(
                    "DECODE_FAILURE", "Fixture phases are repeated or out of order"
                )
            invocation[f"{phase}_duration_ns"] = duration
            invocation[f"{phase}_outcome"] = str(event["outcome"])

        failed_teardown_workers = {worker for worker, _nodeid in teardown_failures}
        aggregate_values: dict[tuple[str, str], dict[str, Any]] = {}
        worker_work: dict[str, int] = defaultdict(int)
        invocation_rows: list[dict[str, Any]] = []
        for invocation_id, invocation in invocations.items():
            setup_duration = invocation["setup_duration_ns"]
            teardown_duration = invocation["teardown_duration_ns"]
            known_work = sum(
                value for value in (setup_duration, teardown_duration) if isinstance(value, int)
            )
            worker_work[str(invocation["worker_id"])] += known_work
            may_include_failed_teardown = bool(teardown_failures) and (
                (str(invocation["worker_id"]), str(invocation["nodeid"])) in teardown_failures
                or (
                    str(invocation["scope"]) != "function"
                    and str(invocation["worker_id"]) in failed_teardown_workers
                )
            )
            complete = (
                isinstance(setup_duration, int)
                and isinstance(teardown_duration, int)
                and invocation["teardown_outcome"] == "observed"
                and not may_include_failed_teardown
            )
            invocation_rows.append(
                {
                    "row_kind": "fixture_invocation",
                    "invocation_id": invocation_id,
                    **invocation,
                    "known_work_ns": known_work,
                    "teardown_failure_reported": may_include_failed_teardown,
                    "complete": complete,
                }
            )
            key = (str(invocation["fixture"]), str(invocation["scope"]))
            aggregate = aggregate_values.setdefault(
                key,
                {
                    "invocation_count": 0,
                    "workers": set(),
                    "setup_work_ns": 0,
                    "teardown_work_ns": 0,
                    "incomplete_invocation_count": 0,
                },
            )
            aggregate["invocation_count"] += 1
            aggregate["workers"].add(str(invocation["worker_id"]))
            aggregate["setup_work_ns"] += setup_duration if isinstance(setup_duration, int) else 0
            aggregate["teardown_work_ns"] += (
                teardown_duration if isinstance(teardown_duration, int) else 0
            )
            aggregate["incomplete_invocation_count"] += int(not complete)
        aggregate_rows = [
            {
                "row_kind": "fixture_aggregate",
                "fixture": fixture,
                "scope": scope,
                "invocation_count": values["invocation_count"],
                "worker_count": len(values["workers"]),
                "setup_work_ns": values["setup_work_ns"],
                "teardown_work_ns": values["teardown_work_ns"],
                "known_work_ns": values["setup_work_ns"] + values["teardown_work_ns"],
                "incomplete_invocation_count": values["incomplete_invocation_count"],
            }
            for (fixture, scope), values in aggregate_values.items()
        ]
        aggregate_rows.sort(key=lambda row: (-int(row["known_work_ns"]), str(row["fixture"])))
        invocation_rows.sort(
            key=lambda row: (-int(row["known_work_ns"]), str(row["invocation_id"]))
        )
        rows = [*aggregate_rows, *invocation_rows]
        incomplete_count = sum(not bool(row["complete"]) for row in invocation_rows)
        metrics: dict[str, Any] = {
            **pytest_session.completion_metrics(state),
            "fixture_count": len(aggregate_rows),
            "invocation_count": len(invocation_rows),
            "worker_count": len(worker_work),
            "incomplete_invocation_count": incomplete_count,
            "teardown_failure_count": len(teardown_failures),
            "summed_fixture_work_ns": sum(worker_work.values()),
            "max_worker_fixture_work_ns": max(worker_work.values(), default=0),
        }
        return ProviderAnalysis(
            provider_id="pytest",
            provider_version="event-stream-v2",
            blocks=[
                {
                    "type": "metrics",
                    "values": metrics,
                },
                {"type": "table", "rows": rows[:max_rows]},
            ],
            rows_observed=len(rows),
            complete=len(rows) <= max_rows,
            limitations=[
                "Summed fixture work can overlap across xdist workers and is not wall-clock "
                "critical-path duration.",
                "max_worker_fixture_work_ns is accumulated known work on one worker, not a "
                "critical-path measurement.",
                "Interrupted runs retain incomplete fixture invocations instead of treating "
                "missing finalizers as zero duration.",
                "Pytest reports teardown failures per test rather than per fixture; affected "
                "function fixtures and broader-scope fixtures on that worker remain incomplete.",
            ],
        )

    def _pytest(self, path: Path, *, max_rows: int) -> ProviderAnalysis:
        collected: set[str] = set()
        executions: dict[tuple[str | None, str], TestAttempts] = {}
        collection_errors: list[dict[str, Any]] = []
        global_failures: list[dict[str, Any]] = []
        state: pytest_session.SessionState = pytest_session.Running.ACTIVE
        for index, event in self._pytest_events(path):
            state = pytest_session.observe(state, event)
            event_name = event["event"]
            if event_name == "test_collected":
                collected.add(event["nodeid"])
            elif event_name in ("test_phase", "subtest"):
                identity = (event.get("worker_id"), event["nodeid"])
                if identity not in executions:
                    executions[identity] = TestAttempts(index)
                if event_name == "subtest":
                    executions[identity].unfinished_subtest(event["outcome"])
                else:
                    executions[identity].observe(event["phase"], event["outcome"])
            elif event_name == "collection_error":
                collection_errors.append(
                    {
                        "index": index,
                        "nodeid": event["nodeid"],
                        "classification": "errored",
                        "failing_phase": "collection",
                        **(
                            {"worker_id": event["worker_id"]}
                            if event.get("worker_id") is not None
                            else {}
                        ),
                        "phase_outcomes": {"collection": str(event.get("outcome", "failed"))},
                    }
                )
            elif event_name in {"interrupted", "internal_error"}:
                global_failures.append(
                    {"index": index, "classification": str(event_name), "nodeid": None}
                )
        unexecuted = collected.difference(nodeid for _, nodeid in executions)
        outcomes = {"passed": 0, "failed": 0, "skipped": 0, "errored": len(collection_errors)}
        diagnostic_rows: list[dict[str, Any]] = []
        retried = flaky = 0
        for (worker, nodeid), execution in executions.items():
            row = execution.outcome_row(nodeid)
            classification = row["classification"]
            outcomes["passed" if classification == "flaky" else classification] += 1
            retried += execution.retry_count
            flaky += int(classification == "flaky")
            if classification in {"failed", "errored", "flaky"}:
                if worker is not None:
                    row["worker_id"] = worker
                diagnostic_rows.append(row)
        if retried:
            outcomes.update(retried=retried, flaky=flaky)
        diagnostic_rows.extend(global_failures)
        diagnostic_rows.extend(collection_errors)
        diagnostic_rows.extend(
            {
                "index": None,
                "nodeid": nodeid,
                "classification": "unexecuted",
                "failing_phase": None,
                "phase_outcomes": {},
            }
            for nodeid in sorted(unexecuted)
        )
        priority = {
            "errored": 0,
            "failed": 1,
            "internal_error": 2,
            "interrupted": 3,
            "flaky": 4,
            "unexecuted": 5,
        }
        diagnostic_rows.sort(
            key=lambda row: (
                priority[str(row["classification"])],
                str(row.get("nodeid") or ""),
                str(row.get("worker_id") or ""),
            )
        )
        metrics: dict[str, Any] = {
            **pytest_session.completion_metrics(state),
            "collected": len(collected),
            "executed": len(executions),
            "unexecuted": len(unexecuted),
            **outcomes,
        }
        return ProviderAnalysis(
            provider_id="pytest",
            provider_version="event-stream-v1",
            blocks=[
                {
                    "type": "metrics",
                    "values": metrics,
                },
                {"type": "table", "rows": diagnostic_rows[:max_rows]},
            ],
            rows_observed=len(diagnostic_rows),
            complete=len(diagnostic_rows) <= max_rows,
            limitations=[
                "Rows contain failure, error, interruption, and unexecuted identities; passing "
                "and skipped identities remain summarized in metrics.",
                "Failure tracebacks remain in the native pytest artifact and are not projected.",
                "Collection counts logical test IDs; execution counts distinguish workers. "
                "Unexecuted IDs were not observed on any worker; replica coverage is unknown.",
            ],
        )

    def _observations(self, path: Path, *, max_rows: int) -> ProviderAnalysis:
        rows: list[dict[str, Any]] = []
        observed = 0
        for index, event in self._events(path, max_line_bytes=MAX_OBSERVATION_EVENT_BYTES):
            if set(event) != {"name", "phase", "monotonic_ns", "values"}:
                raise ProviderFailure(
                    "DECODE_FAILURE", "Observation fields differ from the SDK contract"
                )
            if (
                not isinstance(event["name"], str)
                or not isinstance(event["monotonic_ns"], int)
                or isinstance(event["monotonic_ns"], bool)
                or (event["phase"] is not None and not isinstance(event["phase"], str))
                or not isinstance(event["values"], dict)
            ):
                raise ProviderFailure("DECODE_FAILURE", "Observation field types are invalid")
            try:
                validate_observation_label(event["name"])
                if event["phase"] is not None:
                    validate_observation_label(event["phase"])
                values = bounded_observation_value(event["values"])
            except ValueError as error:
                raise ProviderFailure(
                    "DECODE_FAILURE", "Observation fields exceed the SDK contract"
                ) from error
            observed += 1
            if len(rows) < max_rows:
                rows.append(
                    {
                        "index": index,
                        "name": event["name"],
                        "phase": event["phase"],
                        "monotonic_ns": event["monotonic_ns"],
                        "values": values,
                    }
                )
        return ProviderAnalysis(
            provider_id="flameox-sdk-observations",
            provider_version="1",
            blocks=[
                {"type": "metrics", "values": {"observation_count": observed}},
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed <= len(rows),
            limitations=["Observation values are caller-authored semantic evidence."],
        )

    def _pytest_events(self, path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
        pending: dict[tuple[str | None, str], _PendingSubtests] = {}
        for index, event in self._events(path):
            kind = event.get("event")
            if not isinstance(kind, str):
                raise ProviderFailure("DECODE_FAILURE", "Pytest event name must be text")
            if kind in ("test_collected", "collection_error", "test_phase", "subtest"):
                worker = event.get("worker_id")
                if not isinstance(event.get("nodeid"), str) or (
                    worker is not None and not isinstance(worker, str)
                ):
                    raise ProviderFailure("DECODE_FAILURE", "Pytest report identity is invalid")
            if kind == "subtest" and (
                event.get("phase") != "call"
                or event.get("outcome") not in ("passed", "failed", "skipped")
            ):
                raise ProviderFailure("DECODE_FAILURE", "Pytest subtest report is invalid")
            if kind == "test_phase" and (
                event.get("phase") not in TestAttempts.phase_order
                or event.get("outcome") not in ("passed", "failed", "skipped", "rerun")
            ):
                raise ProviderFailure("DECODE_FAILURE", "Pytest phase or outcome is invalid")
            if kind == "subtest":
                identity = (event.get("worker_id"), event["nodeid"])
                group = pending.setdefault(identity, _PendingSubtests(index))
                group.failed |= event["outcome"] == "failed"
                continue
            if kind == "test_phase":
                # Pytest labels every subreport "call", including during fixture setup
                # and teardown. The next parent report identifies its actual phase.
                enclosing = pending.pop((event.get("worker_id"), event["nodeid"]), None)
                if enclosing is not None and enclosing.failed and event["outcome"] != "rerun":
                    event = {**event, "outcome": "failed"}
            yield index, event
        for (worker, nodeid), group in pending.items():
            outcome = "failed" if group.failed else "incomplete"
            yield (
                group.first_index,
                {"event": "subtest", "worker_id": worker, "nodeid": nodeid, "outcome": outcome},
            )

    @staticmethod
    def _events(
        path: Path, *, max_line_bytes: int = _MAX_LINE_BYTES
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        try:
            with open_binary(path) as stream:
                lines = iter(partial(stream.readline, max_line_bytes + 1), b"")
                for index, raw in enumerate(lines):
                    if len(raw) > max_line_bytes:
                        raise ValueError("event line exceeds its byte bound")
                    if not raw.strip():
                        continue
                    event = json.loads(
                        raw,
                        parse_float=_finite_float,
                        parse_constant=_finite_float,
                    )
                    if not isinstance(event, dict):
                        raise ValueError("event must be an object")
                    yield index, event
        except (OSError, ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "Event stream is invalid") from error
