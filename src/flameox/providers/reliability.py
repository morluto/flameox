from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

from flameox.canonical import finite_json_float, unique_json_object
from flameox.observations import (
    MAX_OBSERVATION_EVENT_BYTES,
    bounded_observation_value,
    validate_observation_label,
)
from flameox.providers import pytest_session
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.providers.pytest_attempts import TestAttempts
from flameox.providers.pytest_fixtures import FixtureInvocation, Setup, observe_fixture_phase
from flameox.source_files import NativeSource

_MAX_LINE_BYTES = 64 * 1024


@dataclass(slots=True)
class _PendingSubtests:
    first_index: int
    failed: bool = False


class ReliabilityProvider:
    """Bounded projections for explicit pytest and semantic-observation streams."""

    def analyze(self, operation: str, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        if source.format == "pytest":
            if operation == "inspect_pytest_fixtures":
                return self._pytest_fixtures(source, max_rows=max_rows)
            return self._pytest(source, max_rows=max_rows)
        if source.format == "observations":
            return self._observations(source, max_rows=max_rows)
        raise ProviderFailure(
            "UNSUPPORTED_FORMAT", f"Unsupported reliability format: {source.format}"
        )

    def _pytest_fixtures(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        invocations: dict[str, FixtureInvocation] = {}
        state: pytest_session.SessionState = pytest_session.Running.ACTIVE
        teardown_failures: set[tuple[str, str]] = set()
        for index, event in self._pytest_events(source):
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
            observe_fixture_phase(index, event, invocations)

        failed_teardown_workers = {worker for worker, _nodeid in teardown_failures}
        aggregate_values: dict[tuple[str, str], dict[str, Any]] = {}
        worker_work: dict[str, int] = defaultdict(int)
        invocation_rows: list[dict[str, Any]] = []
        for invocation_id, invocation in invocations.items():
            identity = invocation.identity
            setup: Setup | None
            if isinstance(invocation.phases, Setup):
                setup, teardown = invocation.phases, None
            else:
                setup, teardown = invocation.phases.setup, invocation.phases
            setup_duration = setup.duration_ns if setup else None
            teardown_duration = teardown.duration_ns if teardown else None
            known_work = (setup_duration or 0) + (teardown_duration or 0)
            worker_work[identity.worker_id] += known_work
            may_include_failed_teardown = (
                identity.worker_id,
                identity.nodeid,
            ) in teardown_failures or (
                identity.scope != "function" and identity.worker_id in failed_teardown_workers
            )
            complete = (
                setup_duration is not None
                and teardown_duration is not None
                and not may_include_failed_teardown
            )
            invocation_rows.append(
                {
                    "row_kind": "fixture_invocation",
                    "invocation_id": invocation_id,
                    "index": invocation.index,
                    **identity._asdict(),
                    "setup_outcome": setup.outcome if setup else None,
                    "teardown_outcome": teardown.outcome if teardown else None,
                    "setup_duration_ns": setup_duration,
                    "teardown_duration_ns": teardown_duration,
                    "known_work_ns": known_work,
                    "teardown_failure_reported": may_include_failed_teardown,
                    "complete": complete,
                }
            )
            key = (identity.fixture, identity.scope)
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
            aggregate["workers"].add(identity.worker_id)
            aggregate["setup_work_ns"] += setup_duration or 0
            aggregate["teardown_work_ns"] += teardown_duration or 0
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

    def _pytest(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        collected: set[str] = set()
        executions: dict[tuple[str | None, str], TestAttempts] = {}
        collection_errors: list[dict[str, Any]] = []
        global_failures: list[dict[str, Any]] = []
        state: pytest_session.SessionState = pytest_session.Running.ACTIVE
        for index, event in self._pytest_events(source):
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

    def _observations(self, source: NativeSource, *, max_rows: int) -> ProviderAnalysis:
        rows: list[dict[str, Any]] = []
        observed = 0
        for index, event in self._events(source, max_line_bytes=MAX_OBSERVATION_EVENT_BYTES):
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

    def _pytest_events(self, source: NativeSource) -> Iterator[tuple[int, dict[str, Any]]]:
        pending: dict[tuple[str | None, str], _PendingSubtests] = {}
        for index, event in self._events(source):
            kind = event.get("event")
            if not isinstance(kind, str):
                raise ProviderFailure("DECODE_FAILURE", "Pytest event name must be text")
            if kind in ("test_collected", "collection_error", "test_phase", "subtest"):
                nodeid, worker = event.get("nodeid"), event.get("worker_id")
                if not isinstance(nodeid, str) or (
                    worker is not None and not isinstance(worker, str)
                ):
                    raise ProviderFailure("DECODE_FAILURE", "Pytest report identity is invalid")
                try:
                    nodeid.encode("utf-8")
                    if worker is not None:
                        worker.encode("utf-8")
                except UnicodeEncodeError as error:
                    raise ProviderFailure(
                        "DECODE_FAILURE", "Pytest report identity is invalid"
                    ) from error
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
        source: NativeSource, *, max_line_bytes: int = _MAX_LINE_BYTES
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        try:
            with source.open_verified() as stream:
                lines = iter(partial(stream.readline, max_line_bytes + 1), b"")
                for index, raw in enumerate(lines):
                    if len(raw) > max_line_bytes:
                        raise ValueError("event line exceeds its byte bound")
                    if not raw.strip():
                        continue
                    event = json.loads(
                        raw,
                        object_pairs_hook=unique_json_object,
                        parse_float=finite_json_float,
                        parse_constant=finite_json_float,
                    )
                    if not isinstance(event, dict):
                        raise ValueError("event must be an object")
                    yield index, event
        except (OSError, ValueError, RecursionError) as error:
            raise ProviderFailure("DECODE_FAILURE", "Event stream is invalid") from error
