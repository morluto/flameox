"""Request-bound pytest plugin that emits bounded Flameox reliability events."""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any

pytest = importlib.import_module("pytest")

_MAX_TEXT = 4096
_MAX_EVENT_BYTES = 64 * 1024
# A fixture event contains four identity strings, including the worker in the invocation ID.
_MAX_IDENTITY_JSON_BYTES = 12 * 1024
_FIXTURE_INVOCATIONS = itertools.count(1)
_output_path: Path | None = None
_current_worker_id = "main"
_subtest_report_types: tuple[type, ...] = ()


def pytest_addoption(parser: Any) -> None:
    parser.addoption("--flameox-output", required=True, help="Flameox event stream path")


def pytest_configure(config: Any) -> None:
    global _current_worker_id, _output_path, _subtest_report_types
    plugin = config.pluginmanager.getplugin("subtests")
    _subtest_report_types = tuple(
        cls
        for cls in (getattr(pytest, "SubtestReport", None), getattr(plugin, "SubTestReport", None))
        if isinstance(cls, type)
    )
    _output_path = Path(str(config.getoption("--flameox-output")))
    _current_worker_id = _worker_id(config)


def _write(event: dict[str, Any]) -> None:
    if _output_path is None:
        raise pytest.UsageError("--flameox-output is required by the Flameox plugin")
    encoded = (json.dumps(event, separators=(",", ":"), sort_keys=True) + "\n").encode()
    if len(encoded) > _MAX_EVENT_BYTES:
        raise pytest.UsageError("Flameox pytest event exceeds 64 KiB")
    destination = _output_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, encoded)
    finally:
        os.close(descriptor)


def _text(value: object) -> str:
    return str(value)[:_MAX_TEXT]


def _identity(value: object) -> str:
    text = str(value)
    if len(text) <= _MAX_IDENTITY_JSON_BYTES // 12:
        return text
    prefix = text[:_MAX_TEXT]
    if len(text) <= _MAX_TEXT and len(json.dumps(prefix)) - 2 <= _MAX_IDENTITY_JSON_BYTES:
        return text
    suffix = f"...[sha256:{hashlib.sha256(text.encode(errors='surrogatepass')).hexdigest()}]"
    prefix = prefix[: _MAX_TEXT - len(suffix)]
    budget = _MAX_IDENTITY_JSON_BYTES - len(suffix)
    if len(json.dumps(prefix)) - 2 > budget:
        length = (
            bisect_right(
                range(len(prefix) + 1), budget, key=lambda n: len(json.dumps(prefix[:n])) - 2
            )
            - 1
        )
        prefix = prefix[:length]
    return prefix + suffix


def _worker_id(config: Any) -> str:
    worker_input = getattr(config, "workerinput", None)
    if isinstance(worker_input, dict) and isinstance(worker_input.get("workerid"), str):
        return _identity(worker_input["workerid"])
    return "main"


@pytest.hookimpl(wrapper=True)  # type: ignore[untyped-decorator]
def pytest_fixture_setup(fixturedef: Any, request: Any) -> Any:
    worker_id = _worker_id(request.config)
    invocation_id = f"{worker_id}:{next(_FIXTURE_INVOCATIONS)}"
    fixture = _identity(fixturedef.argname)
    scope = _text(fixturedef.scope)
    nodeid = _identity(getattr(request.node, "nodeid", ""))
    teardown_started_ns: int | None = None

    def finish_teardown() -> None:
        finished_ns = time.perf_counter_ns()
        _write(
            {
                "event": "fixture_phase",
                "fixture": fixture,
                "scope": scope,
                "phase": "teardown",
                "outcome": "observed" if teardown_started_ns is not None else "incomplete",
                "duration_ns": (
                    max(0, finished_ns - teardown_started_ns)
                    if teardown_started_ns is not None
                    else None
                ),
                "worker_id": worker_id,
                "invocation_id": invocation_id,
                "nodeid": nodeid,
            }
        )

    def begin_teardown() -> None:
        nonlocal teardown_started_ns
        teardown_started_ns = time.perf_counter_ns()

    request.addfinalizer(finish_teardown)
    started_ns = time.perf_counter_ns()
    outcome = "passed"
    try:
        return (yield)
    except pytest.skip.Exception:
        outcome = "skipped"
        raise
    except pytest.xfail.Exception:
        outcome = "xfailed"
        raise
    except BaseException:
        outcome = "failed"
        raise
    finally:
        request.addfinalizer(begin_teardown)
        _write(
            {
                "event": "fixture_phase",
                "fixture": fixture,
                "scope": scope,
                "phase": "setup",
                "outcome": outcome,
                "duration_ns": max(0, time.perf_counter_ns() - started_ns),
                "worker_id": worker_id,
                "invocation_id": invocation_id,
                "nodeid": nodeid,
            }
        )


def pytest_sessionstart(session: object) -> None:
    del session
    if _current_worker_id == "main":
        _write({"event": "run_started", "run_started_at_ns": time.time_ns()})


def pytest_collection_finish(session: Any) -> None:
    for item in session.items:
        _write(
            {
                "event": "test_collected",
                "nodeid": _identity(item.nodeid),
                "worker_id": _current_worker_id,
            }
        )


@pytest.hookimpl(tryfirst=True)  # type: ignore[untyped-decorator]
def pytest_collectreport(report: Any) -> None:
    if report.failed and not getattr(report, "_flameox_collection_recorded", False):
        # xdist serializes worker report attributes and replays the report on the controller.
        report._flameox_collection_recorded = True
        _write(
            {
                "event": "collection_error",
                "nodeid": _identity(report.nodeid),
                "worker_id": _current_worker_id,
                "outcome": _text(report.outcome),
            }
        )


def pytest_runtest_logreport(report: Any) -> None:
    if _current_worker_id == "main" and hasattr(report, "worker_id"):
        return
    _write(
        {
            "event": "subtest" if isinstance(report, _subtest_report_types) else "test_phase",
            "nodeid": _identity(report.nodeid),
            "phase": _text(report.when),
            "outcome": _text(report.outcome),
            "duration_ns": max(0, round(report.duration * 1_000_000_000)),
            "worker_id": _current_worker_id,
        }
    )


def pytest_keyboard_interrupt(excinfo: Any) -> None:
    if excinfo.type is KeyboardInterrupt:
        _write({"event": "interrupted"})


def pytest_internalerror(
    excrepr: object,
    excinfo: object,
) -> None:
    del excrepr, excinfo
    _write({"event": "internal_error"})


def pytest_sessionfinish(session: object, exitstatus: int) -> None:
    del session
    if _current_worker_id == "main":
        _write({"event": "run_finished", "exitstatus": int(exitstatus)})
