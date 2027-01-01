from __future__ import annotations

import marshal
import math
import sys
from pathlib import Path
from typing import Any, cast

from pydantic import JsonValue

from flameox.workers.input_file import open_verified_worker_input
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker
from flameox.workers.pstats_contract import (
    PSTATS_WORKER,
    PstatsTimingCounts,
    PstatsWorkerRequest,
    PstatsWorkerResult,
)


def _handle(request: PstatsWorkerRequest, _job_root: Path) -> PstatsWorkerResult:
    with open_verified_worker_input(request.source) as stream:
        stats = marshal.load(stream)
    if not isinstance(stats, dict) or not stats:
        raise ValueError("pstats functions must be a nonempty mapping")
    function_self = function_cumulative = edge_self = edge_cumulative = 0
    for key, values in stats.items():
        if not isinstance(values, list | tuple) or len(values) != 5:
            raise ValueError("pstats functions must have five measurement fields")
        _validate_function_key(key)
        _, _, own, total = _measurements(*values[:4])
        function_self += own < 0
        function_cumulative += total < 0
        if not isinstance(values[4], dict):
            raise ValueError("pstats callers must be an object")
        for caller, edge in values[4].items():
            _validate_function_key(caller)
            if caller not in stats:
                raise ValueError("pstats caller does not reference a recorded function")
            _, _, edge_own, edge_total = _edge_values(edge)
            edge_self += edge_own is not None and edge_own < 0
            edge_cumulative += edge_total is not None and edge_total < 0
    timings = PstatsTimingCounts(
        negative_function_self_time_count=function_self,
        negative_function_cumulative_time_count=function_cumulative,
        negative_edge_self_time_count=edge_self,
        negative_edge_cumulative_time_count=edge_cumulative,
    )
    if request.projection == "call_graph":
        return _call_graph(request, stats, timings)
    rows: list[dict[str, Any]] = []
    for (filename, line, function), values in stats.items():
        primitive_calls, total_calls, self_time, cumulative_time, _callers = values
        rows.append(
            {
                "function": function,
                "file": filename,
                "line": line,
                "primitive_calls": primitive_calls,
                "total_calls": total_calls,
                "self_time_seconds": self_time,
                "cumulative_time_seconds": cumulative_time,
            }
        )
    rows.sort(key=lambda row: (-row[request.metric], str(row["file"]), int(row["line"])))
    return PstatsWorkerResult(
        timings=timings,
        reader_version=".".join(map(str, sys.version_info[:3])),
        metric=request.metric,
        function_count=len(rows),
        edge_count=0,
        rows=cast(tuple[dict[str, JsonValue], ...], tuple(rows[: request.max_rows])),
        truncated=len(rows) > request.max_rows,
        limitations=(
            "cProfile is deterministic instrumentation; call counts are not sampling frequency.",
            "pstats files have no compatibility guarantee across Python versions or profilers.",
            "Profile observations rank work but do not establish causal optimization impact.",
        ),
    )


def _call_graph(
    request: PstatsWorkerRequest, stats: dict[Any, Any], timings: PstatsTimingCounts
) -> PstatsWorkerResult:
    rows: list[dict[str, Any]] = []
    for callee_key, values in stats.items():
        callee = _identity(callee_key)
        callers = values[4]
        for caller_key, raw_edge in callers.items():
            caller = _identity(caller_key)
            if not _matches_edge(request, caller, callee):
                continue
            primitive_calls, total_calls, self_time, cumulative_time = _edge_values(raw_edge)
            rows.append(
                {
                    "caller_function": caller["function"],
                    "caller_file": caller["file"],
                    "caller_line": caller["line"],
                    "callee_function": callee["function"],
                    "callee_file": callee["file"],
                    "callee_line": callee["line"],
                    "primitive_calls": primitive_calls,
                    "total_calls": total_calls,
                    "self_time_seconds": self_time,
                    "cumulative_time_seconds": cumulative_time,
                }
            )
    rows.sort(
        key=lambda row: (
            row["cumulative_time_seconds"] is None,
            -float(row["cumulative_time_seconds"] or 0),
            str(row["caller_file"]),
            int(row["caller_line"]),
            str(row["callee_file"]),
            int(row["callee_line"]),
        )
    )
    limitations = [
        "pstats caller edges are deterministic instrumentation, not sampled stack frequency.",
        "pstats files have no compatibility guarantee across Python versions or profilers.",
        "Caller relationships show observed attribution and do not prove causal dependence.",
    ]
    if any(row["primitive_calls"] is None for row in rows):
        limitations.append(
            "Count-only pstats edges record total calls. Primitive counts and timings are "
            "unavailable. These edges follow edges with measured cumulative time."
        )
    return PstatsWorkerResult(
        timings=timings,
        reader_version=".".join(map(str, sys.version_info[:3])),
        metric=request.metric,
        function_count=len(stats),
        edge_count=len(rows),
        rows=cast(tuple[dict[str, JsonValue], ...], tuple(rows[: request.max_rows])),
        truncated=len(rows) > request.max_rows,
        limitations=tuple(limitations),
    )


def _validate_function_key(key: object) -> None:
    if not (
        isinstance(key, tuple)
        and len(key) == 3
        and isinstance(key[0], str)
        and type(key[1]) is int
        and isinstance(key[2], str)
    ):
        raise ValueError(
            "pstats function keys must contain a filename, an integer line and a function name"
        )


def _identity(key: tuple[str, int, str]) -> dict[str, Any]:
    filename, line, function = key
    return {"function": function, "file": filename, "line": line}


def _matches_edge(
    request: PstatsWorkerRequest,
    caller: dict[str, Any],
    callee: dict[str, Any],
) -> bool:
    if request.function is None:
        return True
    needle = request.function.casefold()
    caller_matches = needle in f"{caller['file']}:{caller['line']}:{caller['function']}".casefold()
    callee_matches = needle in f"{callee['file']}:{callee['line']}:{callee['function']}".casefold()
    if request.direction == "callers":
        return callee_matches
    if request.direction == "callees":
        return caller_matches
    return caller_matches or callee_matches


def _edge_values(value: Any) -> tuple[int | None, int, float | None, float | None]:
    if isinstance(value, tuple) and len(value) == 4:
        # cProfile stores (total, primitive) on an edge, the reverse of a function row.
        total, primitive, self_time, cumulative_time = value
        return _measurements(primitive, total, self_time, cumulative_time)
    return None, _call_count(value), None, None


def _measurements(
    primitive: Any, total: Any, self_time: Any, cumulative_time: Any
) -> tuple[int, int, float, float]:
    primitive_calls = _call_count(primitive)
    total_calls = _call_count(total)
    if primitive_calls > total_calls:
        raise ValueError("pstats primitive calls cannot exceed total calls")
    times = (self_time, cumulative_time)
    if any(
        not isinstance(item, int | float) or isinstance(item, bool) or not math.isfinite(item)
        for item in times
    ):
        raise ValueError("pstats timings must be finite numbers")
    return primitive_calls, total_calls, float(self_time), float(cumulative_time)


def _call_count(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("pstats call counts must be nonnegative integers")
    return value


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=PSTATS_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="pstats profile is unsupported or invalid",
            caught=(OSError, EOFError, ValueError, TypeError, OverflowError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
