"""Align PyTorch host step windows by producer run, step and rank."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import ijson

from flameox.adapters.json_events import parse_json_events
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.runtime_contracts import MAX_INPUTS
from flameox.source_files import NativeSource

_MAX_BYTES = 128 * 1024**2
_MAX_INTERVALS = 250_000
_MAX_STEPS = 2048
_EVENT_FIELDS = {"ph", "name", "cat", "ts", "dur"}
_SYNC_CALLS = {
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
    "cuCtxSynchronize",
    "cuStreamSynchronize",
    "cuEventSynchronize",
}
_STEP = re.compile(r"ProfilerStep#(0|[1-9][0-9]{0,17})")
type Interval = tuple[int, int, str]


def _ns(value: object) -> int:
    """Chrome JSON times are microseconds. Keep Kineto nanoseconds exact."""
    if isinstance(value, int | Decimal) and not isinstance(value, bool) and 0 <= value < 10**16:
        if not value:
            return 0
        if isinstance(value, int):
            return value * 1000
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent >= -20:
            numerator, denominator = value.as_integer_ratio()
            if 1000 % denominator == 0:
                return numerator * (1000 // denominator)
    raise ProviderFailure("DECODE_FAILURE", "Expected nonnegative microseconds at ns precision.")


def _activity(category: str, name: str) -> str | None:
    if category == "kernel":
        if name.startswith(("ncclKernel_", "ncclDevKernel_")):
            return "nccl_kernel_ns"
        return "other_kernel_ns"
    if category == "user_annotation":
        if name.startswith("ProfilerStep#"):
            return "step"
        if name.startswith("gloo:"):
            return "gloo_annotation_ns"
    if category in ("cuda_runtime", "cuda_driver") and name in _SYNC_CALLS:
        return "cuda_sync_api_ns"
    return None


@dataclass
class _Trace:
    steps: dict[int, tuple[int, int]] = field(default_factory=dict)
    intervals: list[Interval] = field(default_factory=list)

    def record(self, event: dict[str, Any]) -> None:
        name, category = event.get("name"), event.get("cat")
        if not isinstance(event.get("ph"), str):
            raise ProviderFailure("DECODE_FAILURE", "Expected a trace event phase.")
        if event["ph"] != "X":
            if isinstance(name, str) and isinstance(category, str) and _activity(category, name):
                raise ProviderFailure("DECODE_FAILURE", "Expected complete activity intervals.")
            return
        if not isinstance(name, str) or not isinstance(category, str):
            raise ProviderFailure("DECODE_FAILURE", "Expected a named, categorized duration event.")
        kind = _activity(category, name)
        if kind is None:
            return
        start, duration = _ns(event.get("ts")), _ns(event.get("dur"))
        if kind == "step":
            match = _STEP.fullmatch(name)
            if not match or not duration or (step := int(match[1])) in self.steps:
                raise ProviderFailure("DECODE_FAILURE", "Expected unique, numbered positive steps.")
            if len(self.steps) >= _MAX_STEPS:
                raise ProviderFailure("LIMIT_EXCEEDED", "Too many steps per rank.")
            self.steps[step] = start, start + duration
        elif duration:
            if len(self.intervals) >= _MAX_INTERVALS:
                raise ProviderFailure("LIMIT_EXCEEDED", "Too many activity intervals per rank.")
            self.intervals.append((start, start + duration, kind))

    def windows(self, rank: int) -> dict[int, dict[str, Any]]:
        rows: dict[int, dict[str, Any]] = {}
        steps = sorted(self.steps)
        ends: list[int] = []
        for step in steps:
            start, end = self.steps[step]
            if ends and start < ends[-1]:
                raise ProviderFailure("DECODE_FAILURE", "Overlapping or reversed step windows.")
            ends.append(end)
            rows[step] = {
                "rank": rank,
                "host_duration_ns": end - start,
                "kernel_active_ns": 0,
                "nccl_kernel_ns": 0,
                "other_kernel_ns": 0,
                "gloo_annotation_ns": 0,
                "cuda_sync_api_ns": 0,
            }

        # Sorted starts let us discard the already counted prefix of each kind.
        # The union across kernel streams gets its own independent frontier.
        frontier: dict[str, int] = {}
        for start, end, kind in sorted(self.intervals):
            kinds = (kind, "kernel_active_ns") if kind.endswith("_kernel_ns") else (kind,)
            for key in kinds:
                left = max(start, frontier.get(key, 0))
                if left >= end:
                    continue
                frontier[key] = end
                for index in range(bisect_right(ends, left), len(steps)):
                    step = steps[index]
                    low, high = self.steps[step]
                    if low >= end:
                        break
                    rows[step][key] += min(high, end) - max(low, left)
        for row in rows.values():
            busy = row["kernel_active_ns"]
            row["nccl_overlap_other_kernel_ns"] = (
                row["nccl_kernel_ns"] + row["other_kernel_ns"] - busy
            )
            row["kernel_active_fraction"] = (
                busy / row["host_duration_ns"] if "kernel_active_ns" in frontier else None
            )
        return rows


def _read(source: NativeSource) -> tuple[str, int, int, _Trace]:
    trace = _Trace()
    event: dict[str, Any] = {}
    info: dict[str, Any] = {}
    try:
        with source.open_verified(
            verify_on_error=(ProviderFailure, ValueError, ijson.JSONError)
        ) as stream:
            for path, token, value in parse_json_events(stream):
                if len(path) > 64:
                    raise ProviderFailure("LIMIT_EXCEEDED", "Trace nesting exceeds 64 levels.")
                if token == "map_key":
                    continue
                if path == ("traceEvents",) and token not in ("start_array", "end_array"):
                    raise ProviderFailure("DECODE_FAILURE", "Expected a traceEvents array.")
                if path == ("traceEvents", None):
                    if token == "start_map":
                        event = {}
                    elif token == "end_map":
                        trace.record(event)
                    else:
                        raise ProviderFailure("DECODE_FAILURE", "Expected trace event objects.")
                elif (
                    len(path) == 3
                    and path[:2] == ("traceEvents", None)
                    and path[2] in _EVENT_FIELDS
                ):
                    event[str(path[2])] = value
                elif path in (
                    ("distributed_run_id",),
                    ("distributedInfo", "rank"),
                    ("distributedInfo", "world_size"),
                ):
                    info[str(path[-1])] = value
    except (ijson.JSONError, ValueError, OverflowError) as error:
        raise ProviderFailure("DECODE_FAILURE", "Invalid PyTorch trace JSON.") from error
    run, world, rank = info.get("distributed_run_id"), info.get("world_size"), info.get("rank")
    if not isinstance(run, str) or not 1 <= len(run) <= 256 or not run.strip():
        raise ProviderFailure(
            "DECODE_FAILURE", "Set distributed_run_id with profiler.add_metadata."
        )
    if (
        type(world) is not int
        or not 2 <= world <= MAX_INPUTS
        or type(rank) is not int
        or not 0 <= rank < world
    ):
        raise ProviderFailure(
            "DECODE_FAILURE", "Expected distributedInfo rank and world_size (2-32)."
        )
    if not trace.steps:
        raise ProviderFailure("DECODE_FAILURE", "Trace lacks numbered ProfilerStep windows.")
    return hashlib.sha256(run.encode()).hexdigest(), world, rank, trace


def inspect_distributed_steps(sources: list[NativeSource], *, max_rows: int) -> ProviderAnalysis:
    if sum(source.size_bytes for source in sources) > _MAX_BYTES:
        raise ProviderFailure("LIMIT_EXCEEDED", "Distributed traces exceed 128 MiB in total.")
    ranks: dict[int, dict[int, dict[str, Any]]] = {}
    identities: set[tuple[str, int]] = set()
    input_hashes: dict[int, str] = {}
    for source in sources:
        run, world, rank, trace = _read(source)
        identities.add((run, world))
        if len(identities) > 1 or rank in ranks:
            raise ProviderFailure("INVALID_INPUT", "Supply distinct ranks from one run and world.")
        ranks[rank] = trace.windows(rank)
        input_hashes[rank] = source.sha256
    ((run, world),) = identities
    steps = sorted({step for observations in ranks.values() for step in observations})
    rows: list[dict[str, Any]] = []
    incomplete = 0
    for step in steps:
        missing = [rank for rank in range(world) if step not in ranks.get(rank, {})]
        incomplete += bool(missing)
        if len(rows) >= max_rows:
            continue
        observed = [ranks[rank][step] for rank in range(world) if rank not in missing]
        durations = [row["host_duration_ns"] for row in observed]
        longest = max(durations)
        rows.append(
            {
                "step": step,
                "ranks": observed,
                "missing_ranks": missing,
                "observed_longest_ranks": [
                    row["rank"] for row in observed if row["host_duration_ns"] == longest
                ],
                "observed_duration_spread_ns": longest - min(durations)
                if len(observed) > 1
                else None,
                "host_span_lower_bound_ns": longest,
                "host_span_upper_bound_ns": None,
            }
        )
    metrics = {
        "run_sha256": run,
        "world_size": world,
        "rank_inputs": [
            {"rank": rank, "input_sha256": input_hashes[rank]} for rank in sorted(ranks)
        ],
        "steps_observed": len(steps),
        "steps_missing_ranks": incomplete,
        "cross_rank_clock_uncertainty_ns": None,
    }
    limitations = [
        "Step numbers and run identity come from the producer. Whole missing steps are invisible.",
        "Clock alignment is unknown. Longest local duration bounds the host span from below. "
        "It cannot identify the last finisher or a causal critical path.",
        "Activity is observed overlap with host windows across streams and devices. "
        "Kernel coverage does not measure hardware utilization or assign launches to steps.",
        "Names identify selected NCCL kernels, Gloo annotations and CUDA sync calls. "
        "Zero observed overlap can reflect absent instrumentation.",
    ]
    if incomplete:
        limitations.append("Some steps lack ranks. Duration comparisons cover observed ranks only.")
    return ProviderAnalysis(
        provider_id="pytorch-steps",
        provider_version="1",
        blocks=[{"type": "metrics", "values": metrics}, {"type": "table", "rows": rows}],
        rows_observed=len(steps),
        complete=len(rows) == len(steps),
        source_complete=not incomplete,
        limitations=limitations,
    )
