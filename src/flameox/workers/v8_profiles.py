from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, NoReturn, cast

import ijson

from flameox.adapters.json_events import (
    DuplicateJsonKeyError,
    checked_json_events,
    json_items,
    parse_json_events,
)
from flameox.canonical import digest_model
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.input_file import WorkerInputFile, open_verified_worker_input
from flameox.workers.protocol import WorkerApplication, WorkerFailureKind, run_typed_worker
from flameox.workers.v8_profiles_contract import (
    V8_PROFILE_WORKER,
    V8ProfileRequest,
    V8ProfileResult,
)

_SCRIPT_ID_LIMITATION = (
    "V8 script IDs are local to a capture. Frames with the same source location and "
    "no script ID cannot be distinguished."
)


def _parse_cpu(request: V8ProfileRequest) -> V8ProfileResult:
    nodes: dict[int, dict[str, Any]] = {}
    _validate_profile_root(request.source, {"nodes": "start_array", "samples": "start_array"})
    with open_verified_worker_input(request.source) as stream:
        for node in json_items(stream, ("nodes", None)):
            if len(nodes) >= request.max_nodes:
                _limit("V8 CPU profile node limit exceeded.")
            if not isinstance(node, dict):
                _malformed("V8 CPU profile node must be an object.")
            node_id = _strict_int(node.get("id"), "node id")
            if node_id in nodes:
                _malformed("V8 CPU profile contains duplicate node IDs.")
            call_frame = _call_frame(node.get("callFrame"))
            children = node.get("children", [])
            if not isinstance(children, list):
                _malformed("V8 CPU profile node children must be an array.")
            child_ids = tuple(_strict_int(value, "child node id") for value in children)
            hit_count = _strict_int(node.get("hitCount", 0), "hit count")
            if hit_count < 0:
                _malformed("V8 CPU profile hit count cannot be negative.")
            nodes[node_id] = {
                "call_frame": call_frame,
                "children": child_ids,
                "self_samples": 0,
            }
    if not nodes:
        _malformed("V8 CPU profile nodes array cannot be empty.")
    sample_count = _count_cpu_samples(request.source, request.max_samples, nodes=nodes)
    return _aggregate_cpu(request, nodes, sample_count)


def _count_cpu_samples(
    source: WorkerInputFile, limit: int, *, nodes: dict[int, dict[str, Any]]
) -> int:
    count = 0
    with open_verified_worker_input(source) as stream:
        for sample in json_items(stream, ("samples", None)):
            if count >= limit:
                _limit("V8 CPU profile sample limit exceeded.")
            sample_id = _strict_int(sample, "sample node id")
            node = nodes.get(sample_id)
            if node is None:
                _malformed("V8 CPU profile sample references an unknown node.")
            node["self_samples"] += 1
            count += 1
    return count


class _Visit(Enum):
    ENTER = auto()
    AGGREGATE_CHILDREN = auto()


def _aggregate_cpu(
    request: V8ProfileRequest,
    nodes: dict[int, dict[str, Any]],
    sample_count: int,
) -> V8ProfileResult:
    parents: dict[int, int] = {}
    for node_id, node in nodes.items():
        for child_id in node["children"]:
            if child_id not in nodes:
                _malformed("V8 CPU profile references an unknown child node.")
            if child_id in parents:
                _malformed("V8 CPU profile contains a node with multiple parents.")
            parents[child_id] = node_id
    roots = tuple(node_id for node_id in nodes if node_id not in parents)
    if len(roots) != 1:
        _malformed("V8 CPU profile node tree must have exactly one root.")

    aggregates: dict[_Frame, _FrameValues] = {}
    visited: set[int] = set()
    subtree_totals: dict[int, int] = {}
    stack = [(roots[0], _Visit.ENTER)]
    while stack:
        node_id, phase = stack.pop()
        if phase is _Visit.AGGREGATE_CHILDREN:
            node = nodes[node_id]
            subtree = node["self_samples"] + sum(
                subtree_totals[child_id] for child_id in node["children"]
            )
            values = aggregates.setdefault(_frame(node["call_frame"]), _FrameValues())
            values.self_value += node["self_samples"]
            values.inclusive_value += subtree
            values.samples += node["self_samples"]
            subtree_totals[node_id] = subtree
            continue
        if node_id in visited:
            _malformed("V8 CPU profile tree contains a repeated node.")
        visited.add(node_id)
        node = nodes[node_id]
        stack.append((node_id, _Visit.AGGREGATE_CHILDREN))
        for child_id in reversed(node["children"]):
            stack.append((child_id, _Visit.ENTER))

    if len(visited) != len(nodes):
        _malformed("V8 CPU profile contains disconnected or unreachable nodes.")
    frames, measurements, truncated = _bounded_profile_rows(request, aggregates)
    return V8ProfileResult(
        profile_kind="cpu",
        node_count=len(nodes),
        sample_count=sample_count,
        frame_count=len(aggregates),
        truncated=truncated,
        frames=frames,
        frame_measurements=tuple(
            {**row, "metric": "cpu.hit_count", "unit": "count"} for row in measurements
        ),
        limitations=(
            "V8 CPU samples represent execution time, not allocation or memory evidence.",
            "Hotspot counts use exported sample node IDs; optional hitCount metadata is not "
            "used as a substitute. Inclusive counts sum call-tree occurrences and can repeat "
            "recursive frames.",
            "The CPU profile contains sampled stack locations; source-map resolution is not "
            "applied.",
            "V8 line and column coordinates are zero-based; -1 means unavailable.",
            _SCRIPT_ID_LIMITATION,
            *(
                (f"V8 hotspot rows were truncated to {request.max_rows} entries.",)
                if truncated
                else ()
            ),
        ),
    )


def _parse_heap(request: V8ProfileRequest) -> V8ProfileResult:  # noqa: C901 - streaming validation
    source = request.source
    _validate_profile_root(source, {"head": "start_map", "samples": "start_array"})
    aggregates: dict[_Frame, _FrameValues] = {}
    node_count = 0
    sample_count = 0
    total_sampled_bytes = 0
    node_ids: set[int] = set()
    samples_by_node: dict[int, tuple[int, int]] = {}
    frames_by_node: dict[int, _FrameValues] = {}
    node_stack: list[dict[str, Any]] = []
    sample: dict[str, Any] | None = None
    with open_verified_worker_input(source) as stream:
        for prefix, event, value in parse_json_events(stream):
            child_prefix = node_stack[-1]["prefix"] + ("children", None) if node_stack else None
            if prefix == child_prefix and event not in {"start_map", "end_map", "map_key"}:
                _malformed("V8 heap profile child must be a node object.")
            if event == "start_map" and (prefix == ("head",) or prefix == child_prefix):
                if node_count + len(node_stack) >= request.max_nodes:
                    _limit("V8 heap profile node limit exceeded.")
                node_stack.append(
                    {
                        "prefix": prefix,
                        "id": None,
                        "self_size": None,
                        "children": False,
                        "child_total": 0,
                    }
                )
                continue
            if event == "start_map" and prefix == ("samples", None):
                sample = {}
                continue
            if prefix == ("samples", None) and event not in {"start_map", "end_map", "map_key"}:
                _malformed("V8 heap sample must be an object.")
            if node_stack:
                current = node_stack[-1]
                if prefix == current["prefix"] + ("children",):
                    if event == "start_array":
                        current["children"] = True
                    elif event != "end_array":
                        _malformed("V8 heap profile node children must be an array.")
                elif prefix in {
                    current["prefix"] + ("callFrame", "lineNumber"),
                    current["prefix"] + ("callFrame", "columnNumber"),
                } and event in {"start_map", "start_array"}:
                    _malformed("V8 heap frame coordinates must be integers.")
                elif event in {"string", "number", "null", "boolean"}:
                    if prefix == current["prefix"] + ("selfSize",):
                        current["self_size"] = value
                    elif prefix == current["prefix"] + ("id",):
                        current["id"] = value
                    elif prefix == current["prefix"] + ("callFrame", "functionName"):
                        current.setdefault("call_frame_values", {})["functionName"] = value
                    elif prefix == current["prefix"] + ("callFrame", "url"):
                        current.setdefault("call_frame_values", {})["url"] = value
                    elif prefix == current["prefix"] + ("callFrame", "lineNumber"):
                        current.setdefault("call_frame_values", {})["lineNumber"] = value
                    elif prefix == current["prefix"] + ("callFrame", "columnNumber"):
                        current.setdefault("call_frame_values", {})["columnNumber"] = value
                    elif prefix == current["prefix"] + ("callFrame", "scriptId"):
                        current.setdefault("call_frame_values", {})["scriptId"] = value
            if (
                sample is not None
                and event in {"string", "number", "null"}
                and prefix in {("samples", None, "size"), ("samples", None, "nodeId")}
            ):
                sample[str(prefix[-1])] = value
            if event == "end_map" and prefix == ("samples", None):
                if sample is None:
                    _malformed("V8 heap sample is malformed.")
                if sample_count >= request.max_samples:
                    _limit("V8 heap profile sample limit exceeded.")
                size = _strict_int(sample.get("size"), "sample size")
                sample_node_id = _strict_int(sample.get("nodeId"), "sample node id")
                if size < 0:
                    _malformed("V8 heap sample size cannot be negative.")
                count, sampled_bytes = samples_by_node.get(sample_node_id, (0, 0))
                samples_by_node[sample_node_id] = (count + 1, sampled_bytes + size)
                total_sampled_bytes += size
                sample_count += 1
                sample = None
                continue
            if event == "end_map" and node_stack and prefix == node_stack[-1]["prefix"]:
                current = node_stack.pop()
                call_frame = current.get("call_frame_values")
                if not isinstance(call_frame, dict) or not current["children"]:
                    _malformed("V8 heap profile node is missing callFrame or children.")
                self_size = _strict_int(current["self_size"], "self size")
                node_id = _strict_int(current["id"], "node id")
                if self_size < 0:
                    _malformed("V8 heap profile selfSize cannot be negative.")
                if node_id in node_ids:
                    _malformed("V8 heap profile contains duplicate node IDs.")
                node_ids.add(node_id)
                if node_stack:
                    node_stack[-1]["child_total"] += self_size + current["child_total"]
                values = aggregates.setdefault(_frame(call_frame), _FrameValues())
                frames_by_node[node_id] = values
                values.self_value += self_size
                values.inclusive_value += self_size + current["child_total"]
                node_count += 1
    if node_stack or sample is not None:
        _malformed("V8 heap profile contains an incomplete object.")
    unresolved_sample_count = unresolved_sampled_bytes = 0
    for node_id, (count, sampled_bytes) in samples_by_node.items():
        if node_id in frames_by_node:
            frames_by_node[node_id].samples += count
        else:
            unresolved_sample_count += count
            unresolved_sampled_bytes += sampled_bytes
    frames, measurements, truncated = _bounded_profile_rows(request, aggregates)
    return V8ProfileResult(
        profile_kind="heap",
        node_count=node_count,
        sample_count=sample_count,
        frame_count=len(aggregates),
        truncated=truncated,
        total_sampled_bytes=total_sampled_bytes,
        unresolved_sample_count=unresolved_sample_count,
        unresolved_sampled_bytes=unresolved_sampled_bytes,
        frames=frames,
        frame_measurements=tuple(
            {**row, "metric": "memory.self_size", "unit": "bytes"} for row in measurements
        ),
        limitations=(
            "Sampled allocation bytes are an estimate from V8's sampling heap profiler, not "
            "the exact retained heap or process RSS.",
            "Only allocations sampled by V8 are reported; small or short-lived allocations "
            "may be underrepresented.",
            "Source-map resolution is not applied by this extractor.",
            "V8 line and column coordinates are zero-based; -1 means unavailable.",
            _SCRIPT_ID_LIMITATION,
            *(
                (
                    f"{unresolved_sample_count} allocation samples ({unresolved_sampled_bytes} "
                    "estimated bytes) reference nodes absent from the native call tree; "
                    "their frame attribution is unavailable and coverage is incomplete.",
                )
                if unresolved_sample_count
                else ()
            ),
            *(
                (f"V8 hotspot rows were truncated to {request.max_rows} entries.",)
                if truncated
                else ()
            ),
        ),
    )


def _validate_profile_root(source: WorkerInputFile, required: dict[str, str]) -> None:
    # The shared event stream owns duplicate-member checks and the live-name budget.
    missing = set(required)
    pending: str | None = None
    depth = 0
    with open_verified_worker_input(source) as stream:
        try:
            for event, value in checked_json_events(stream):
                if depth == 0 and event != "start_map":
                    _malformed("V8 profile root must be an object.")
                if pending is not None:
                    if event != required[pending]:
                        _malformed(f"V8 profile field {pending!r} has an invalid container type.")
                    pending = None
                if event == "map_key" and depth == 1 and value in required:
                    missing.discard(value)
                    pending = value
                if event in {"start_map", "start_array"}:
                    depth += 1
                elif event in {"end_map", "end_array"}:
                    depth -= 1
        except DuplicateJsonKeyError:
            _malformed("V8 profile contains duplicate object fields.")
    if missing:
        _malformed(
            f"V8 profile lacks data required for hotspot ranking: {', '.join(sorted(missing))}."
        )


def _call_frame(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        _malformed("V8 CPU profile callFrame must be an object.")
    return cast(dict[str, Any], value)


def _strict_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _malformed(f"V8 profile {field} must be an integer.")
    return value


@dataclass(frozen=True, slots=True)
class _Frame:
    function: str
    file: str
    line: int
    column: int
    script_id: str | None

    @property
    def location(self) -> tuple[str, str, int, int]:
        return self.function, self.file, self.line, self.column


@dataclass(slots=True)
class _FrameValues:
    self_value: int = 0
    inclusive_value: int = 0
    samples: int = 0


def _frame(call_frame: dict[str, Any]) -> _Frame:
    function = call_frame.get("functionName")
    url = call_frame.get("url")
    script_id = call_frame.get("scriptId")
    line = _strict_int(call_frame.get("lineNumber", -1), "line number")
    column = _strict_int(call_frame.get("columnNumber", -1), "column number")
    if min(line, column) < -1:
        _malformed("V8 profile coordinates must be zero-based or -1 when unavailable.")
    return _Frame(
        function=function if isinstance(function, str) else "",
        file=url if isinstance(url, str) else "",
        line=line,
        column=column,
        script_id=(
            str(script_id)
            if isinstance(script_id, (str, int)) and not isinstance(script_id, bool)
            else None
        ),
    )


def _frame_row(frame: _Frame, artifact_id: str, *, ambiguous: bool) -> dict[str, Any]:
    location: dict[str, object] = {
        "language": "JavaScript",
        "function": frame.function,
        "file": frame.file,
        "line": frame.line,
        "column": frame.column,
    }
    module = None
    identity = dict(location)
    if ambiguous or (not frame.file and frame.script_id is not None):
        # V8 assigns script IDs within an isolate. Another capture can reuse the same ID.
        module = f"v8-script:{frame.script_id}" if frame.script_id is not None else None
        identity.update(artifact_id=artifact_id, disambiguator=module)
    return {
        **location,
        "function": frame.function or "(anonymous)",
        "frame_id": digest_model(identity),
        "module": module,
        "address": None,
        "build_id": None,
        "module_relative_address": None,
        "inline_chain_id": None,
        "source_state_id": None,
        "artifact_id": artifact_id,
        "inlined": False,
        "symbolization": (
            "complete"
            if frame.function
            and frame.file
            and frame.file != "internal"
            and not frame.file.startswith("node:")
            else "partial"
        ),
    }


def _bounded_profile_rows(
    request: V8ProfileRequest,
    aggregates: dict[_Frame, _FrameValues],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], bool]:
    script_counts = Counter(frame.location for frame in aggregates)
    frame_rows = {}
    measurements: list[dict[str, Any]] = []
    for frame, values in aggregates.items():
        row = _frame_row(frame, request.source.sha256, ambiguous=script_counts[frame.location] > 1)
        frame_rows[row["frame_id"]] = row
        measurements.append(
            {
                "frame_id": row["frame_id"],
                "self_value": values.self_value,
                "inclusive_value": values.inclusive_value,
                "sample_count": values.samples,
            }
        )
    measurements.sort(
        key=lambda row: (
            -cast(int, row["self_value"]),
            -cast(int, row["inclusive_value"]),
            str(row["frame_id"]),
        ),
    )
    selected = measurements[: request.max_rows]
    return (
        tuple(frame_rows[str(row["frame_id"])] for row in selected),
        tuple(selected),
        len(measurements) > len(selected),
    )


def _malformed(message: str) -> NoReturn:
    raise DomainError(ErrorCode.DECODE_FAILURE, message)


def _limit(message: str) -> NoReturn:
    raise DomainError(ErrorCode.LIMIT_EXCEEDED, message)


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=V8_PROFILE_WORKER,
            handler=lambda request, _context: (
                _parse_cpu(request) if request.profile_kind == "cpu" else _parse_heap(request)
            ),
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="V8 profile input is malformed",
            caught=(OSError, ValueError, TypeError, KeyError, ijson.common.JSONError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
