from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import BinaryIO, cast

from defusedxml.ElementTree import iterparse  # type: ignore[import-untyped]
from pydantic import JsonValue

from flameox.workers.compute_sanitizer_contract import (
    COMPUTE_SANITIZER_WORKER,
    ComputeSanitizerWorkerRequest,
    ComputeSanitizerWorkerResult,
)
from flameox.workers.input_file import open_verified_worker_input
from flameox.workers.protocol import (
    WorkerApplication,
    WorkerFailureKind,
    run_typed_worker,
)

_KNOWN_RECORD_FIELDS = {
    "kind",
    "level",
    "who",
    "what",
    "where",
    "hostStack",
    "accessAddress",
    "accessSize",
    "errorAddress",
}


def _text(element: ET.Element | None, name: str) -> str | None:
    if element is None:
        return None
    child = element.find(name)
    if child is None or child.text is None:
        return None
    value = child.text.strip()
    return value or None


def _integer(element: ET.Element | None, name: str) -> int | None:
    value = _text(element, name)
    if value is None:
        return None
    parsed = int(value, 16 if value.casefold().startswith(("0x", "-0x")) else 10)
    if not -(2**31) <= parsed <= 2**31 - 1:
        raise ValueError(f"{name} is outside the supported 32-bit range")
    return parsed


def _address(element: ET.Element | None, name: str) -> int | None:
    value = _text(element, name)
    if value is None:
        return None
    parsed = int(value, 16 if value.casefold().startswith("0x") else 10)
    if not 0 <= parsed <= 2**64 - 1:
        raise ValueError(f"{name} is outside the supported unsigned 64-bit range")
    return parsed


def _normalize_path(value: str | None) -> str | None:
    if value is None:
        return None
    path = Path(value)
    return path.as_posix()


def _axes(element: ET.Element | None) -> dict[str, int] | None:
    if element is None:
        return None
    values = {
        axis: value for axis in ("x", "y", "z") if (value := _integer(element, axis)) is not None
    }
    return values or None


def _classification(kind: str | None, message: str | None, error: str | None) -> str:
    normalized_kind = (kind or "").casefold()
    combined = " ".join(item for item in (kind, message, error) if item).casefold()
    if normalized_kind in {"api", "api error"}:
        return "api_error"
    if normalized_kind in {"sanitizer", "sanitizer error"}:
        return "sanitizer_error"
    if normalized_kind in {"race", "hazard"}:
        return "race"
    if normalized_kind in {"initcheck", "uninitialized"}:
        return "uninitialized_memory"
    if normalized_kind in {"synccheck", "synchronization"}:
        return "synchronization"
    if normalized_kind == "precise":
        return "memory_access"
    if re.search(r"\b(race|hazard)\b", combined):
        return "race"
    if re.search(r"\b(uninitialized|initcheck)\b", combined):
        return "uninitialized_memory"
    if re.search(r"\b(sync|synccheck|barrier)\b", combined):
        return "synchronization"
    if re.search(r"\bapi\b", combined):
        return "api_error"
    if any(item in combined for item in ("out of bounds", "misaligned", "memory", "leak")):
        return "memory_access"
    if re.search(r"\b(sanitizer|internal)\b", combined):
        return "sanitizer_error"
    return "unknown"


def _record(
    element: ET.Element,
    *,
    max_frames: int,
) -> tuple[dict[str, object], tuple[str, ...], bool]:
    kind = _text(element, "kind")
    level = _text(element, "level")
    what = element.find("what")
    where = element.find("where")
    message = _text(what, "text")
    error = _text(what, "error")
    who = element.find("who")
    stack = element.find("hostStack")
    frames: list[dict[str, object]] = []
    frame_elements = list(stack.findall("frame")) if stack is not None else []
    for frame in frame_elements[:max_frames]:
        frames.append(
            {
                "function": _text(frame, "func"),
                "module": _normalize_path(_text(frame, "module")),
                "path": _normalize_path(_text(frame, "path")),
                "line": _integer(frame, "line"),
                "pc": _text(frame, "pc"),
            }
        )
    limitations = [
        f"Unknown Compute Sanitizer record element: {child.tag}."
        for child in element
        if child.tag not in _KNOWN_RECORD_FIELDS
    ]
    if len(frame_elements) > max_frames:
        limitations.append(f"Host stack was truncated to {max_frames} frames.")
    access_address = _address(element, "accessAddress")
    if access_address is None:
        access_address = _address(what, "accessAddress")
    if access_address is None:
        access_address = _address(what, "address")
    access_size = _integer(element, "accessSize")
    if access_size is None:
        access_size = _integer(what, "accessSize")
    if access_size is None:
        access_size = _integer(what, "size")
    error_address = _address(element, "errorAddress")
    if error_address is None:
        error_address = _address(what, "errorAddress")
    return (
        {
            "kind": kind,
            "level": level,
            "classification": _classification(kind, message, error),
            "message": message,
            "memory_space": _text(what, "space"),
            "access_address": access_address,
            "access_size": access_size,
            "error_address": error_address,
            "direction": _text(what, "direction"),
            "error": error,
            "function": _text(where, "func"),
            "path": _normalize_path(_text(where, "path")),
            "line": _integer(where, "line"),
            "pc": _text(where, "pc"),
            "thread": _axes(who.find("threadIdx") if who is not None else None),
            "block": _axes(who.find("blockIdx") if who is not None else None),
            "frames": frames,
        },
        tuple(limitations),
        len(frame_elements) > max_frames,
    )


def _handle(
    request: ComputeSanitizerWorkerRequest, _job_root: Path
) -> ComputeSanitizerWorkerResult:
    with open_verified_worker_input(request.source) as stream:
        return _parse_report(request, stream)


def _parse_report(
    request: ComputeSanitizerWorkerRequest, stream: BinaryIO
) -> ComputeSanitizerWorkerResult:
    records: list[dict[str, object]] = []
    limitations: dict[str, None] = {}
    ancestors: list[ET.Element] = []
    classifications: Counter[str] = Counter()
    frames_truncated = False
    for event, element in iterparse(stream, events=("start", "end")):
        if event == "start":
            if not ancestors and element.tag != "ComputeSanitizerOutput":
                raise ValueError("root element is not ComputeSanitizerOutput")
            ancestors.append(element)
            continue
        ancestors.pop()
        if len(ancestors) == 1 and element.tag == "record":
            if len(records) >= request.max_records:
                what = element.find("what")
                classification = _classification(
                    _text(element, "kind"), _text(what, "text"), _text(what, "error")
                )
            else:
                record, record_limitations, stack_truncated = _record(
                    element,
                    max_frames=request.max_frames,
                )
                frames_truncated |= stack_truncated
                records.append(record)
                classification = str(record["classification"])
                limitations.update(dict.fromkeys(record_limitations))
            classifications[classification] += 1
        elif element.tag == "record":
            limitations["Ignored a record outside the ComputeSanitizerOutput record list."] = None
        elif element.tag not in {
            "ComputeSanitizerOutput",
            "kind",
            "level",
            "who",
            "threadIdx",
            "blockIdx",
            "x",
            "y",
            "z",
            "what",
            "text",
            "space",
            "size",
            "accessAddress",
            "accessSize",
            "errorAddress",
            "direction",
            "error",
            "address",
            "where",
            "func",
            "path",
            "line",
            "pc",
            "hostStack",
            "saveLocation",
            "frame",
            "module",
        }:
            limitations[f"Unknown Compute Sanitizer XML element: {element.tag}."] = None
        if len(ancestors) == 1:
            ancestors[0].remove(element)
    if classifications.total() > len(records):
        limitations[f"Sanitizer records were truncated to {request.max_records}."] = None
    return ComputeSanitizerWorkerResult(
        records=tuple(cast(dict[str, JsonValue], row) for row in records),
        classifications=dict(classifications),
        limitations=tuple(limitations),
        frames_truncated=frames_truncated,
    )


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=COMPUTE_SANITIZER_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="Compute Sanitizer XML is unsupported or invalid",
            caught=(OSError, ET.ParseError, ValueError, LookupError, TypeError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
