from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from coverage import CoverageData
from coverage.exceptions import DataError
from pydantic import JsonValue

from flameox.workers.coverage_contract import (
    COVERAGE_WORKER,
    CoverageWorkerRequest,
    CoverageWorkerResult,
)
from flameox.workers.protocol import (
    WORKER_NATIVE_INPUT,
    WorkerApplication,
    WorkerFailureKind,
    run_typed_worker,
)


def _arcs_by_context(
    data: CoverageData, filename: str, line_contexts: dict[int, list[str]]
) -> Iterator[tuple[str, list[tuple[int, int]]]]:
    arcs = data.arcs(filename) or []
    if not arcs:
        return
    # coverage.py associates contexts with positive line numbers. An arc between
    # two nonpositive endpoints can belong to a context absent from this file's lines.
    if any(start <= 0 and end <= 0 for start, end in arcs):
        contexts = data.measured_contexts()
    else:
        contexts = {name for names in line_contexts.values() for name in names}
    if len(contexts) == 1:
        yield next(iter(contexts)), arcs
        return
    try:
        for context in sorted(contexts):
            data.set_query_context(context)
            yield context, data.arcs(filename) or []
    finally:
        data.set_query_contexts(None)


def _handle(request: CoverageWorkerRequest, job_root: Path) -> CoverageWorkerResult:
    artifact = job_root / WORKER_NATIVE_INPUT
    if artifact.stat().st_size == 0:
        raise ValueError("Empty coverage data")
    data = CoverageData(basename=str(artifact))
    data.read()
    measured_files = sorted(data.measured_files())
    rows: list[dict[str, Any]] = []
    limitations: list[str] = []
    line_count = 0
    arc_count = 0
    for filename in measured_files:
        display_path = Path(filename).as_posix()
        contexts = data.contexts_by_lineno(filename)
        for line in sorted(data.lines(filename) or ()):
            line_contexts = sorted(contexts.get(line) or ("",))
            for context in line_contexts:
                line_count += 1
                if len(rows) < request.max_rows:
                    rows.append(
                        {
                            "kind": "line_hit",
                            "file": display_path,
                            "line_from": line,
                            "line_to": None,
                            "context": context or None,
                        }
                    )
        if data.has_arcs():
            for context, arcs in _arcs_by_context(data, filename, contexts):
                arc_count += len(arcs)
                if len(rows) >= request.max_rows:
                    continue
                for line_from, line_to in sorted(arcs)[: request.max_rows - len(rows)]:
                    rows.append(
                        {
                            "kind": "branch_arc",
                            "file": display_path,
                            "line_from": line_from,
                            "line_to": line_to,
                            "context": context or None,
                        }
                    )
    observed = line_count + arc_count
    if observed > len(rows):
        limitations.append(f"Coverage rows were truncated to {request.max_rows} entries.")
    return CoverageWorkerResult(
        reader_version=version("coverage"),
        file_count=len(measured_files),
        line_count=line_count,
        arc_count=arc_count,
        rows=cast(tuple[dict[str, JsonValue], ...], tuple(rows)),
        truncated=observed > len(rows),
        limitations=tuple(dict.fromkeys(limitations)),
    )


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=COVERAGE_WORKER,
            handler=_handle,
            invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
            invalid_message="coverage.py data is unsupported or invalid",
            caught=(DataError, OSError, ValueError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
