from __future__ import annotations

import os
from collections.abc import Generator, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, BinaryIO

from flameox.command_binding import ExecutableResolver
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.workers.input_file import open_verified_worker_input
from flameox.workers.perfetto_contract import (
    MAX_MEMORY_TRACKS,
    PERFETTO_WORKER,
    PerfettoCallGraphResult,
    PerfettoCallGraphRow,
    PerfettoExtractRequest,
    PerfettoMemoryCounter,
    PerfettoPytorchResult,
    PerfettoPytorchRow,
    PerfettoSliceRow,
    PerfettoSlicesResult,
    PerfettoWindowRequest,
    PerfettoWindowResult,
    PerfettoWindowRow,
    PerfettoWorkerRequest,
    PerfettoWorkerResult,
)
from flameox.workers.perfetto_process import trace_processor_endpoint
from flameox.workers.protocol import (
    WorkerApplication,
    WorkerFailureKind,
    run_typed_worker,
)

# ROCprofv3 and the rocpd converter emit Perfetto TrackEvent annotations.
# Other producers can use the same debug keys with unrelated meanings.
_ROCPROF_CORRELATION = """
    a.key = 'debug.corr_id' AND s.category IN (
        'hip_api', 'hsa_api', 'marker_api', 'rccl_api', 'rocdecode_api', 'rocjpeg_api',
        'kernel_dispatch', 'memory_copy', 'memory_allocation', 'scratch_memory'
    )
"""
_ROCPROF_STREAM = """
    a.key IN ('debug.stream_ID', 'debug.stream_id')
    AND s.category IN ('hip_api', 'kernel_dispatch', 'memory_copy')
"""
_ROCPROF_AGENT = "a.key = 'debug.agent' AND s.category = 'kernel_dispatch'"


def _slice_identifier(*keys: str, rocprof: str = "") -> str:
    aliases = ", ".join(f"'args.{key}'" for key in keys)
    # Perfetto's int_value is signed even for uint64 handles. Its display_value
    # preserves the unsigned decimal spelling.
    annotation = (
        f"WHEN ({rocprof}) AND a.value_type IN ('uint', 'int', 'string') THEN a.display_value "
        if rocprof
        else ""
    )
    value = (
        f"CASE WHEN a.key IN ({aliases}) "
        f"THEN coalesce(a.string_value, cast(a.int_value AS TEXT)) {annotation}END"
    )
    # Equal extrema mean every supplied spelling identifies the same native value.
    return f"CASE WHEN min({value}) = max({value}) THEN min({value}) END"


_CORRELATION_ID = _slice_identifier(
    "correlation", "correlationId", "Correlation ID", rocprof=_ROCPROF_CORRELATION
)
_SLICE_QUERY = f"""
    SELECT
        s.id,
        s.depth,
        s.parent_id,
        coalesce(nullif(s.name, ''), '<unnamed>') AS name,
        s.ts,
        s.dur,
        s.track_id,
        s.arg_set_id,
        s.category,
        max(CASE WHEN a.key = 'args.filename' THEN a.string_value END) AS filename,
        max(CASE WHEN a.key = 'args.line' THEN a.int_value END) AS line,
        max(CASE WHEN a.key IN ('args.Input Dims', 'args.Input Shapes')
            THEN a.string_value END) AS input_shapes,
        max(CASE WHEN a.flat_key IN ('args.Input Dims', 'args.Input Shapes')
            AND a.key != a.flat_key THEN 1 ELSE 0 END) AS has_indexed_shapes,
        min(CASE WHEN a.key IN ('args.Bytes', 'args.Allocation Bytes')
            THEN a.int_value END) AS min_bytes,
        max(CASE WHEN a.key IN ('args.Bytes', 'args.Allocation Bytes')
            THEN a.int_value END) AS max_bytes,
        max(CASE WHEN a.key IN ('args.phase', 'args.Phase')
            THEN a.string_value END) AS phase,
        {_CORRELATION_ID} AS correlation_id,
        {_slice_identifier("External id", "external id")} AS external_id,
        {_slice_identifier("device", "deviceId", "Device", rocprof=_ROCPROF_AGENT)} AS device,
        {_slice_identifier("stream", "streamId", "Stream", rocprof=_ROCPROF_STREAM)} AS stream
    FROM slice AS s
    LEFT JOIN args AS a ON a.arg_set_id = s.arg_set_id
    WHERE s.dur > 0
    GROUP BY s.id
"""

_DURATION_CHUNK_BITS = 21
_DURATION_CHUNK_MASK = (1 << _DURATION_CHUNK_BITS) - 1

# A child slice joins at most one parent via the 32-bit slice ID. Each sum
# therefore adds at most 2**32 pieces of at most 21 bits. Carry before sorting
# so ranking and LIMIT use the exact sum without constructing it in SQL.
_CALL_GRAPH_QUERY = f"""
    WITH edge_totals AS (
        SELECT
            coalesce(nullif(parent.name, ''), '<unnamed>') AS parent,
            coalesce(nullif(child.name, ''), '<unnamed>') AS child,
            count(*) AS sample_count,
            sum(child.dur & {_DURATION_CHUNK_MASK}) AS low,
            sum((child.dur >> {_DURATION_CHUNK_BITS}) & {_DURATION_CHUNK_MASK}) AS middle,
            sum(child.dur >> {2 * _DURATION_CHUNK_BITS}) AS high
        FROM slice AS child
        JOIN slice AS parent ON parent.id = child.parent_id
        WHERE child.dur > 0 AND parent.dur > 0
        GROUP BY 1, 2
    ), carried AS (
        SELECT parent, child, sample_count, low, high,
            middle + (low >> {_DURATION_CHUNK_BITS}) AS middle
        FROM edge_totals
    )
    SELECT parent, child, sample_count,
        low & {_DURATION_CHUNK_MASK} AS duration_low,
        middle & {_DURATION_CHUNK_MASK} AS duration_middle,
        high + (middle >> {_DURATION_CHUNK_BITS}) AS duration_high,
        count(*) OVER () AS total
    FROM carried
    ORDER BY duration_high DESC, duration_middle DESC, duration_low DESC, parent, child
    LIMIT {{limit:d}}
"""


def _copy_annotation(key: str, column: str, kind: str) -> str:
    # Read only the selected copies. A uint64 byte count can overflow int_value.
    return f"""
        CASE WHEN s.category = 'memory_copy' THEN (
            SELECT CASE WHEN min({column}) = max({column}) THEN min({column}) END
            FROM args WHERE arg_set_id = s.arg_set_id AND key = 'debug.{key}'
                AND value_type = '{kind}'
        ) END
    """


# Only arguments can multiply a slice. Look up track metadata once per
# returned slice, after selection, population counts and the page bound.
_SLICE_PAGE = f"""
    WITH selected AS (
        SELECT *, count(*) OVER () AS total, {{metrics}}
            CASE WHEN min_bytes = max_bytes THEN min_bytes END AS allocation_bytes,
            CASE WHEN input_shapes IS NOT NULL THEN 'text'
                 WHEN has_indexed_shapes THEN 'indexed_only'
                 ELSE 'unavailable' END AS input_shapes_status
        FROM ({_SLICE_QUERY})
        {{selection}}
        ORDER BY ts, depth, id
        LIMIT {{limit:d}}
    )
    SELECT s.*,
        {_copy_annotation("copy_bytes", "display_value", "uint")} AS copy_bytes,
        {_copy_annotation("src_agent", "string_value", "string")} AS src_agent,
        {_copy_annotation("dst_agent", "string_value", "string")} AS dst_agent,
        coalesce(
            nullif(t.name, ''),
            nullif(tt.name, ''),
            CASE WHEN t.tid IS NOT NULL THEN printf('tid:%d', t.tid) END
        ) AS thread_name,
        coalesce(
            nullif(p.name, ''),
            nullif(pp.name, ''),
            nullif(pt.name, ''),
            CASE
                WHEN coalesce(p.pid, pp.pid) IS NOT NULL
                THEN printf('pid:%d', coalesce(p.pid, pp.pid))
            END
        ) AS process_name
    FROM selected AS s
    LEFT JOIN thread_track AS tt ON tt.id = s.track_id
    LEFT JOIN thread AS t ON t.utid = tt.utid
    LEFT JOIN process AS p ON p.upid = t.upid
    LEFT JOIN process_track AS pt ON pt.id = s.track_id
    LEFT JOIN process AS pp ON pp.upid = pt.upid
    ORDER BY s.ts, s.depth, s.id
"""


# ROCprof writes independent counter tracks, including in traces without slices.
# Perfetto already applies the track's unit multiplier to counter.value.
_MEMORY_COUNTERS = f"""
    SELECT t.id AS track_id, substr(t.name, 1, 201) AS name,
           count(*) AS sample_count, max(c.value) AS peak_sample_bytes
    FROM counter_track t JOIN counter c ON c.track_id = t.id
    WHERE t.unit = 'bytes' AND (
        t.name GLOB 'ALLOCATE BYTES on *' OR t.name GLOB 'COPY BYTES to *'
        OR t.name GLOB 'SCRATCH MEMORY on *' OR t.name = 'FREE BYTES'
    )
    GROUP BY t.id ORDER BY t.id LIMIT {MAX_MEMORY_TRACKS + 1}
"""

_HAS_DEVICE = "(device IS NOT NULL OR stream IS NOT NULL)"
_GPU_SLICE = f"category IN ('kernel', 'gpu_memcpy', 'gpu_memset') AND {_HAS_DEVICE}"
_PYTORCH_SELECTION = f"""
    WHERE ({_GPU_SLICE})
       OR lower(coalesce(category, '')) LIKE '%torch%'
       OR name GLOB 'aten::*'
       OR name GLOB 'autograd::*'
       OR name GLOB 'torch::*'
       OR name GLOB 'ProfilerStep#*'
       OR input_shapes IS NOT NULL
       OR has_indexed_shapes
       OR min_bytes IS NOT NULL
"""


# Bound the result before joining. A native flow to one runtime slice can identify its
# enclosing CPU operator. Numeric correlation and external IDs can repeat across ranks.
_PYTORCH_PAGE = """
    WITH page AS ({page})
    SELECT page.*,
        CASE WHEN count(DISTINCT f.slice_out) = 1 THEN max(op.id) END AS operator_slice_id,
        CASE WHEN count(DISTINCT f.slice_out) = 1 THEN max(op.name) END AS operator_name
    FROM page
    LEFT JOIN flow f ON f.slice_in = page.id AND page.category = 'kernel'
        AND (page.device IS NOT NULL OR page.stream IS NOT NULL)
    LEFT JOIN slice api ON api.id = f.slice_out AND api.category IN ('cuda_runtime','cuda_driver')
    LEFT JOIN slice op ON op.id = api.parent_id AND op.category = 'cpu_op'
    GROUP BY page.id
    ORDER BY page.ts, page.depth, page.id
"""


def _row(row: Any, names: tuple[str, ...]) -> dict[str, object]:
    return {name: getattr(row, name) for name in names}


@contextmanager
def _verified_processor(request: PerfettoWorkerRequest) -> Iterator[Any]:
    try:
        from perfetto.trace_processor import (
            TraceProcessor,
            TraceProcessorConfig,
            TraceProcessorException,
        )
    except ImportError as exc:
        raise DomainError(
            ErrorCode.UNAVAILABLE_CAPABILITY,
            "Perfetto's Python package is not installed.",
        ) from exc

    def trace_chunks(stream: BinaryIO) -> Generator[bytes, None, None]:
        try:
            while chunk := stream.read(1024 * 1024):
                yield chunk
        except DomainError as error:
            # The constructor closes its subprocess when parsing raises this type.
            raise TraceProcessorException(error.message) from error

    resolver = ExecutableResolver()
    binding = None
    previous_path = os.environ.get("PATH")
    try:
        if request.reader.search_path_hex is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = os.fsdecode(bytes.fromhex(request.reader.search_path_hex))
        with ExitStack() as processes:
            with open_verified_worker_input(
                request.source, verify_on_error=(TraceProcessorException,)
            ) as stream:
                binding = resolver.revalidate(request.reader.executable)
                if os.name == "posix":
                    endpoint = processes.enter_context(
                        trace_processor_endpoint(binding.invocation_path)
                    )
                    processor = TraceProcessor(trace=trace_chunks(stream), addr=endpoint)
                else:
                    processor = TraceProcessor(
                        trace=trace_chunks(stream),
                        config=TraceProcessorConfig(
                            bin_path=str(binding.invocation_path),
                            fetch_latest_trace_processor=False,
                            load_timeout=30,
                            unique_port=True,
                        ),
                    )
                processes.callback(processor.close)
            yield processor
            resolver.revalidate(binding)
    except (DomainError, TraceProcessorException, OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, TraceProcessorException) and isinstance(exc.__cause__, DomainError):
            raise exc.__cause__ from None
        if binding is not None and (
            not isinstance(exc, DomainError) or exc.code is not ErrorCode.MISSING_OR_CHANGED_INPUT
        ):
            resolver.revalidate(binding)
        if isinstance(exc, DomainError):
            raise
        raise DomainError(
            ErrorCode.DECODE_FAILURE,
            f"Perfetto Trace Processor failed: {type(exc).__name__}",
        ) from exc
    finally:
        if previous_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = previous_path


def _query(request: PerfettoWorkerRequest) -> PerfettoWorkerResult:
    with _verified_processor(request) as processor:
        if isinstance(request, PerfettoExtractRequest):
            max_rows = request.max_rows
            if request.projection == "call_graph":
                rows = list(processor.query(_CALL_GRAPH_QUERY.format(limit=max_rows)))
                total = int(rows[0].total) if rows else 0
                return PerfettoCallGraphResult(
                    total=total,
                    rows=tuple(
                        PerfettoCallGraphRow(
                            parent=row.parent,
                            child=row.child,
                            sample_count=row.sample_count,
                            inclusive_duration_ns=(
                                (row.duration_high << (2 * _DURATION_CHUNK_BITS))
                                + (row.duration_middle << _DURATION_CHUNK_BITS)
                                + row.duration_low
                            ),
                        )
                        for row in rows
                    ),
                )
            pytorch = request.projection == "pytorch"
            query = _SLICE_PAGE.format(
                selection=_PYTORCH_SELECTION if pytorch else "",
                metrics=(
                    f"count(CASE WHEN category = 'kernel' AND {_HAS_DEVICE} THEN 1 END) "
                    "OVER () AS kernels,"
                    if pytorch
                    else ""
                ),
                limit=max_rows,
            )
            if pytorch:
                query = _PYTORCH_PAGE.format(page=query)
            rows = list(processor.query(query))
            total = int(rows[0].total) if rows else 0
            if pytorch:
                source_count = next(
                    iter(processor.query("SELECT count(*) AS total FROM slice WHERE dur > 0"))
                )
                return PerfettoPytorchResult(
                    rows=tuple(
                        PerfettoPytorchRow.model_validate(
                            _row(row, tuple(PerfettoPytorchRow.model_fields))
                        )
                        for row in rows
                    ),
                    total=total,
                    source_slice_count=source_count.total,
                    gpu_kernel_count=int(rows[0].kernels) if rows else 0,
                )
            counters = (
                list(processor.query(_MEMORY_COUNTERS)) if request.read_memory_counters else []
            )
            return PerfettoSlicesResult(
                memory_counters=tuple(
                    PerfettoMemoryCounter(
                        track_id=c.track_id,
                        name=c.name[:200],
                        sample_count=c.sample_count,
                        peak_sample_bytes=c.peak_sample_bytes,
                    )
                    for c in counters[:MAX_MEMORY_TRACKS]
                ),
                counters_truncated=len(counters) > MAX_MEMORY_TRACKS
                or any(len(c.name) > 200 for c in counters),
                rows=tuple(
                    PerfettoSliceRow.model_validate(_row(row, tuple(PerfettoSliceRow.model_fields)))
                    for row in rows
                ),
                total=total,
            )
        if isinstance(request, PerfettoWindowRequest):
            start_ns = request.start_ns
            end_ns = request.end_ns
            limit = request.limit
            predicate = (
                f"ts < {end_ns:d} AND (ts >= {start_ns:d} OR ts + dur > {start_ns:d}) AND dur >= 0"
            )
            rows = list(
                processor.query(
                    "SELECT count(*) OVER () AS total, id, parent_id, "
                    "coalesce(nullif(name, ''), '<unnamed>') AS name, "
                    "category, ts, dur, track_id FROM slice WHERE "
                    f"{predicate} ORDER BY ts, id LIMIT {limit:d}"
                )
            )
            return PerfettoWindowResult(
                total=int(rows[0].total) if rows else 0,
                rows=tuple(
                    PerfettoWindowRow.model_validate(
                        _row(
                            row,
                            ("id", "parent_id", "name", "category", "ts", "dur", "track_id"),
                        )
                    )
                    for row in rows
                ),
            )
        raise AssertionError("unreachable validated Perfetto operation")


def main() -> int:
    return run_typed_worker(
        WorkerApplication(
            definition=PERFETTO_WORKER,
            handler=lambda request, _job_root: _query(request),
            invalid_failure=WorkerFailureKind.INVALID_REQUEST,
            invalid_message="Perfetto worker request is invalid",
            caught=(OSError, ValueError),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
