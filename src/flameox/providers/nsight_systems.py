from __future__ import annotations

import json
from itertools import islice
from pathlib import Path
from typing import Any

import pyarrow as pa

from flameox.adapters.parquet import open_parquet, parquet_rows
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure

_OPERATION_TABLE_PREFIXES = (
    "CUDA_API",
    "CUPTI_ACTIVITY_KIND_RUNTIME",
    "CUPTI_ACTIVITY_KIND_DRIVER",
    "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
    "NVTX",
    "OSRT",
    "OS_RUNTIME",
    "OPENACC",
    "OPENMP",
    "MPI",
    "VULKAN",
    "DX12",
)
# These tables describe or link recorded operations. Their rows are not additional events.
_OPERATION_LOOKUP_TABLES = {
    "MPI_COMMUNICATORS",
    "MPI_RANKS",
    "NVTXT_META_EVENTS",
    "NVTX_EVENTS_PAYLOAD_SCHEMAS",
    "NVTX_PAYLOAD_ENUM_ENTRIES",
    "NVTX_PAYLOAD_ENUMS",
    "NVTX_PAYLOAD_SCHEMA_ENTRIES",
    "NVTX_PAYLOAD_SCHEMA_RELATIONS",
    "NVTX_PAYLOAD_SCHEMAS",
    "NVTX_SCOPES",
    "NVTX_SEMANTICS_CORRELATION",
    "NVTX_SEMANTICS_COUNTER",
    "OSRT_ARGUMENTS",
    "OSRT_CALLCHAINS",
    "OSRT_FILE_ACCESS_DESCRIPTORS",
    "VULKAN_MEMORY_TYPES",
}
_ACCELERATOR_TABLE_PREFIXES = (
    "CUDA_GPU_",
    "CUDA_KERNEL",
    "CUDA_MEM",
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
)
_ACCELERATOR_TABLES = {
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
    "CUPTI_ACTIVITY_KIND_GRAPH_HOST_NODE_AND_HOST_LAUNCH",
    "CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS",
}
_LIFECYCLE_FAMILIES = ("PROCESS", "THREAD", "SESSION", "CONTEXT_SWITCH")
_LIFECYCLE_TABLE_PREFIXES = tuple(f"{family}_" for family in _LIFECYCLE_FAMILIES)
_LIFECYCLE_TABLES = {
    *_LIFECYCLE_FAMILIES,
    "TARGET_INFO_SESSION_START_TIME",
    "SCHED_EVENTS",
    "GPU_CONTEXT_SWITCH_EVENTS",
}


class NsightSystemsParquetProvider:
    """Bounded reads over an explicit Nsight Systems ``parquetdir`` export."""

    def analyze(
        self,
        path: Path,
        *,
        operation: str,
        max_rows: int,
        provider_version: str = "parquetdir-v1",
    ) -> ProviderAnalysis:
        if not path.is_dir():
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT", "Nsight Systems Parquet evidence must be a directory"
            )
        files = sorted(
            (item for item in path.glob("*.parquet", case_sensitive=False) if item.is_file()),
            key=lambda item: item.name,
        )
        if not files:
            raise ProviderFailure(
                "UNSUPPORTED_FORMAT", "Nsight Systems Parquet directory contains no tables"
            )
        if operation == "inspect_gpu_launches":
            files = [
                file
                for file in files
                if (name := file.stem.upper()) in _ACCELERATOR_TABLES
                or name.startswith(_ACCELERATOR_TABLE_PREFIXES)
            ]
        elif operation == "summarize_trace_operations":
            files = [
                file
                for file in files
                if (name := file.stem.upper()).startswith(_OPERATION_TABLE_PREFIXES)
                and name not in _OPERATION_LOOKUP_TABLES
            ]
        elif operation == "summarize_trace_lifecycle":
            files = [
                file
                for file in files
                if (name := file.stem.upper()) in _LIFECYCLE_TABLES
                or name.startswith(_LIFECYCLE_TABLE_PREFIXES)
            ]
        rows: list[dict[str, Any]] = []
        observed = 0
        tables: list[str] = []
        try:
            for file in files:
                with open_parquet(file) as parquet:
                    tables.append(file.stem)
                    observed += parquet.metadata.num_rows
                    if len(rows) >= max_rows:
                        continue
                    remaining = max_rows - len(rows)
                    for value in islice(
                        parquet_rows(parquet, batch_size=min(256, remaining)), remaining
                    ):
                        normalized = json.loads(json.dumps(value, default=str))
                        normalized = {"value": normalized} if "table" in normalized else normalized
                        rows.append({"table": file.stem, **normalized})
        except (OSError, pa.ArrowException) as error:
            raise ProviderFailure(
                "DECODE_FAILURE", "Nsight Systems Parquet table is invalid"
            ) from error
        no_accelerator_activity = operation == "inspect_gpu_launches" and observed == 0
        limitations = [
            "Table schemas vary by Nsight Systems version.",
            "Cross-table temporal relationships require provider-qualified columns.",
        ]
        if no_accelerator_activity:
            limitations.append("no_accelerator_activity_observed")
        if (
            operation in {"summarize_trace_operations", "summarize_trace_lifecycle"}
            and observed == 0
        ):
            limitations.append(f"no_{operation.removeprefix('summarize_trace_')}_activity_observed")
        metrics: dict[str, Any] = {"table_count": len(tables), "row_count": observed}
        if operation == "inspect_gpu_launches":
            metrics["accelerator_activity_observed"] = not no_accelerator_activity
        elif operation == "summarize_trace_operations":
            metrics["operation_row_count"] = observed
        elif operation == "summarize_trace_lifecycle":
            metrics["lifecycle_row_count"] = observed
        return ProviderAnalysis(
            provider_id="nsight-systems-parquetdir",
            provider_version=provider_version,
            blocks=[
                {
                    "type": "metrics",
                    "values": metrics,
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=len(rows) >= observed,
            limitations=limitations,
        )
